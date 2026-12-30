use crate::engine::analyze::{
    compute_curvature_and_pinch_skeleton, extract_edge_chains, HeatmapPayload,
};
use crate::engine::mesh::PolyMesh;
use glam::{Mat3, Vec3};
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use serde::Serialize;
use std::cmp::Ordering;
use std::collections::VecDeque;

/// Maximum total macro-shapes fitted to any mesh (supports complex multi-tube assemblies while staying parsimonious).
const MAX_MACRO_PRIMITIVES: usize = 24;
/// Maximum clean structural auto-guide loops kept (supports hub bores, bolt circles, cutouts & straight ribs).
const MAX_AUTO_GUIDES: usize = 96;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum MeshStyle {
    HardSurface,
    Hybrid,
    Organic,
    OpenShell,
}

impl MeshStyle {
    pub fn label(self) -> &'static str {
        match self {
            MeshStyle::HardSurface => "Hard-Surface / CAD",
            MeshStyle::Hybrid => "Hybrid (Hard + Organic)",
            MeshStyle::Organic => "Organic / Sculpt",
            MeshStyle::OpenShell => "Open Shell / Cloth",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrimitiveKind {
    Freeform,
    Plane,
    Cylinder,
    Sphere,
}

#[derive(Clone, Debug)]
pub struct FittedPrimitive {
    pub id: usize,
    pub kind: PrimitiveKind,
    pub faces: Vec<usize>,
    pub area: f32,
    /// Plane normal or Cylinder axis
    pub axis: Vec3,
    /// Plane centroid, Cylinder axis origin, or Sphere center
    pub origin: Vec3,
    /// Cylinder or Sphere radius (0 for plane; mid-span radius for tapered tubes)
    pub radius: f32,
    /// Linear radius taper slope `dr / dt` along `axis` (0 for pure cylinder, small non-zero for cast draft tubes)
    pub taper_slope: f32,
    /// Secondary tangent axis for planes / reference radial axis for cylinders
    pub tangent_u: Vec3,
    /// Axial span `[min_t, max_t]` along `axis` for cylinders
    pub axial_span: (f32, f32),
    /// Angular wrap fraction around cylinder axis in `0.0..=1.0` (1.0 = full 360° barrel/bore)
    pub wrap_fraction: f32,
    /// Radial normal direction for cylinders: `+1` outward barrel, `-1` inward bore/inner barrel, `0` both/any
    pub radial_sign: i8,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ShapeSummary {
    pub style: MeshStyle,
    pub style_label: String,
    pub plane_count: usize,
    pub cylinder_count: usize,
    pub sphere_count: usize,
    pub circle_count: usize,
    pub curve_count: usize,
    pub auto_guide_count: usize,
    pub primitive_coverage: f32,
    pub aligned_frame: bool,
}

#[derive(Clone, Debug)]
pub struct FittedCircle {
    pub center: Vec3,
    pub normal: Vec3,
    pub radius: f32,
    pub is_coaxial_profile: bool,
    /// True when extracted from a concave cylindrical through-hole / bore (e.g. center hub bore, lug bolt holes, flange mounting holes)
    pub is_hole_bore: bool,
    pub points: Vec<Vec3>,
}

#[derive(Clone, Debug)]
pub struct ShapeAnalysis {
    pub style: MeshStyle,
    pub primitives: Vec<FittedPrimitive>,
    /// Detected analytical 3D circles & revolved profile rings (rolled lips, lug holes, bores, bowls)
    pub circles: Vec<FittedCircle>,
    /// Smoothed flowing feature curves (arched spoke windows, curved bevels, ribs & contours)
    pub smooth_curves: Vec<Vec<Vec3>>,
    /// Per-face primitive ID (`None` = freeform)
    pub face_prim_id: Vec<Option<usize>>,
    /// Per-face primitive kind
    pub face_kind: Vec<PrimitiveKind>,
    /// Per-face unified feature region ID (fuses BOTH fitted shapes AND sharp creases/corners!)
    pub face_region_id: Vec<u32>,
    /// Number of unified feature regions
    pub region_count: usize,
    /// Seam edges separating different fitted shapes (or shape vs freeform)
    pub seam_edges: FxHashSet<(u32, u32)>,
    /// Sharp crease / corner rim edges (dihedral >= 26°) + Pinch-Skeleton ridges
    pub corner_edges: FxHashSet<(u32, u32)>,
    /// Cylinder collars / cross-section flow rings
    pub ring_loops: Vec<Vec<Vec3>>,
    /// Clean, filtered macro 3D guide curves ready for the remesher (fused shapes + circles + curves!)
    pub auto_guides: Vec<Vec<Vec3>>,
    /// Principal orthogonal orientation frame (world -> aligned = frame.transpose())
    pub principal_frame: Option<Mat3>,
    pub primitive_coverage: f32,
    pub summary: ShapeSummary,
}

/// Fast deterministic PRNG (xorshift64) so RANSAC fitting is 100% reproducible with zero deps.
struct Rng64(u64);
impl Rng64 {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }
    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    #[inline]
    fn next_usize(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            0
        } else {
            (self.next_u64() as usize) % bound
        }
    }
}

/// Fast 3x3 symmetric eigensolver (Jacobi rotations).
/// Returns `(eigenvalues, eigenvectors)` sorted in ascending order of eigenvalue.
fn symmetric_eigen_3x3(mut a: [[f64; 3]; 3]) -> ([f64; 3], [Vec3; 3]) {
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

    for _ in 0..24 {
        let mut p = 0;
        let mut q = 1;
        let mut max_off = a[0][1].abs();
        if a[0][2].abs() > max_off {
            p = 0;
            q = 2;
            max_off = a[0][2].abs();
        }
        if a[1][2].abs() > max_off {
            p = 1;
            q = 2;
            max_off = a[1][2].abs();
        }
        if max_off < 1e-12 {
            break;
        }

        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;

        a[p][p] = app - t * apq;
        a[q][q] = aqq + t * apq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;

        for r in 0..3 {
            if r != p && r != q {
                let arp = a[r][p];
                let arq = a[r][q];
                a[r][p] = c * arp - s * arq;
                a[p][r] = a[r][p];
                a[r][q] = s * arp + c * arq;
                a[q][r] = a[r][q];
            }
        }

        for row in v.iter_mut() {
            let vrp = row[p];
            let vrq = row[q];
            row[p] = c * vrp - s * vrq;
            row[q] = s * vrp + c * vrq;
        }
    }

    let mut pairs: [(f64, Vec3); 3] = [
        (a[0][0], Vec3::new(v[0][0] as f32, v[1][0] as f32, v[2][0] as f32).normalize_or_zero()),
        (a[1][1], Vec3::new(v[0][1] as f32, v[1][1] as f32, v[2][1] as f32).normalize_or_zero()),
        (a[2][2], Vec3::new(v[0][2] as f32, v[1][2] as f32, v[2][2] as f32).normalize_or_zero()),
    ];
    pairs.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap_or(Ordering::Equal));

    (
        [pairs[0].0, pairs[1].0, pairs[2].0],
        [pairs[0].1, pairs[1].1, pairs[2].1],
    )
}

fn solve_3x3(mut m: [[f64; 3]; 3], mut rhs: [f64; 3]) -> Option<[f64; 3]> {
    for col in 0..3 {
        let mut piv = col;
        let mut best = m[col][col].abs();
        for r in (col + 1)..3 {
            if m[r][col].abs() > best {
                best = m[r][col].abs();
                piv = r;
            }
        }
        if best < 1e-12 {
            return None;
        }
        if piv != col {
            m.swap(col, piv);
            rhs.swap(col, piv);
        }
        let diag = m[col][col];
        for r in (col + 1)..3 {
            let f = m[r][col] / diag;
            for c in col..3 {
                m[r][c] -= f * m[col][c];
            }
            rhs[r] -= f * rhs[col];
        }
    }
    let mut x = [0.0f64; 3];
    for r in (0..3).rev() {
        let mut s = rhs[r];
        for c in (r + 1)..3 {
            s -= m[r][c] * x[c];
        }
        x[r] = s / m[r][r];
    }
    Some(x)
}

fn solve_4x4(mut m: [[f64; 4]; 4], mut rhs: [f64; 4]) -> Option<[f64; 4]> {
    for col in 0..4 {
        let mut piv = col;
        let mut best = m[col][col].abs();
        for r in (col + 1)..4 {
            if m[r][col].abs() > best {
                best = m[r][col].abs();
                piv = r;
            }
        }
        if best < 1e-12 {
            return None;
        }
        if piv != col {
            m.swap(col, piv);
            rhs.swap(col, piv);
        }
        let diag = m[col][col];
        for r in (col + 1)..4 {
            let f = m[r][col] / diag;
            for c in col..4 {
                m[r][c] -= f * m[col][c];
            }
            rhs[r] -= f * rhs[col];
        }
    }
    let mut x = [0.0f64; 4];
    for r in (0..4).rev() {
        let mut s = rhs[r];
        for c in (r + 1)..4 {
            s -= m[r][c] * x[c];
        }
        x[r] = s / m[r][r];
    }
    Some(x)
}

fn fit_circle_2d(pts: &[(f64, f64)]) -> Option<(f64, f64, f64)> {
    if pts.len() < 6 {
        return None;
    }
    let mut m = [[0.0f64; 3]; 3];
    let mut rhs = [0.0f64; 3];
    for &(u, v) in pts {
        let r2 = u * u + v * v;
        let row = [2.0 * u, 2.0 * v, 1.0];
        for i in 0..3 {
            rhs[i] += row[i] * r2;
            for j in 0..3 {
                m[i][j] += row[i] * row[j];
            }
        }
    }
    let sol = solve_3x3(m, rhs)?;
    let cx = sol[0];
    let cy = sol[1];
    let r2 = cx * cx + cy * cy + sol[2];
    if r2 <= 1e-12 || !r2.is_finite() {
        return None;
    }
    Some((cx, cy, r2.sqrt()))
}

fn fit_sphere_3d(pts: &[Vec3]) -> Option<(Vec3, f32)> {
    if pts.len() < 10 {
        return None;
    }
    let mut m = [[0.0f64; 4]; 4];
    let mut rhs = [0.0f64; 4];
    for &p in pts {
        let (x, y, z) = (p.x as f64, p.y as f64, p.z as f64);
        let r2 = x * x + y * y + z * z;
        let row = [2.0 * x, 2.0 * y, 2.0 * z, 1.0];
        for i in 0..4 {
            rhs[i] += row[i] * r2;
            for j in 0..4 {
                m[i][j] += row[i] * row[j];
            }
        }
    }
    let sol = solve_4x4(m, rhs)?;
    let cx = sol[0];
    let cy = sol[1];
    let cz = sol[2];
    let r2 = cx * cx + cy * cy + cz * cz + sol[3];
    if r2 <= 1e-10 || !r2.is_finite() {
        return None;
    }
    Some((Vec3::new(cx as f32, cy as f32, cz as f32), r2.sqrt() as f32))
}

#[inline]
fn ortho_basis(axis: Vec3) -> (Vec3, Vec3) {
    let n = axis.normalize_or_zero();
    let up = if n.y.abs() < 0.85 { Vec3::Y } else { Vec3::X };
    let u = n.cross(up).normalize_or_zero();
    let v = n.cross(u).normalize_or_zero();
    (u, v)
}

#[inline]
fn polyline_length(pts: &[Vec3]) -> f32 {
    pts.windows(2).map(|w| w[0].distance(w[1])).sum()
}

/// Closest midpoint between two 3D lines `p1 + t1*d1` and `p2 + t2*d2`, plus line-to-line distance.
#[inline]
fn closest_midpoint_rays_3d(p1: Vec3, d1: Vec3, p2: Vec3, d2: Vec3) -> Option<(Vec3, f32)> {
    let w0 = p1 - p2;
    let a = d1.dot(d1);
    let b = d1.dot(d2);
    let c = d2.dot(d2);
    let d = d1.dot(w0);
    let e = d2.dot(w0);
    let denom = a * c - b * b;
    if denom.abs() < 1e-4 {
        return None;
    }
    let t1 = (b * e - c * d) / denom;
    let t2 = (a * e - b * d) / denom;
    let q1 = p1 + d1 * t1;
    let q2 = p2 + d2 * t2;
    Some(((q1 + q2) * 0.5, q1.distance(q2)))
}

/// Builds manifold-tolerant face adjacency (handles thin-wall non-manifold edges on proxies gracefully).
fn build_robust_face_adj(
    ef: &FxHashMap<(u32, u32), Vec<usize>>,
    f_normals: &[Vec3],
    n_faces: usize,
) -> (Vec<Vec<usize>>, usize) {
    let mut f_adj: Vec<Vec<usize>> = vec![Vec::new(); n_faces];
    let mut open_edges = 0usize;
    for fs in ef.values() {
        if fs.len() == 1 {
            open_edges += 1;
        } else if fs.len() == 2 {
            f_adj[fs[0]].push(fs[1]);
            f_adj[fs[1]].push(fs[0]);
        } else if fs.len() <= 6 {
            // Pair faces sharing a non-manifold edge only if their normals are compatible
            for i in 0..fs.len() {
                let a = fs[i];
                for j in (i + 1)..fs.len() {
                    let b = fs[j];
                    if f_normals[a].dot(f_normals[b]) > 0.45 {
                        f_adj[a].push(b);
                        f_adj[b].push(a);
                    }
                }
            }
        }
    }
    (f_adj, open_edges)
}

/// Edge-preserving area-weighted face normal smoothing (wipes out cast-metal roughness & proxy
/// quantization jitter while keeping every crisp >= 32° mechanical flange/step razor-sharp!).
fn smooth_face_normals(
    f_normals: &[Vec3],
    f_areas: &[f32],
    f_adj: &[Vec<usize>],
    passes: usize,
) -> Vec<Vec3> {
    let n = f_normals.len();
    let cos_edge = 32.0f32.to_radians().cos();
    let mut cur = f_normals.to_vec();
    let mut next = vec![Vec3::ZERO; n];

    for _ in 0..passes {
        for fi in 0..n {
            let n0 = cur[fi];
            if n0.length_squared() < 0.25 {
                next[fi] = n0;
                continue;
            }
            let mut sum = n0 * (f_areas[fi].max(1e-8) * 1.25);
            for &nb in &f_adj[fi] {
                let nn = cur[nb];
                if nn.dot(n0) >= cos_edge {
                    sum += nn * f_areas[nb].max(1e-8);
                }
            }
            let unit = sum.normalize_or_zero();
            next[fi] = if unit.length_squared() > 0.25 { unit } else { n0 };
        }
        std::mem::swap(&mut cur, &mut next);
    }
    cur
}

/// Fits linear taper `r(t) = r_mid + slope * (t - t_mid)` to `(ax, dist)` samples.
fn fit_linear_taper(samples: &[(f32, f32)]) -> (f32, f32, f32) {
    if samples.len() < 4 {
        let r = samples.iter().map(|s| s.1).sum::<f32>() / samples.len().max(1) as f32;
        let t = samples.iter().map(|s| s.0).sum::<f32>() / samples.len().max(1) as f32;
        return (t, r, 0.0);
    }
    let n = samples.len() as f64;
    let mean_t = samples.iter().map(|s| s.0 as f64).sum::<f64>() / n;
    let mean_r = samples.iter().map(|s| s.1 as f64).sum::<f64>() / n;
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for &(t, r) in samples {
        let dt = t as f64 - mean_t;
        num += dt * (r as f64 - mean_r);
        den += dt * dt;
    }
    let slope = if den > 1e-8 { (num / den) as f32 } else { 0.0 };
    // Clamp to gentle cast draft angles (<= ~10° taper); zero out noise slopes < 0.025
    let clean_slope = if slope.abs() < 0.025 {
        0.0
    } else {
        slope.clamp(-0.18, 0.18)
    };
    (mean_t as f32, mean_r as f32, clean_slope)
}

#[derive(Clone, Debug)]
struct MacroSpec {
    kind: PrimitiveKind,
    axis: Vec3,
    origin: Vec3,
    radius: f32,
    taper_slope: f32,
    tangent_u: Vec3,
    axial_span: (f32, f32),
    score_area: f32,
    wrap_fraction: f32,
    radial_sign: i8,
}

/// **Universal Multi-Scale Cylinder, Coaxial Barrel & Sphere Detector:**
/// 1. **Stage A0 (Global Coaxial / Rotational Axis Discovery):** Finds dominant symmetry axes
///    from fitted plane normals, mesh spatial PCA, and equatorial normal cross-product voting
///    (`n_i × n_j`), solves the exact 2D centerline via IRLS normal-line intersection, and extracts
///    ALL concentric outer barrels, inner barrels, and hub bores at ANY radius (`1.2%..58%` diag)
///    and ANY 3D orientation (works universally on car rims, bottles, pipes, gears, pulleys, bowls!).
/// 2. **Stage A (Local Smoothed-Normal PCA):** Finds off-axis bosses, lug holes, hose necks, and
///    tapered cast tubes (`|dr/dt| <= 0.18`) across complex multi-branch assemblies (water pumps, etc.).
/// 3. **Stage B (Macro-Spheres):** Fits clean spherical domes.
fn discover_macro_curved_primitives(
    work: &PolyMesh,
    work_plane_assigned: &[bool],
    plane_axes: &[Vec3],
    diag: f32,
    budget_remaining: usize,
) -> Vec<MacroSpec> {
    let nf = work.faces.len();
    if nf < 32 || budget_remaining == 0 {
        return Vec::new();
    }

    let raw_normals = work.compute_face_normals();
    let f_centers: Vec<Vec3> = (0..nf).map(|fi| work.face_center(fi)).collect();
    let f_areas: Vec<f32> = (0..nf).map(|fi| work.face_area(fi)).collect();
    let total_area: f32 = f_areas.iter().sum::<f32>().max(1e-6);

    let ef = work.build_edge_faces();
    let (f_adj, _) = build_robust_face_adj(&ef, &raw_normals, nf);
    let f_normals = smooth_face_normals(&raw_normals, &f_areas, &f_adj, 3);

    // Spatial hash of unassigned faces for deterministic full-model coverage
    let cell = (diag * 0.055).max(1e-4);
    let inv_cell = 1.0 / cell;
    let mut grid: FxHashMap<(i32, i32, i32), Vec<usize>> = FxHashMap::default();
    for (fi, &c) in f_centers.iter().enumerate() {
        if work_plane_assigned[fi] {
            continue;
        }
        let key = (
            (c.x * inv_cell).floor() as i32,
            (c.y * inv_cell).floor() as i32,
            (c.z * inv_cell).floor() as i32,
        );
        grid.entry(key).or_default().push(fi);
    }

    let mut assigned = work_plane_assigned.to_vec();
    let mut found: Vec<MacroSpec> = Vec::new();
    let mut rng = Rng64::new(0x51A7_C0DE_9E37_79B9);
    let mut visit_stamp = vec![0u32; nf];
    let mut cur_stamp = 0u32;
    let mut queue = VecDeque::new();

    // =========================================================================
    // STAGE A0: UNIVERSAL COAXIAL / ROTATIONAL BARREL & BORE DISCOVERY
    // =========================================================================
    {
        let mut cand_axes: Vec<Vec3> = Vec::new();
        let cos_dedup = 7.0f32.to_radians().cos();
        let mut push_axis = |a: Vec3| {
            let an = a.normalize_or_zero();
            if an.length_squared() < 0.5 {
                return;
            }
            if !cand_axes.iter().any(|c| c.dot(an).abs() >= cos_dedup) {
                cand_axes.push(an);
            }
        };

        // Source 1: Fitted macro-plane normals (e.g., wheel hub pads, flange faces, cylinder caps)
        for &pa in plane_axes {
            push_axis(pa);
        }

        // Source 2: Mesh 3x3 spatial covariance PCA axes (catches flat wheels, rings, pipes, bottles!)
        let mut mean_p = Vec3::ZERO;
        let mut w_sum = 0.0f32;
        for fi in 0..nf {
            mean_p += f_centers[fi] * f_areas[fi];
            w_sum += f_areas[fi];
        }
        mean_p /= w_sum.max(1e-6);
        let mut pos_cov = [[0.0f64; 3]; 3];
        for fi in 0..nf {
            let d = f_centers[fi] - mean_p;
            let w = f_areas[fi] as f64;
            let v = [d.x as f64, d.y as f64, d.z as f64];
            for r in 0..3 {
                for c in 0..3 {
                    pos_cov[r][c] += w * v[r] * v[c];
                }
            }
        }
        let (_, pos_evecs) = symmetric_eigen_3x3(pos_cov);
        for &ev in &pos_evecs {
            push_axis(ev);
        }

        // Source 3: Equatorial normal cross-product voting (n_i x n_j) on unassigned faces
        let unassigned_list: Vec<usize> = (0..nf)
            .filter(|&fi| !assigned[fi] && f_normals[fi].length_squared() > 0.5)
            .collect();
        if unassigned_list.len() >= 32 {
            let mut votes: Vec<(Vec3, f32)> = Vec::new();
            let cos_vote = 10.0f32.to_radians().cos();
            let n_pairs = 650usize;
            for _ in 0..n_pairs {
                let fa = unassigned_list[rng.next_usize(unassigned_list.len())];
                let fb = unassigned_list[rng.next_usize(unassigned_list.len())];
                if fa == fb {
                    continue;
                }
                let na = f_normals[fa];
                let nb = f_normals[fb];
                if na.dot(nb).abs() > 0.78 {
                    continue;
                }
                let ax = na.cross(nb).normalize_or_zero();
                if ax.length_squared() < 0.5 {
                    continue;
                }
                let w = (f_areas[fa] + f_areas[fb]).sqrt();
                let mut merged = false;
                for (va, vw) in votes.iter_mut() {
                    let dot = va.dot(ax);
                    if dot.abs() >= cos_vote {
                        let aligned = if dot < 0.0 { -ax } else { ax };
                        *va = (*va * *vw + aligned * w).normalize_or_zero();
                        *vw += w;
                        merged = true;
                        break;
                    }
                }
                if !merged && votes.len() < 48 {
                    votes.push((ax, w));
                }
            }
            votes.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal));
            for (va, _) in votes.into_iter().take(5) {
                push_axis(va);
            }
        }

        // Evaluate each candidate rotational axis and keep coaxial barrels/bores from the strongest!
        let mut best_axis_specs: Vec<(MacroSpec, Vec<usize>)> = Vec::new();
        let mut best_axis_total_area = total_area * 0.04;

        for axis in cand_axes {
            let (bu, bv) = ortho_basis(axis);
            let mut eq_faces: Vec<(usize, f32, f32, f32, f32, f32)> = Vec::new(); // (fi, pu, pv, du, dv, area)
            let mut eq_area = 0.0f32;
            for fi in 0..nf {
                if assigned[fi] {
                    continue;
                }
                let n = f_normals[fi];
                if n.dot(axis).abs() > 0.34 {
                    continue;
                }
                let du = n.dot(bu);
                let dv = n.dot(bv);
                let dlen = (du * du + dv * dv).sqrt();
                if dlen < 0.5 {
                    continue;
                }
                let c = f_centers[fi];
                let a = f_areas[fi];
                eq_faces.push((fi, c.dot(bu), c.dot(bv), du / dlen, dv / dlen, a));
                eq_area += a;
            }
            if eq_faces.len() < 36 || eq_area < total_area * 0.045 {
                continue;
            }

            // IRLS 2D Normal-Line Intersection: finds exact rotational centerline (cu, cv) even amidst spokes!
            let (mut cu, mut cv) = (0.0f64, 0.0f64);
            let huber_s = (diag * 0.045) as f64;
            for iter in 0..4 {
                let (mut m00, mut m01, mut m11) = (0.0f64, 0.0f64, 0.0f64);
                let (mut b0, mut b1) = (0.0f64, 0.0f64);
                for &(_, pu, pv, du, dv, area) in &eq_faces {
                    // Normal line passes through (pu, pv) along (du, dv) -> tangent t = (-dv, du)
                    let tx = -(dv as f64);
                    let ty = du as f64;
                    let rhs = tx * (pu as f64) + ty * (pv as f64);
                    let mut w = area as f64;
                    if iter > 0 {
                        let res = (tx * cu + ty * cv - rhs).abs();
                        w /= 1.0 + (res / huber_s).powi(2);
                    }
                    m00 += w * tx * tx;
                    m01 += w * tx * ty;
                    m11 += w * ty * ty;
                    b0 += w * rhs * tx;
                    b1 += w * rhs * ty;
                }
                let det = m00 * m11 - m01 * m01;
                if det.abs() < 1e-10 {
                    break;
                }
                cu = (m11 * b0 - m01 * b1) / det;
                cv = (m00 * b1 - m01 * b0) / det;
            }
            let (cu_f, cv_f) = (cu as f32, cv as f32);

            // Split radial-aligned equatorial faces into outward (+1) and inward (-1) concentric shells
            let bin_w = (diag * 0.012).max(1e-4);
            let max_r = diag * 0.58;
            let min_r = diag * 0.012;
            let n_bins = ((max_r / bin_w).ceil() as usize + 2).min(128);

            let mut axis_found: Vec<(MacroSpec, Vec<usize>)> = Vec::new();
            let mut axis_area_sum = 0.0f32;
            let mut local_used = vec![false; nf];

            for &sign in &[1i8, -1i8] {
                let mut shell_cands: Vec<(usize, f32, f32, f32, f32)> = Vec::new(); // (fi, r, ax, ndot, area)
                let mut hist = vec![0.0f32; n_bins];
                for &(fi, pu, pv, du, dv, area) in &eq_faces {
                    let rx = pu - cu_f;
                    let ry = pv - cv_f;
                    let r = (rx * rx + ry * ry).sqrt();
                    if r < min_r || r > max_r {
                        continue;
                    }
                    let rad_dot = (rx * du + ry * dv) / r;
                    let signed_dot = if sign > 0 { rad_dot } else { -rad_dot };
                    if signed_dot < 0.87 {
                        continue;
                    }
                    let ax = f_centers[fi].dot(axis);
                    shell_cands.push((fi, r, ax, signed_dot, area));
                    let b = ((r / bin_w) as usize).min(n_bins - 1);
                    hist[b] += area;
                }
                if shell_cands.len() < 24 {
                    continue;
                }

                // Extract up to 4 prominent coaxial radii in this shell (e.g. outer barrel, well, lip, hub bore)
                for _peak_round in 0..4 {
                    let mut best_b = 0usize;
                    let mut best_w = 0.0f32;
                    for b in 0..n_bins {
                        let w3 = hist[b]
                            + if b > 0 { hist[b - 1] * 0.65 } else { 0.0 }
                            + if b + 1 < n_bins { hist[b + 1] * 0.65 } else { 0.0 };
                        if w3 > best_w {
                            best_w = w3;
                            best_b = b;
                        }
                    }
                    let min_shell_area = if sign < 0 {
                        total_area * 0.005
                    } else {
                        total_area * 0.012
                    };
                    if best_w < min_shell_area {
                        break;
                    }
                    let r_peak = (best_b as f32 + 0.5) * bin_w;
                    let r_tol = (r_peak * 0.085).clamp(diag * 0.0045, diag * 0.024);

                    let mut inliers = Vec::new();
                    let mut inlier_area = 0.0f32;
                    let mut ax_min = f32::INFINITY;
                    let mut ax_max = f32::NEG_INFINITY;
                    let mut angle_bins = 0u32;
                    let mut r_sum = 0.0f64;
                    let mut taper_samples: Vec<(f32, f32)> = Vec::new();

                    for &(fi, r, ax, _ndot, area) in &shell_cands {
                        if local_used[fi] || (r - r_peak).abs() > r_tol {
                            continue;
                        }
                        inliers.push(fi);
                        inlier_area += area;
                        r_sum += (r as f64) * (area as f64);
                        ax_min = ax_min.min(ax);
                        ax_max = ax_max.max(ax);
                        taper_samples.push((ax, r));
                        let c = f_centers[fi];
                        let ang = (c.dot(bv) - cv_f).atan2(c.dot(bu) - cu_f);
                        let ab = (((ang + std::f32::consts::PI) / std::f32::consts::TAU) * 16.0)
                            .floor()
                            .clamp(0.0, 15.0) as u32;
                        angle_bins |= 1u32 << ab;
                    }

                    // Clear consumed histogram neighborhood so next peak finds another coaxial radius
                    let clear_lo = ((r_peak - r_tol * 1.4).max(0.0) / bin_w) as usize;
                    let clear_hi = (((r_peak + r_tol * 1.4) / bin_w) as usize).min(n_bins - 1);
                    for b in clear_lo..=clear_hi {
                        hist[b] = 0.0;
                    }

                    let bins_hit = angle_bins.count_ones();
                    let span = ax_max - ax_min;
                    if inliers.len() < 24 || inlier_area < min_shell_area || bins_hit < 10 {
                        continue;
                    }
                    let r_mean = (r_sum / inlier_area.max(1e-6) as f64) as f32;
                    if span < r_mean * 0.07 {
                        continue;
                    }
                    let (t_m, r_m, slp) = fit_linear_taper(&taper_samples);
                    let mut err_r2 = 0.0f32;
                    let mut ndot_sum = 0.0f32;
                    for &fi in &inliers {
                        let c = f_centers[fi];
                        let ax = c.dot(axis);
                        let rx = c.dot(bu) - cu_f;
                        let ry = c.dot(bv) - cv_f;
                        let r = (rx * rx + ry * ry).sqrt();
                        let r_exp = (r_m + slp * (ax - t_m)).max(diag * 0.005);
                        let dr = r - r_exp;
                        err_r2 += dr * dr * f_areas[fi];
                        let rad = (bu * rx + bv * ry).normalize_or_zero();
                        let exp_n = (rad * (sign as f32) - axis * (slp * sign as f32)).normalize_or_zero();
                        ndot_sum += f_normals[fi].dot(exp_n).max(0.0) * f_areas[fi];
                    }
                    let rms_rel = (err_r2 / inlier_area.max(1e-8)).sqrt() / r_mean.max(1e-5);
                    let mean_ndot = ndot_sum / inlier_area.max(1e-8);
                    // Differential-geometry sphere rejection (Gaussian curvature K = k_radial * k_axial):
                    // On a true straight/tapered cylinder, `n·axis` is constant along `axis` (k_axial ≈ 0).
                    // On a sphere's equatorial belt, `n·axis = ±(ax - ax_mid)/R`, so |k_axial * R| ≈ 1.0!
                    let mean_ax = (ax_min + ax_max) * 0.5;
                    let mut mean_na = 0.0f64;
                    let mut w_na = 0.0f64;
                    for &fi in &inliers {
                        let w = f_areas[fi] as f64;
                        mean_na += (f_normals[fi].dot(axis) as f64) * w;
                        w_na += w;
                    }
                    mean_na /= w_na.max(1e-8);
                    let mut cov_ax_na = 0.0f64;
                    let mut var_ax = 0.0f64;
                    for &fi in &inliers {
                        let w = f_areas[fi] as f64;
                        let da = (f_centers[fi].dot(axis) - mean_ax) as f64;
                        let dna = (f_normals[fi].dot(axis) as f64) - mean_na;
                        cov_ax_na += w * da * dna;
                        var_ax += w * da * da;
                    }
                    let k_axial_r = if var_ax > 1e-8 {
                        ((cov_ax_na / var_ax) * (r_mean as f64)).abs() as f32
                    } else {
                        0.0
                    };
                    if rms_rel > 0.048 || mean_ndot < 0.89 || k_axial_r > 0.35 {
                        continue;
                    }

                    let mid_ax = 0.5 * (ax_min + ax_max);
                    let r_at_mid = (r_m + slp * (mid_ax - t_m)).max(diag * 0.008);
                    let origin = bu * cu_f + bv * cv_f + axis * mid_ax;
                    for &fi in &inliers {
                        local_used[fi] = true;
                    }
                    axis_area_sum += inlier_area;
                    axis_found.push((
                        MacroSpec {
                            kind: PrimitiveKind::Cylinder,
                            axis,
                            origin,
                            radius: r_at_mid,
                            taper_slope: slp,
                            tangent_u: bu,
                            axial_span: (-0.5 * span, 0.5 * span),
                            score_area: inlier_area,
                            wrap_fraction: bins_hit as f32 / 16.0,
                            radial_sign: sign,
                        },
                        inliers,
                    ));
                }
            }

            if axis_area_sum > best_axis_total_area && !axis_found.is_empty() {
                best_axis_total_area = axis_area_sum;
                best_axis_specs = axis_found;
            }
        }

        // Accept the winning coaxial symmetry group (e.g. full car rim outer/inner barrels & hub bore!)
        for (spec, inliers) in best_axis_specs {
            if found.len() >= budget_remaining {
                break;
            }
            for fi in inliers {
                assigned[fi] = true;
            }
            found.push(spec);
        }
    }

    // Collect deterministic spatial cell representatives so every boss/pipe/neck gets seeded!
    let mut grid_keys: Vec<(i32, i32, i32)> = grid.keys().copied().collect();
    grid_keys.sort_unstable();

    // Stage A: Local Normal-Covariance PCA Cylinder & Tapered-Tube Extraction
    let min_cyl_area = total_area * 0.0050; // 0.5% catches medium/small pipes & bosses on complex pumps!
    let cos_patch_grow = 30.0f32.to_radians().cos();
    let max_patch_r2 = (diag * 0.14).powi(2);

    let mut candidate_seeds: Vec<usize> = Vec::with_capacity(grid_keys.len() + 128);
    for k in &grid_keys {
        if let Some(bucket) = grid.get(k) {
            if !bucket.is_empty() {
                candidate_seeds.push(bucket[bucket.len() / 2]);
            }
        }
    }
    // Cap deterministic spatial seeds to 320 evenly-strided points across the whole assembly
    if candidate_seeds.len() > 320 {
        let step = candidate_seeds.len() as f32 / 320.0;
        let mut thinned = Vec::with_capacity(320);
        for i in 0..320 {
            thinned.push(candidate_seeds[((i as f32) * step) as usize]);
        }
        candidate_seeds = thinned;
    }

    let cyl_budget = budget_remaining.min(16);
    for _round in 0..cyl_budget {
        let mut best_spec: Option<MacroSpec> = None;
        let mut best_inliers: Vec<usize> = Vec::new();
        let mut best_area = min_cyl_area;

        // Evaluate all unassigned spatial seeds + a few fresh random seeds per round
        for &seed in &candidate_seeds {
            if assigned[seed] || f_normals[seed].length_squared() < 0.5 {
                continue;
            }
            let p_seed = f_centers[seed];

            // 1. Grow a local smooth neighborhood (20..70 faces) around `seed`
            cur_stamp += 1;
            queue.clear();
            visit_stamp[seed] = cur_stamp;
            queue.push_back(seed);
            let mut patch = Vec::with_capacity(72);
            while let Some(fi) = queue.pop_front() {
                patch.push(fi);
                if patch.len() >= 68 {
                    break;
                }
                let nf_cur = f_normals[fi];
                for &nb in &f_adj[fi] {
                    if !assigned[nb]
                        && visit_stamp[nb] != cur_stamp
                        && f_normals[nb].dot(nf_cur) >= cos_patch_grow
                        && f_centers[nb].distance_squared(p_seed) <= max_patch_r2
                    {
                        visit_stamp[nb] = cur_stamp;
                        queue.push_back(nb);
                    }
                }
            }
            if patch.len() < 14 {
                continue;
            }

            // 2. Normal-Covariance PCA on the local patch -> smallest eigenvector = tube axis!
            let mut cov = [[0.0f64; 3]; 3];
            for &fi in &patch {
                let n = f_normals[fi];
                let w = f_areas[fi].max(1e-8) as f64;
                let nv = [n.x as f64, n.y as f64, n.z as f64];
                for r in 0..3 {
                    for c in 0..3 {
                        cov[r][c] += w * nv[r] * nv[c];
                    }
                }
            }
            let (evals, evecs) = symmetric_eigen_3x3(cov);
            let sum_e = (evals[0] + evals[1] + evals[2]).max(1e-12);
            // Must curve strongly in 1 plane (not flat -> evals[1]/sum_e >= 0.045, not spherical -> evals[0]/sum_e <= 0.11)
            if evals[0] / sum_e > 0.11 || evals[1] / sum_e < 0.045 {
                continue;
            }

            let axis = evecs[0].normalize_or_zero();
            if axis.length_squared() < 0.5 {
                continue;
            }
            let (bu, bv) = ortho_basis(axis);
            let pts2d: Vec<(f64, f64)> = patch
                .iter()
                .map(|&fi| (f_centers[fi].dot(bu) as f64, f_centers[fi].dot(bv) as f64))
                .collect();
            let Some((cu64, cv64, r64)) = fit_circle_2d(&pts2d) else {
                continue;
            };
            let (cu, cv, r0) = (cu64 as f32, cv64 as f32, r64 as f32);
            if r0 < diag * 0.008 || r0 > diag * 0.55 {
                continue;
            }

            // Fit gentle linear cast draft taper on the local patch
            let mut taper_samples: Vec<(f32, f32)> = Vec::with_capacity(patch.len());
            for &fi in &patch {
                let c = f_centers[fi];
                let u = c.dot(bu) - cu;
                let v = c.dot(bv) - cv;
                taper_samples.push((c.dot(axis), (u * u + v * v).sqrt()));
            }
            let (t_mid0, r_mid0, slope0) = fit_linear_taper(&taper_samples);
            if r_mid0 < diag * 0.008 || r_mid0 > diag * 0.55 {
                continue;
            }

            // Quick quality check on the local patch before global BFS growth
            let r_tol = (r_mid0 * 0.11).clamp(diag * 0.004, diag * 0.022);
            let mut patch_ok = 0usize;
            for &fi in &patch {
                let c = f_centers[fi];
                let u = c.dot(bu) - cu;
                let v = c.dot(bv) - cv;
                let dist = (u * u + v * v).sqrt();
                let r_exp = (r_mid0 + slope0 * (c.dot(axis) - t_mid0)).max(diag * 0.004);
                if (dist - r_exp).abs() <= r_tol {
                    let rad = (bu * u + bv * v).normalize_or_zero();
                    let expected_n = (rad - axis * slope0).normalize_or_zero();
                    if f_normals[fi].dot(expected_n).abs() >= 0.86 {
                        patch_ok += 1;
                    }
                }
            }
            if (patch_ok as f32) < (patch.len() as f32) * 0.72 {
                continue;
            }

            // 3. Global connected BFS growth along the full tube/boss!
            cur_stamp += 1;
            queue.clear();
            visit_stamp[seed] = cur_stamp;
            queue.push_back(seed);
            let mut inliers = Vec::new();
            let mut inlier_area = 0.0f32;
            let mut ax_min = f32::INFINITY;
            let mut ax_max = f32::NEG_INFINITY;
            let mut angle_bins = 0u32;
            let mut err_r2_sum = 0.0f32;
            let mut ndot_sum = 0.0f32;

            while let Some(fi) = queue.pop_front() {
                let c = f_centers[fi];
                let ax = c.dot(axis);
                let u = c.dot(bu) - cu;
                let v = c.dot(bv) - cv;
                let dist = (u * u + v * v).sqrt();
                let r_exp = (r_mid0 + slope0 * (ax - t_mid0)).max(diag * 0.004);
                let dr = (dist - r_exp).abs();
                if dr > r_tol {
                    continue;
                }
                let rad = (bu * u + bv * v).normalize_or_zero();
                let expected_n = (rad - axis * slope0).normalize_or_zero();
                let ndot = f_normals[fi].dot(expected_n).abs();
                if ndot < 0.84 {
                    continue;
                }
                let fa = f_areas[fi];
                inliers.push(fi);
                inlier_area += fa;
                err_r2_sum += dr * dr * fa;
                ndot_sum += ndot * fa;
                ax_min = ax_min.min(ax);
                ax_max = ax_max.max(ax);

                let ang = v.atan2(u);
                let bin = (((ang + std::f32::consts::PI) / std::f32::consts::TAU) * 16.0)
                    .floor()
                    .clamp(0.0, 15.0) as u32;
                angle_bins |= 1u32 << bin;

                for &nb in &f_adj[fi] {
                    if !assigned[nb] && visit_stamp[nb] != cur_stamp {
                        visit_stamp[nb] = cur_stamp;
                        queue.push_back(nb);
                    }
                }
            }

            let span = ax_max - ax_min;
            let rms_r_rel = (err_r2_sum / inlier_area.max(1e-8)).sqrt() / r_mid0.max(1e-5);
            let mean_ndot = ndot_sum / inlier_area.max(1e-8);
            let bins_hit = angle_bins.count_ones();
            // Strict tube quality: tight radial RMS (< 4.5% of radius), strong normal agreement (>= 0.91),
            // and either strong wrap (>= 180° = 8/16 bins) or clearly elongated (>= 135° & span >= 1.05*r).
            // Eliminates bogus tilted spoke-fillet cylinders while catching ALL real pipes, bosses & lug holes!
            let shape_ok = (bins_hit >= 8 && span >= r_mid0 * 0.42)
                || (bins_hit >= 6 && span >= r_mid0 * 1.05);
            if inlier_area > best_area
                && inliers.len() >= 18
                && shape_ok
                && rms_r_rel <= 0.045
                && mean_ndot >= 0.91
            {
                let mid_ax = 0.5 * (ax_min + ax_max);
                let r_at_mid = (r_mid0 + slope0 * (mid_ax - t_mid0)).max(diag * 0.006);
                let origin = bu * cu + bv * cv + axis * mid_ax;
                // Determine radial normal sign (+1 outer tube vs -1 inner hole/bore)
                let mut sign_sum = 0.0f32;
                for &fi in &inliers {
                    let c = f_centers[fi];
                    let rad = (bu * (c.dot(bu) - cu) + bv * (c.dot(bv) - cv)).normalize_or_zero();
                    sign_sum += f_normals[fi].dot(rad) * f_areas[fi];
                }
                let radial_sign = if sign_sum >= 0.0 { 1i8 } else { -1i8 };
                best_area = inlier_area;
                best_inliers = inliers;
                best_spec = Some(MacroSpec {
                    kind: PrimitiveKind::Cylinder,
                    axis,
                    origin,
                    radius: r_at_mid,
                    taper_slope: slope0,
                    tangent_u: bu,
                    axial_span: (-0.5 * span, 0.5 * span),
                    score_area: inlier_area,
                    wrap_fraction: bins_hit as f32 / 16.0,
                    radial_sign,
                });
            }
        }

        let Some(mut spec) = best_spec else {
            break;
        };

        // Least-squares refine winning cylinder/tapered-tube axis, center, radius & draft slope!
        if best_inliers.len() >= 14 {
            let mut cov = [[0.0f64; 3]; 3];
            for &fi in &best_inliers {
                let n = f_normals[fi];
                let w = f_areas[fi].max(1e-8) as f64;
                let nv = [n.x as f64, n.y as f64, n.z as f64];
                for r in 0..3 {
                    for c in 0..3 {
                        cov[r][c] += w * nv[r] * nv[c];
                    }
                }
            }
            let (evals, evecs) = symmetric_eigen_3x3(cov);
            let sum_e = (evals[0] + evals[1] + evals[2]).max(1e-12);
            if evals[0] / sum_e < 0.14 {
                let mut ref_axis = evecs[0].normalize_or_zero();
                if ref_axis.dot(spec.axis) < 0.0 {
                    ref_axis = -ref_axis;
                }
                let (bu, bv) = ortho_basis(ref_axis);
                let pts2d: Vec<(f64, f64)> = best_inliers
                    .iter()
                    .map(|&fi| (f_centers[fi].dot(bu) as f64, f_centers[fi].dot(bv) as f64))
                    .collect();
                if let Some((cu, cv, r64)) = fit_circle_2d(&pts2d) {
                    let r_new = r64 as f32;
                    if r_new >= diag * 0.008 && r_new <= diag * 0.58 {
                        let mut ax_min = f32::INFINITY;
                        let mut ax_max = f32::NEG_INFINITY;
                        let mut ts = Vec::with_capacity(best_inliers.len());
                        for &fi in &best_inliers {
                            let c = f_centers[fi];
                            let ax = c.dot(ref_axis);
                            let u = c.dot(bu) - cu as f32;
                            let v = c.dot(bv) - cv as f32;
                            ts.push((ax, (u * u + v * v).sqrt()));
                            ax_min = ax_min.min(ax);
                            ax_max = ax_max.max(ax);
                        }
                        let (t_m, r_m, slp) = fit_linear_taper(&ts);
                        let mid = 0.5 * (ax_min + ax_max);
                        let r_at_mid = (r_m + slp * (mid - t_m)).max(diag * 0.006);
                        spec.axis = ref_axis;
                        spec.origin = bu * (cu as f32) + bv * (cv as f32) + ref_axis * mid;
                        spec.radius = r_at_mid;
                        spec.taper_slope = slp;
                        spec.tangent_u = bu;
                        spec.axial_span = (ax_min - mid, ax_max - mid);
                    }
                }
            }
        }

        // Merge with an existing coaxial cylinder if practically identical
        let mut merged = false;
        for existing in found.iter_mut() {
            if existing.kind == PrimitiveKind::Cylinder
                && existing.axis.dot(spec.axis).abs() > 0.95
                && (existing.radius - spec.radius).abs() < existing.radius * 0.25
            {
                let delta = spec.origin - existing.origin;
                let perp = delta - existing.axis * delta.dot(existing.axis);
                if perp.length() < existing.radius * 0.35 {
                    existing.score_area += spec.score_area;
                    merged = true;
                    break;
                }
            }
        }

        for &fi in &best_inliers {
            assigned[fi] = true;
        }
        if !merged {
            found.push(spec);
        }
    }

    // Stage B: Parsimonious Macro-Sphere / Dome Detection (only large genuine domes >= 2.4% area!)
    let sphere_budget = budget_remaining.saturating_sub(found.len()).min(4);
    let min_sphere_area = total_area * 0.024;
    for _round in 0..sphere_budget {
        let pool: Vec<usize> = (0..nf).filter(|&fi| !assigned[fi]).collect();
        if pool.len() < 32 {
            break;
        }
        let mut best_spec: Option<MacroSpec> = None;
        let mut best_inliers: Vec<usize> = Vec::new();
        let mut best_area = min_sphere_area;

        for _trial in 0..100 {
            let f1 = pool[rng.next_usize(pool.len())];
            let p1 = f_centers[f1];
            let n1 = f_normals[f1];
            if n1.length_squared() < 0.5 {
                continue;
            }
            let gx = (p1.x * inv_cell).floor() as i32;
            let gy = (p1.y * inv_cell).floor() as i32;
            let gz = (p1.z * inv_cell).floor() as i32;
            let ox = (rng.next_usize(3) as i32) - 1;
            let oy = (rng.next_usize(3) as i32) - 1;
            let oz = (rng.next_usize(3) as i32) - 1;
            let Some(bucket) = grid.get(&(gx + ox, gy + oy, gz + oz)) else {
                continue;
            };
            if bucket.is_empty() {
                continue;
            }
            let f2 = bucket[rng.next_usize(bucket.len())];
            if f2 == f1 || assigned[f2] {
                continue;
            }
            let p2 = f_centers[f2];
            let n2 = f_normals[f2];
            if n1.dot(n2).abs() > 0.94 {
                continue;
            }
            if let Some((center, ray_gap)) = closest_midpoint_rays_3d(p1, n1, p2, n2) {
                let r1 = p1.distance(center);
                let r2 = p2.distance(center);
                let r = 0.5 * (r1 + r2);
                if ray_gap <= r * 0.22
                    && (r1 - r2).abs() <= r * 0.16
                    && r >= diag * 0.035
                    && r <= diag * 0.34
                {
                    let r_tol = (r * 0.14).clamp(diag * 0.010, diag * 0.028);
                    cur_stamp += 1;
                    queue.clear();
                    visit_stamp[f1] = cur_stamp;
                    queue.push_back(f1);
                    let mut inliers = Vec::new();
                    let mut inlier_area = 0.0f32;
                    let mut n_sum = Vec3::ZERO;

                    while let Some(fi) = queue.pop_front() {
                        let rel = f_centers[fi] - center;
                        let dist = rel.length();
                        if (dist - r).abs() > r_tol {
                            continue;
                        }
                        let rad = rel / dist.max(1e-6);
                        if f_normals[fi].dot(rad).abs() < 0.82 {
                            continue;
                        }
                        inliers.push(fi);
                        inlier_area += f_areas[fi];
                        n_sum += rad * f_areas[fi];
                        for &nb in &f_adj[fi] {
                            if !assigned[nb] && visit_stamp[nb] != cur_stamp {
                                visit_stamp[nb] = cur_stamp;
                                queue.push_back(nb);
                            }
                        }
                    }

                    let mean_rad_len = (n_sum / inlier_area.max(1e-6)).length();
                    if inlier_area > best_area && inliers.len() >= 24 && mean_rad_len < 0.88 {
                        best_area = inlier_area;
                        best_inliers = inliers;
                        best_spec = Some(MacroSpec {
                            kind: PrimitiveKind::Sphere,
                            axis: Vec3::Y,
                            origin: center,
                            radius: r,
                            taper_slope: 0.0,
                            tangent_u: Vec3::X,
                            axial_span: (0.0, 0.0),
                            score_area: inlier_area,
                            wrap_fraction: 1.0,
                            radial_sign: 0,
                        });
                    }
                }
            }
        }

        let Some(mut spec) = best_spec else {
            break;
        };
        if best_inliers.len() >= 16 {
            let pts: Vec<Vec3> = best_inliers.iter().map(|&fi| f_centers[fi]).collect();
            if let Some((c_new, r_new)) = fit_sphere_3d(&pts) {
                if r_new >= diag * 0.03 && r_new <= diag * 0.38 {
                    spec.origin = c_new;
                    spec.radius = r_new;
                }
            }
        }
        for &fi in &best_inliers {
            assigned[fi] = true;
        }
        found.push(spec);
    }

    found
}

/// Fits a **minimal, parsimonious set of macro-shapes** (Planes, Coaxial Barrels, Cylinders/Tubes,
/// Spheres/Domes) + sharp corners/pinch ridges directly onto `mesh`, with default full detail.
pub fn analyze_mesh_shapes(mesh: &PolyMesh, use_symmetry_x: bool) -> ShapeAnalysis {
    analyze_mesh_shapes_with_detail(mesh, use_symmetry_x, 0.0)
}

/// Same as `analyze_mesh_shapes`, plus universal **Detail / Bump Filter Threshold** (`0.0..=1.0`):
/// when `> 0.01`, pre-flattens small surface bumps, embossed cast lettering, and scan speckles
/// smaller than `detail_threshold * 1.4%` of model diagonal via edge-preserving bilateral denoising
/// before running shape & corner detection!
pub fn analyze_mesh_shapes_with_detail(
    mesh: &PolyMesh,
    use_symmetry_x: bool,
    detail_threshold: f32,
) -> ShapeAnalysis {
    let dt = detail_threshold.clamp(0.0, 1.0);
    let denoised_owned: Option<PolyMesh> = if dt > 0.01 && mesh.faces.len() >= 24 {
        let mut copy = mesh.clone();
        bilateral_denoise_mesh_for_features(&mut copy, dt);
        Some(copy)
    } else {
        None
    };
    let mesh: &PolyMesh = denoised_owned.as_ref().unwrap_or(mesh);
    let n_faces = mesh.faces.len();
    if n_faces == 0 || mesh.positions.is_empty() {
        return ShapeAnalysis {
            style: MeshStyle::Organic,
            primitives: Vec::new(),
            circles: Vec::new(),
            smooth_curves: Vec::new(),
            face_prim_id: Vec::new(),
            face_kind: Vec::new(),
            face_region_id: Vec::new(),
            region_count: 0,
            seam_edges: FxHashSet::default(),
            corner_edges: FxHashSet::default(),
            ring_loops: Vec::new(),
            auto_guides: Vec::new(),
            principal_frame: None,
            primitive_coverage: 0.0,
            summary: ShapeSummary {
                style: MeshStyle::Organic,
                style_label: MeshStyle::Organic.label().to_string(),
                plane_count: 0,
                cylinder_count: 0,
                sphere_count: 0,
                circle_count: 0,
                curve_count: 0,
                auto_guide_count: 0,
                primitive_coverage: 0.0,
                aligned_frame: false,
            },
        };
    }

    let diag = mesh.bbox_diag().max(1e-4);
    let raw_normals = mesh.compute_face_normals();
    let f_centers: Vec<Vec3> = (0..n_faces).map(|fi| mesh.face_center(fi)).collect();
    let f_areas: Vec<f32> = (0..n_faces).map(|fi| mesh.face_area(fi)).collect();
    let total_area: f32 = f_areas.iter().sum::<f32>().max(1e-6);

    let ef = mesh.build_edge_faces();
    let (f_adj, open_edges) = build_robust_face_adj(&ef, &raw_normals, n_faces);
    // 2-pass edge-preserving normal smoothing cleans cast-metal grain while preserving 90° edges!
    let f_normals = smooth_face_normals(&raw_normals, &f_areas, &f_adj, 2);

    let mut face_prim_id: Vec<Option<usize>> = vec![None; n_faces];
    let mut face_kind: Vec<PrimitiveKind> = vec![PrimitiveKind::Freeform; n_faces];
    let mut primitives: Vec<FittedPrimitive> = Vec::new();

    // =========================================================================
    // 1. FIT MACRO PLANES (strict scale-invariant flatness + coplanar merging!)
    // =========================================================================
    let mut face_order: Vec<usize> = (0..n_faces).collect();
    face_order.sort_by(|&a, &b| f_areas[b].partial_cmp(&f_areas[a]).unwrap_or(Ordering::Equal));

    let cos_plane_grow = 7.5f32.to_radians().cos();
    let plane_dist_tol = diag * 0.0055;
    let min_plane_seed_area = total_area * 0.0050;

    let mut raw_planes: Vec<(Vec<usize>, f32, Vec3, Vec3)> = Vec::new();
    let mut visited_plane = vec![false; n_faces];

    for &seed in &face_order {
        if visited_plane[seed] {
            continue;
        }
        let seed_n = f_normals[seed];
        if seed_n.length_squared() < 0.5 {
            continue;
        }

        let mut region = Vec::new();
        let mut queue = VecDeque::new();
        visited_plane[seed] = true;
        queue.push_back(seed);

        let mut sum_n = seed_n * f_areas[seed];
        let mut sum_c = f_centers[seed] * f_areas[seed];
        let mut reg_area = f_areas[seed];

        while let Some(fi) = queue.pop_front() {
            region.push(fi);
            let cur_n = sum_n.normalize_or_zero();
            let cur_c = sum_c / reg_area.max(1e-8);
            for &nf in &f_adj[fi] {
                if visited_plane[nf] {
                    continue;
                }
                if f_normals[nf].dot(cur_n) < cos_plane_grow {
                    continue;
                }
                let dist = (f_centers[nf] - cur_c).dot(cur_n).abs();
                if dist <= plane_dist_tol {
                    visited_plane[nf] = true;
                    let a = f_areas[nf];
                    sum_n += f_normals[nf] * a;
                    sum_c += f_centers[nf] * a;
                    reg_area += a;
                    queue.push_back(nf);
                }
            }
        }

        if region.len() < 4 || reg_area < min_plane_seed_area {
            continue;
        }

        let plane_n = sum_n.normalize_or_zero();
        let plane_c = sum_c / reg_area;

        let mut rms_dist = 0.0f32;
        let mut rms_ang = 0.0f32;
        let mut max_span_sq = 0.0f32;
        for &fi in &region {
            let rel = f_centers[fi] - plane_c;
            max_span_sq = max_span_sq.max(rel.length_squared());
            let d = rel.dot(plane_n).abs();
            rms_dist += d * d * f_areas[fi];
            let ang = f_normals[fi].dot(plane_n).clamp(-1.0, 1.0).acos();
            rms_ang += ang * ang * f_areas[fi];
        }
        rms_dist = (rms_dist / reg_area).sqrt();
        rms_ang = (rms_ang / reg_area).sqrt();
        let patch_diam = (2.0 * max_span_sq.sqrt()).max(1e-4);
        let rel_sagitta = rms_dist / patch_diam;

        if rms_dist > diag * 0.0032 || rel_sagitta > 0.011 || rms_ang > 3.2f32.to_radians() {
            continue;
        }

        raw_planes.push((region, reg_area, plane_n, plane_c));
    }

    // Merge coplanar fragments (e.g., flange ring split around bolt holes -> 1 unified macro-plane!)
    raw_planes.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal));
    let cos_merge_plane = 8.0f32.to_radians().cos();
    let merge_dist_tol = diag * 0.012;
    let mut merged_planes: Vec<(Vec<usize>, f32, Vec3, Vec3)> = Vec::new();

    for (faces, area, n, c) in raw_planes {
        let mut did_merge = false;
        for mp in merged_planes.iter_mut() {
            if mp.2.dot(n) >= cos_merge_plane && (c - mp.3).dot(mp.2).abs() <= merge_dist_tol {
                let tot = mp.1 + area;
                mp.2 = (mp.2 * mp.1 + n * area).normalize_or_zero();
                mp.3 = (mp.3 * mp.1 + c * area) / tot;
                mp.1 = tot;
                mp.0.extend(faces.iter().copied());
                did_merge = true;
                break;
            }
        }
        if !did_merge {
            merged_planes.push((faces, area, n, c));
        }
    }

    // Parsimony filter: keep meaningful flanges & flat walls (>= 0.65% area, max 12 planes)
    merged_planes.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal));
    let min_keep_plane_area = total_area * 0.0065;
    for (region, reg_area, plane_n, plane_c) in merged_planes.into_iter().take(12) {
        if reg_area < min_keep_plane_area {
            break;
        }
        let (b0, b1) = ortho_basis(plane_n);
        let mut cxx = 0.0f64;
        let mut cxy = 0.0f64;
        let mut cyy = 0.0f64;
        for &fi in &region {
            let rel = f_centers[fi] - plane_c;
            let u = rel.dot(b0) as f64;
            let v = rel.dot(b1) as f64;
            let w = f_areas[fi] as f64;
            cxx += w * u * u;
            cxy += w * u * v;
            cyy += w * v * v;
        }
        let theta = 0.5 * (2.0 * cxy).atan2(cxx - cyy);
        let tangent_u = (b0 * (theta.cos() as f32) + b1 * (theta.sin() as f32)).normalize_or_zero();

        let pid = primitives.len();
        for &fi in &region {
            face_prim_id[fi] = Some(pid);
            face_kind[fi] = PrimitiveKind::Plane;
        }
        primitives.push(FittedPrimitive {
            id: pid,
            kind: PrimitiveKind::Plane,
            faces: region,
            area: reg_area,
            axis: plane_n,
            origin: plane_c,
            radius: 0.0,
            taper_slope: 0.0,
            tangent_u,
            axial_span: (0.0, 0.0),
            wrap_fraction: 1.0,
            radial_sign: 0,
        });
    }

    // =========================================================================
    // 2. UNIVERSAL MULTI-SCALE COAXIAL BARRELS, CYLINDERS & SPHERES (runs on <= 16k proxy!)
    //    Finds full 360° wheel barrels, inner bores, hose necks, bosses & domes at ANY 3D angle!
    // =========================================================================
    let budget_left = MAX_MACRO_PRIMITIVES.saturating_sub(primitives.len());
    if budget_left > 0 {
        let ransac_mesh_owned: Option<PolyMesh> = if n_faces > 18_000 {
            Some(mesh.build_display_proxy(15_000))
        } else {
            None
        };
        let ransac_ref: &PolyMesh = ransac_mesh_owned.as_ref().unwrap_or(mesh);
        let ransac_plane_mask: Vec<bool> = if ransac_mesh_owned.is_some() {
            // Mark proxy faces that lie on already-fitted macro-planes
            let r_normals = ransac_ref.compute_face_normals();
            (0..ransac_ref.faces.len())
                .map(|fi| {
                    let c = ransac_ref.face_center(fi);
                    let n = r_normals[fi];
                    primitives.iter().any(|p| {
                        p.kind == PrimitiveKind::Plane
                            && n.dot(p.axis) >= 0.94
                            && (c - p.origin).dot(p.axis).abs() <= diag * 0.012
                    })
                })
                .collect()
        } else {
            face_prim_id.iter().map(|id| id.is_some()).collect()
        };

        let plane_axes: Vec<Vec3> = primitives
            .iter()
            .filter(|p| p.kind == PrimitiveKind::Plane)
            .map(|p| p.axis)
            .collect();

        let macro_curved = discover_macro_curved_primitives(
            ransac_ref,
            &ransac_plane_mask,
            &plane_axes,
            diag,
            budget_left,
        );

        // Project each winning coaxial barrel / cylinder / tapered tube / sphere onto `mesh` in O(N)
        for spec in macro_curved {
            if primitives.len() >= MAX_MACRO_PRIMITIVES {
                break;
            }
            let min_curved_keep = if spec.kind == PrimitiveKind::Cylinder {
                total_area * 0.0045
            } else {
                total_area * 0.022
            };
            let mut matched_faces = Vec::new();
            let mut matched_area = 0.0f32;
            let (bu, bv) = ortho_basis(spec.axis);
            let r_tol = (spec.radius * 0.11).clamp(diag * 0.0045, diag * 0.024);
            let pad_ax = (spec.radius * 0.18).max(diag * 0.008);

            for fi in 0..n_faces {
                if face_prim_id[fi].is_some() {
                    continue;
                }
                let c = f_centers[fi];
                let ok = match spec.kind {
                    PrimitiveKind::Cylinder => {
                        let rel = c - spec.origin;
                        let ax = rel.dot(spec.axis);
                        if ax < spec.axial_span.0 - pad_ax || ax > spec.axial_span.1 + pad_ax {
                            false
                        } else {
                            let u = rel.dot(bu);
                            let v = rel.dot(bv);
                            let dist = (u * u + v * v).sqrt();
                            let r_exp = (spec.radius + spec.taper_slope * ax).max(diag * 0.004);
                            if (dist - r_exp).abs() > r_tol {
                                false
                            } else {
                                let rad = (bu * u + bv * v).normalize_or_zero();
                                let exp_n = (rad - spec.axis * spec.taper_slope).normalize_or_zero();
                                let nd = f_normals[fi].dot(exp_n);
                                if spec.radial_sign > 0 {
                                    nd >= 0.82
                                } else if spec.radial_sign < 0 {
                                    nd <= -0.82
                                } else {
                                    nd.abs() >= 0.82
                                }
                            }
                        }
                    }
                    PrimitiveKind::Sphere => {
                        let rel = c - spec.origin;
                        let dist = rel.length();
                        if (dist - spec.radius).abs() > r_tol {
                            false
                        } else {
                            let rad = rel / dist.max(1e-6);
                            f_normals[fi].dot(rad).abs() >= 0.80
                        }
                    }
                    _ => false,
                };
                if ok {
                    matched_faces.push(fi);
                    matched_area += f_areas[fi];
                }
            }

            // Keep main connected component(s) of this primitive (for full 360° coaxial barrels split
            // across spoke windows or flanges, retain significant coaxial bands >= 25% of best band!)
            if matched_area < min_curved_keep || matched_faces.len() < 12 {
                continue;
            }
            let in_set: FxHashSet<usize> = matched_faces.iter().copied().collect();
            let mut seen_c: FxHashSet<usize> = FxHashSet::default();
            let mut comps: Vec<(f32, Vec<usize>)> = Vec::new();
            let mut q = VecDeque::new();
            for &sf in &matched_faces {
                if seen_c.contains(&sf) {
                    continue;
                }
                let mut comp = Vec::new();
                let mut carea = 0.0f32;
                seen_c.insert(sf);
                q.push_back(sf);
                while let Some(cur) = q.pop_front() {
                    comp.push(cur);
                    carea += f_areas[cur];
                    for &nb in &f_adj[cur] {
                        if in_set.contains(&nb) && seen_c.insert(nb) {
                            q.push_back(nb);
                        }
                    }
                }
                comps.push((carea, comp));
            }
            comps.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(Ordering::Equal));
            let Some((best_a, mut best_comp)) = comps.into_iter().next() else {
                continue;
            };
            let mut best_comp_area = best_a;
            // For full-360° coaxial barrels (e.g., car rim inner barrel interrupted by spokes/flange),
            // also include other large coaxial bands of the exact same cylinder shell!
            if spec.kind == PrimitiveKind::Cylinder && spec.wrap_fraction >= 0.62 && best_comp_area >= min_curved_keep {
                let mut seen2: FxHashSet<usize> = best_comp.iter().copied().collect();
                for &sf in &matched_faces {
                    if seen2.contains(&sf) {
                        continue;
                    }
                    let mut comp = Vec::new();
                    let mut carea = 0.0f32;
                    seen2.insert(sf);
                    q.push_back(sf);
                    while let Some(cur) = q.pop_front() {
                        comp.push(cur);
                        carea += f_areas[cur];
                        for &nb in &f_adj[cur] {
                            if in_set.contains(&nb) && seen2.insert(nb) {
                                q.push_back(nb);
                            }
                        }
                    }
                    if carea >= min_curved_keep && carea >= best_a * 0.25 {
                        best_comp_area += carea;
                        best_comp.extend(comp);
                    }
                }
            }

            if best_comp_area < min_curved_keep {
                continue;
            }

            let pid = primitives.len();
            let mut ax_min = f32::INFINITY;
            let mut ax_max = f32::NEG_INFINITY;
            let mut ang_bins = 0u32;
            for &fi in &best_comp {
                face_prim_id[fi] = Some(pid);
                face_kind[fi] = spec.kind;
                if spec.kind == PrimitiveKind::Cylinder {
                    let rel = f_centers[fi] - spec.origin;
                    let t = rel.dot(spec.axis);
                    ax_min = ax_min.min(t);
                    ax_max = ax_max.max(t);
                    let ang = rel.dot(bv).atan2(rel.dot(bu));
                    let ab = (((ang + std::f32::consts::PI) / std::f32::consts::TAU) * 16.0)
                        .floor()
                        .clamp(0.0, 15.0) as u32;
                    ang_bins |= 1u32 << ab;
                }
            }
            let wrap_frac = if spec.kind == PrimitiveKind::Cylinder {
                ang_bins.count_ones() as f32 / 16.0
            } else {
                1.0
            };
            primitives.push(FittedPrimitive {
                id: pid,
                kind: spec.kind,
                faces: best_comp,
                area: best_comp_area,
                axis: spec.axis,
                origin: spec.origin,
                radius: spec.radius,
                taper_slope: spec.taper_slope,
                tangent_u: spec.tangent_u,
                axial_span: if spec.kind == PrimitiveKind::Cylinder {
                    (ax_min, ax_max)
                } else {
                    (0.0, 0.0)
                },
                wrap_fraction: wrap_frac,
                radial_sign: spec.radial_sign,
            });
        }
    }

    // =========================================================================
    // 3. UNIFIED DUAL FEATURE FUSION: FITTED SHAPES + SHARP CORNERS / PINCH RIDGES
    // =========================================================================
    let cos_sharp_rim = 26.0f32.to_radians().cos();
    let mut sharp_rim_edges: FxHashSet<(u32, u32)> = FxHashSet::default();
    let mut seam_edges: FxHashSet<(u32, u32)> = FxHashSet::default();

    for (&ek, fs) in &ef {
        if fs.len() == 2 {
            let p0 = face_prim_id[fs[0]];
            let p1 = face_prim_id[fs[1]];
            if p0 != p1 && (p0.is_some() || p1.is_some()) {
                seam_edges.insert(ek);
            }
            if raw_normals[fs[0]].dot(raw_normals[fs[1]]) < cos_sharp_rim {
                sharp_rim_edges.insert(ek);
            }
        } else if fs.len() == 1 {
            seam_edges.insert(ek);
        }
    }

    // ALWAYS run Pinch-Skeleton corner/ridge detection across ALL mesh styles (including Hard-Surface!)
    // so fitted shapes, polygonal cutouts AND sharp/beveled straight ribs on front & back work together!
    let (pinch_edges, _) = compute_curvature_and_pinch_skeleton(mesh, 18.0, 10.0, 0.24);
    let mut corner_edges: FxHashSet<(u32, u32)> = sharp_rim_edges.clone();
    corner_edges.extend(pinch_edges.iter().copied());

    // Build Unified Feature Regions on `mesh` by flood-filling connected face patches separated by
    // EITHER a fitted-shape boundary OR a sharp corner/rim crease (>= 26°).
    let (face_region_id, region_count) = build_unified_feature_regions(
        n_faces,
        &ef,
        &face_prim_id,
        &raw_normals,
        &f_areas,
        total_area,
        cos_sharp_rim,
    );

    // Promote every unified region boundary edge into `seam_edges` so guide extraction covers both!
    for (&ek, fs) in &ef {
        if fs.len() == 2 && face_region_id[fs[0]] != face_region_id[fs[1]] {
            seam_edges.insert(ek);
        }
    }

    // Generate 1–2 surface-anchored cross-section rings ONLY for true closed cylinders (>= 260° wrap!)
    // Verified against real primitive face centers so NO phantom ring ever floats in mid-air across cutouts!
    let mut ring_loops: Vec<Vec<Vec3>> = Vec::new();
    for prim in &primitives {
        if prim.kind != PrimitiveKind::Cylinder || prim.wrap_fraction < 0.72 {
            continue;
        }
        let span = prim.axial_span.1 - prim.axial_span.0;
        if span > prim.radius * 0.14 {
            let n_rings = ((span / (prim.radius * 1.4)).floor() as usize).clamp(1, 2);
            let (bu, bv) = ortho_basis(prim.axis);
            // Build lightweight spatial check of this cylinder's actual face centers
            let prox_r = (diag * 0.038).max(prim.radius * 0.18);
            let prox_r2 = prox_r * prox_r;
            let inv_p = 1.0 / prox_r;
            let mut p_grid: FxHashMap<(i32, i32, i32), Vec<Vec3>> = FxHashMap::default();
            let stride = (prim.faces.len() / 1500).max(1);
            for &fi in prim.faces.iter().step_by(stride) {
                let c = f_centers[fi];
                p_grid
                    .entry((
                        (c.x * inv_p).floor() as i32,
                        (c.y * inv_p).floor() as i32,
                        (c.z * inv_p).floor() as i32,
                    ))
                    .or_default()
                    .push(c);
            }
            let near_surface = |pt: Vec3| -> bool {
                let gx = (pt.x * inv_p).floor() as i32;
                let gy = (pt.y * inv_p).floor() as i32;
                let gz = (pt.z * inv_p).floor() as i32;
                for dx in -1..=1 {
                    for dy in -1..=1 {
                        for dz in -1..=1 {
                            if let Some(b) = p_grid.get(&(gx + dx, gy + dy, gz + dz)) {
                                for &fc in b {
                                    if pt.distance_squared(fc) <= prox_r2 {
                                        return true;
                                    }
                                }
                            }
                        }
                    }
                }
                false
            };

            for r_idx in 1..=n_rings {
                let frac = (r_idx as f32) / ((n_rings + 1) as f32);
                let ax_pos = prim.axial_span.0 + span * frac;
                let ring_c = prim.origin + prim.axis * ax_pos;
                let ring_r = (prim.radius + prim.taper_slope * ax_pos).max(diag * 0.005);
                let segs = 32usize;
                let mut ring = Vec::with_capacity(segs + 1);
                let mut ok_pts = 0usize;
                for s in 0..=segs {
                    let ang = (s as f32 / segs as f32) * std::f32::consts::TAU;
                    let pt = ring_c + (bu * ang.cos() + bv * ang.sin()) * ring_r;
                    if near_surface(pt) {
                        ok_pts += 1;
                    }
                    ring.push(pt);
                }
                // Only emit the full 360° ring if >= 75% of its perimeter sits directly on real surface!
                if ok_pts * 4 >= (segs + 1) * 3 {
                    ring_loops.push(ring);
                }
            }
        }
    }

    // =========================================================================
    // 4. STYLE CLASSIFICATION + FUSED SHAPE & CORNER MACRO AUTO-GUIDES
    // =========================================================================
    let mut prim_area = 0.0f32;
    let mut plane_area = 0.0f32;
    let mut cyl_area = 0.0f32;
    let mut plane_count = 0usize;
    let mut cylinder_count = 0usize;
    let mut sphere_count = 0usize;
    for p in &primitives {
        prim_area += p.area;
        match p.kind {
            PrimitiveKind::Plane => {
                plane_count += 1;
                plane_area += p.area;
            }
            PrimitiveKind::Cylinder => {
                cylinder_count += 1;
                cyl_area += p.area;
            }
            PrimitiveKind::Sphere => sphere_count += 1,
            PrimitiveKind::Freeform => {}
        }
    }
    let primitive_coverage = (prim_area / total_area).clamp(0.0, 1.0);
    let planar_coverage = (plane_area / total_area).clamp(0.0, 1.0);
    let cylinder_coverage = (cyl_area / total_area).clamp(0.0, 1.0);
    let open_ratio = (open_edges as f32) / (ef.len().max(1) as f32);

    // Hard-Surface covers both planar CAD blocks AND cylindrical mechanical housings (pumps/engines);
    // purely spherical organic sculpts stay Organic!
    let style = if open_ratio > 0.015 && open_edges >= 12 {
        MeshStyle::OpenShell
    } else if (planar_coverage >= 0.25 && primitive_coverage >= 0.42)
        || (cylinder_coverage >= 0.18 && (planar_coverage + cylinder_coverage) >= 0.30)
    {
        MeshStyle::HardSurface
    } else if planar_coverage >= 0.06 || cylinder_coverage >= 0.08 {
        MeshStyle::Hybrid
    } else {
        MeshStyle::Organic
    };

    // =========================================================================
    // 4. UNIVERSAL 3D CIRCLES, REVOLVED PROFILE RINGS & SMOOTH FLOWING CURVES
    // =========================================================================
    let min_guide_len = diag * (0.065 + dt * 0.06);
    let min_guide_span = diag * (0.055 + dt * 0.085);

    let (circles, smooth_curves) = discover_3d_circles_and_smooth_curves(
        mesh,
        &primitives,
        &face_prim_id,
        &ef,
        &f_adj,
        &f_centers,
        &f_normals,
        &f_areas,
        total_area,
        &sharp_rim_edges,
        &seam_edges,
        &pinch_edges,
        diag,
        min_guide_len,
        min_guide_span,
    );

    // Promote coaxial profile circles (rolled rim lips, bead seats, barrel steps) into region dividers
    // so conformal quad-loop pillowing wraps clean 360° circular loops around every rolled lip & groove!
    if !circles.is_empty() {
        let mut circle_cut_edges: FxHashSet<(u32, u32)> = FxHashSet::default();
        for circ in &circles {
            if !circ.is_coaxial_profile {
                continue;
            }
            let r_band = (circ.radius * 0.065).clamp(diag * 0.004, diag * 0.018);
            let ax_band = diag * 0.012;
            let (bu, bv) = ortho_basis(circ.normal);
            for (&(u, v), fs) in &ef {
                if fs.len() != 2 {
                    continue;
                }
                let pa = mesh.positions[u as usize];
                let pb = mesh.positions[v as usize];
                let da = (pa - circ.center).dot(circ.normal);
                let db = (pb - circ.center).dot(circ.normal);
                // Edge crosses the circle's axial plane OR sits tightly on the lip crest!
                let crosses_plane = (da <= 0.0 && db >= 0.0) || (da >= 0.0 && db <= 0.0);
                if !crosses_plane && da.abs() > ax_band {
                    continue;
                }
                let mid = (pa + pb) * 0.5 - circ.center;
                let rm = (mid.dot(bu).powi(2) + mid.dot(bv).powi(2)).sqrt();
                if (rm - circ.radius).abs() <= r_band {
                    circle_cut_edges.insert(crate::engine::mesh::edge_key(u, v));
                }
            }
        }
        if !circle_cut_edges.is_empty() {
            seam_edges.extend(circle_cut_edges.iter().copied());
        }
    }

    // Also include detected analytical circles in `ring_loops` so Preview Shapes highlights
    // every circular lug hole, hub bore, rolled lip & collar ring in vibrant Magenta!
    for circ in &circles {
        ring_loops.push(circ.points.clone());
    }

    // Rank & fuse guide chains from ALL detected features:
    // Priority 0 (3.2x): Concave Cylindrical Through-Hole / Mounting Bore Circles (center bore, lug holes, bolt holes!)
    // Priority 1 (2.2x): Analytical 3D Circles & Revolved Profile Rings
    // Priority 2 (1.75x): Smooth Flowing Curves (spoke windows, curved bevels, sharp rims, ribs)
    // Priority 3 (1.35x): Surface-Anchored Cylinder Collar Rings
    let mut scored_guides: Vec<(f32, Vec<Vec3>)> = Vec::new();
    for circ in &circles {
        let len = polyline_length(&circ.points);
        if circ.is_hole_bore {
            if len >= diag * 0.025 {
                // Boost small bolt/lug holes so they are NEVER outranked by longer curves!
                scored_guides.push((len.max(diag * 0.25) * 3.2, circ.points.clone()));
            }
        } else if len >= diag * 0.045 {
            scored_guides.push((len * 2.2, circ.points.clone()));
        }
    }
    for curve in &smooth_curves {
        let len = polyline_length(curve);
        let is_closed = curve.len() >= 8 && curve[0].distance(*curve.last().unwrap()) <= diag * 0.025;
        let linearity = if len > 1e-5 {
            curve[0].distance(*curve.last().unwrap()) / len
        } else {
            0.0
        };
        if is_closed && len >= diag * 0.06 {
            // Closed polygonal cutout loops (e.g. rounded triangular spoke windows, slots, vents!)
            scored_guides.push((len.max(diag * 0.22) * 2.8, curve.clone()));
        } else if linearity >= 0.88 && len >= diag * 0.036 {
            // Straight structural ribs, webbing edges & CAD bevel lines (front & back!)
            scored_guides.push((len.max(diag * 0.14) * 2.1, curve.clone()));
        } else if curve.len() >= 4 && len >= min_guide_len * 0.70 {
            scored_guides.push((len * 1.75, curve.clone()));
        }
    }
    for ring in &ring_loops {
        let len = polyline_length(ring);
        if len >= min_guide_len * 0.7 {
            scored_guides.push((len * 1.35, ring.clone()));
        }
    }

    scored_guides.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(Ordering::Equal));
    let auto_guides: Vec<Vec<Vec3>> = scored_guides
        .into_iter()
        .take(MAX_AUTO_GUIDES)
        .map(|(_, g)| g)
        .collect();

    let principal_frame = compute_principal_frame(&primitives, style, use_symmetry_x);

    let summary = ShapeSummary {
        style,
        style_label: style.label().to_string(),
        plane_count,
        cylinder_count,
        sphere_count,
        circle_count: circles.len(),
        curve_count: smooth_curves.len(),
        auto_guide_count: auto_guides.len(),
        primitive_coverage,
        aligned_frame: principal_frame.is_some(),
    };

    ShapeAnalysis {
        style,
        primitives,
        circles,
        smooth_curves,
        face_prim_id,
        face_kind,
        face_region_id,
        region_count,
        seam_edges,
        corner_edges,
        ring_loops,
        auto_guides,
        principal_frame,
        primitive_coverage,
        summary,
    }
}

/// **Universal Analytical 3D Circle, Revolved-Profile Ring & Smooth Flowing Curve Detector:**
/// 1. Fits exact 3D circles `(center, normal, radius)` to circular sharp rims, lug bolt holes,
///    hub bores, circular bosses, and bowl rims (works at ANY 3D orientation!).
/// 2. When a rotational symmetry axis is present (car rims, bottles, vases, pulleys, gears),
///    analyzes the 2D meridional profile `r(ax)` to automatically detect 360° rolled lips, bead
///    seats, flange steps, and recessed groove circles — verified directly against surface faces!
/// 3. Extracts corner-split, Taubin-faired smooth flowing curves for non-circular arched cutouts,
///    curved bevels, spoke contours, mechanical ribs, and organic folds!
fn discover_3d_circles_and_smooth_curves(
    mesh: &PolyMesh,
    primitives: &[FittedPrimitive],
    face_prim_id: &[Option<usize>],
    ef: &FxHashMap<(u32, u32), Vec<usize>>,
    f_adj: &[Vec<usize>],
    f_centers: &[Vec3],
    f_normals: &[Vec3],
    _f_areas: &[f32],
    total_area: f32,
    sharp_rim_edges: &FxHashSet<(u32, u32)>,
    seam_edges: &FxHashSet<(u32, u32)>,
    pinch_edges: &FxHashSet<(u32, u32)>,
    diag: f32,
    min_guide_len: f32,
    min_guide_span: f32,
) -> (Vec<FittedCircle>, Vec<Vec<Vec3>>) {
    let mut circles: Vec<FittedCircle> = Vec::new();
    let mut smooth_curves: Vec<Vec<Vec3>> = Vec::new();

    let chain_bbox_diag = |pts: &[Vec3]| -> f32 {
        let mut mn = Vec3::splat(f32::INFINITY);
        let mut mx = Vec3::splat(f32::NEG_INFINITY);
        for &p in pts {
            mn = mn.min(p);
            mx = mx.max(p);
        }
        (mx - mn).length()
    };

    let make_circle_pts = |center: Vec3, normal: Vec3, radius: f32, segs: usize| -> Vec<Vec3> {
        let (bu, bv) = ortho_basis(normal);
        let mut pts = Vec::with_capacity(segs + 1);
        for s in 0..=segs {
            let ang = (s as f32 / segs as f32) * std::f32::consts::TAU;
            pts.push(center + (bu * ang.cos() + bv * ang.sin()) * radius);
        }
        pts
    };

    let is_dup_circle = |existing: &[FittedCircle], c: Vec3, n: Vec3, r: f32| -> bool {
        let cos_12 = 12.0f32.to_radians().cos();
        let tol = (r * 0.14).clamp(diag * 0.008, diag * 0.028);
        existing.iter().any(|e| {
            e.normal.dot(n).abs() >= cos_12
                && e.center.distance(c) <= tol
                && (e.radius - r).abs() <= tol
        })
    };

    // -------------------------------------------------------------------------
    // PART 0: Universal Cylindrical Through-Hole / Mounting Bore & Boss Detector
    //         (Finds center hub bores, 4/5/6/8-lug mounting bolt holes, flange
    //          bolt holes, bearing seats & circular bosses at ANY orientation!)
    // -------------------------------------------------------------------------
    {
        let mut cand_axes: Vec<(f32, Vec3)> = Vec::new();
        for p in primitives {
            let ax = p.axis.normalize_or_zero();
            if ax.length_squared() > 0.5 {
                let w = match p.kind {
                    PrimitiveKind::Cylinder => p.area * (1.5 + 2.0 * p.wrap_fraction),
                    PrimitiveKind::Plane => p.area * 1.4,
                    _ => 0.0,
                };
                if w > 0.0 {
                    cand_axes.push((w, ax));
                }
            }
        }
        // Also add top 3 spatial PCA axes so flat scanned flanges/plates with 0 fitted primitives
        // STILL detect every drilled mounting hole!
        if f_centers.len() >= 16 {
            let n_f = f_centers.len() as f64;
            let mut mean = [0.0f64; 3];
            for &c in f_centers {
                mean[0] += c.x as f64;
                mean[1] += c.y as f64;
                mean[2] += c.z as f64;
            }
            mean[0] /= n_f;
            mean[1] /= n_f;
            mean[2] /= n_f;
            let mut cov = [[0.0f64; 3]; 3];
            let step = (f_centers.len() / 6000).max(1);
            for &c in f_centers.iter().step_by(step) {
                let d = [c.x as f64 - mean[0], c.y as f64 - mean[1], c.z as f64 - mean[2]];
                for r in 0..3 {
                    for col in 0..3 {
                        cov[r][col] += d[r] * d[col];
                    }
                }
            }
            let (_, evecs) = symmetric_eigen_3x3(cov);
            for ev in evecs {
                let ax = ev.normalize_or_zero();
                if ax.length_squared() > 0.5 {
                    cand_axes.push((1e-3, ax));
                }
            }
        }

        cand_axes.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(Ordering::Equal));
        let cos_12 = 12.0f32.to_radians().cos();
        let mut unique_axes: Vec<Vec3> = Vec::new();
        for (_, ax) in cand_axes {
            if !unique_axes.iter().any(|u| u.dot(ax).abs() >= cos_12) {
                unique_axes.push(ax);
                if unique_axes.len() >= 5 {
                    break;
                }
            }
        }

        let n_faces = f_centers.len();
        let min_bore_r = diag * 0.0055; // catches small 5mm+ bolt holes on 900mm rims!
        let max_bore_r = diag * 0.165;  // catches center hub bores up to 150mm radius!
        let mut cutout_meta: Vec<(Vec3, f32)> = Vec::new(); // (centroid, len) for deduping polygonal cutouts

        for ax_dir in unique_axes {
            let (bu, bv) = ortho_basis(ax_dir);
            // Collect cylindrical/chamfered bore & cutout tunnel wall faces parallel to `ax_dir`
            let mut is_wall = vec![false; n_faces];
            for fi in 0..n_faces {
                if f_normals[fi].dot(ax_dir).abs() <= 0.56 {
                    // Exclude giant outer cylinders (r > max_bore_r) so we focus cleanly on holes, cutouts & bosses
                    let skip_huge_barrel = face_prim_id[fi]
                        .map(|pid| {
                            primitives[pid].kind == PrimitiveKind::Cylinder
                                && primitives[pid].radius > max_bore_r * 1.05
                        })
                        .unwrap_or(false);
                    if !skip_huge_barrel {
                        is_wall[fi] = true;
                    }
                }
            }

            // Connected-component flood fill of tunnel/wall bands
            let mut visited = vec![false; n_faces];
            let mut q = VecDeque::new();
            for start in 0..n_faces {
                if !is_wall[start] || visited[start] {
                    continue;
                }
                visited[start] = true;
                q.push_back(start);
                let mut comp = Vec::new();
                while let Some(cur) = q.pop_front() {
                    comp.push(cur);
                    for &nb in &f_adj[cur] {
                        if is_wall[nb] && !visited[nb] {
                            visited[nb] = true;
                            q.push_back(nb);
                        }
                    }
                }
                if comp.len() < 8 || comp.len() > n_faces / 4 {
                    continue;
                }

                // Quick 2D bounding span check in (bu, bv) plane
                let mut u_min = f32::INFINITY;
                let mut u_max = f32::NEG_INFINITY;
                let mut v_min = f32::INFINITY;
                let mut v_max = f32::NEG_INFINITY;
                let mut u_sum = 0.0f32;
                let mut v_sum = 0.0f32;
                for &fi in &comp {
                    let c = f_centers[fi];
                    let u = c.dot(bu);
                    let v = c.dot(bv);
                    u_min = u_min.min(u);
                    u_max = u_max.max(u);
                    v_min = v_min.min(v);
                    v_max = v_max.max(v);
                    u_sum += u;
                    v_sum += v;
                }
                let span_u = u_max - u_min;
                let span_v = v_max - v_min;
                let min_sp = span_u.min(span_v);
                let max_sp = span_u.max(span_v);
                if min_sp < min_bore_r * 1.6 || max_sp > diag * 0.46 || min_sp / max_sp.max(1e-6) < 0.22 {
                    continue;
                }

                let mut matched_circular_bore = false;
                if min_sp / max_sp.max(1e-6) >= 0.65 && max_sp <= max_bore_r * 2.4 {
                    let pts2d: Vec<(f64, f64)> = comp
                        .iter()
                        .map(|&fi| (f_centers[fi].dot(bu) as f64, f_centers[fi].dot(bv) as f64))
                        .collect();
                    if let Some((cu64, cv64, r64)) = fit_circle_2d(&pts2d) {
                        let r = r64 as f32;
                        if r >= min_bore_r && r <= max_bore_r {
                            let cu = cu64 as f32;
                            let cv = cv64 as f32;

                            let mut rad_err2 = 0.0f32;
                            let mut inward_cnt = 0usize;
                            let mut outward_cnt = 0usize;
                            let mut ang_bins = 0u32;
                            let mut ax_vals: Vec<f32> = Vec::with_capacity(comp.len());
                            let mut r_lo_sum = 0.0f32;
                            let mut r_lo_n = 0usize;
                            let mut r_hi_sum = 0.0f32;
                            let mut r_hi_n = 0usize;

                            for &fi in &comp {
                                let c = f_centers[fi];
                                let du = c.dot(bu) - cu;
                                let dv = c.dot(bv) - cv;
                                let ri = (du * du + dv * dv).sqrt();
                                let dr = ri - r;
                                rad_err2 += dr * dr;
                                if ri > 1e-5 {
                                    let rad = (bu * du + bv * dv) / ri;
                                    let nd = f_normals[fi].dot(rad);
                                    if nd <= -0.60 {
                                        inward_cnt += 1;
                                    } else if nd >= 0.60 {
                                        outward_cnt += 1;
                                    }
                                }
                                let ang = dv.atan2(du);
                                let ab = (((ang + std::f32::consts::PI) / std::f32::consts::TAU) * 16.0)
                                    .floor()
                                    .clamp(0.0, 15.0) as u32;
                                ang_bins |= 1u32 << ab;
                                ax_vals.push(c.dot(ax_dir));
                            }

                            let rad_rms = (rad_err2 / comp.len() as f32).sqrt() / r;
                            let is_hole = inward_cnt * 100 >= comp.len() * 68;
                            let is_boss = !is_hole && outward_cnt * 100 >= comp.len() * 68;
                            if rad_rms <= 0.095 && ang_bins.count_ones() >= 11 && (is_hole || is_boss) {
                                ax_vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
                                let ax_lo = ax_vals[ax_vals.len() / 16];
                                let ax_hi = ax_vals[(ax_vals.len() * 15 / 16).min(ax_vals.len() - 1)];
                                let ax_span = ax_hi - ax_lo;
                                let min_ax_span = (r * 0.035).min(diag * 0.0022);
                                let mut boss_ok = true;
                                if is_boss && ax_span >= min_ax_span {
                                    let mid_t = 0.5 * (ax_lo + ax_hi);
                                    let q_t = ax_span * 0.25;
                                    for &fi in &comp {
                                        let c = f_centers[fi];
                                        let t = c.dot(ax_dir);
                                        let du = c.dot(bu) - cu;
                                        let dv = c.dot(bv) - cv;
                                        let ri = (du * du + dv * dv).sqrt();
                                        if (t - mid_t).abs() < q_t {
                                            r_hi_sum += ri;
                                            r_hi_n += 1;
                                        } else {
                                            r_lo_sum += ri;
                                            r_lo_n += 1;
                                        }
                                    }
                                    if r_hi_n > 0 && r_lo_n > 0 {
                                        let r_mid = r_hi_sum / r_hi_n as f32;
                                        let r_end = r_lo_sum / r_lo_n as f32;
                                        if (r_mid - r_end).abs() > r * 0.14 {
                                            boss_ok = false;
                                        }
                                    }
                                }

                                if ax_span >= min_ax_span && boss_ok {
                                    matched_circular_bore = true;
                                    let base_2d = bu * cu + bv * cv;
                                    let rim_positions: Vec<f32> = if ax_span >= r * 0.38 {
                                        vec![ax_hi, ax_lo]
                                    } else {
                                        vec![0.5 * (ax_lo + ax_hi)]
                                    };
                                    for t_rim in rim_positions {
                                        if circles.len() >= 36 {
                                            break;
                                        }
                                        let center = base_2d + ax_dir * t_rim;
                                        if !is_dup_circle(&circles, center, ax_dir, r) {
                                            let pts = make_circle_pts(center, ax_dir, r, 36);
                                            circles.push(FittedCircle {
                                                center,
                                                normal: ax_dir,
                                                radius: r,
                                                is_coaxial_profile: false,
                                                is_hole_bore: is_hole,
                                                points: pts,
                                            });
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                // Fallback: non-circular isolated through-hole wall band (when not touching an outer barrel)
                if !matched_circular_bore && min_sp >= diag * 0.022 && comp.len() >= 18 {
                    let cu_c = u_sum / comp.len() as f32;
                    let cv_c = v_sum / comp.len() as f32;
                    let mut inward_c = 0usize;
                    let mut ang_bins_c = 0u32;
                    let mut ax_vals_c: Vec<f32> = Vec::with_capacity(comp.len());
                    for &fi in &comp {
                        let c = f_centers[fi];
                        let du = c.dot(bu) - cu_c;
                        let dv = c.dot(bv) - cv_c;
                        let ri = (du * du + dv * dv).sqrt();
                        if ri > 1e-5 {
                            let rad = (bu * du + bv * dv) / ri;
                            if f_normals[fi].dot(rad) <= -0.32 {
                                inward_c += 1;
                            }
                        }
                        let ang = dv.atan2(du);
                        let ab = (((ang + std::f32::consts::PI) / std::f32::consts::TAU) * 16.0)
                            .floor()
                            .clamp(0.0, 15.0) as u32;
                        ang_bins_c |= 1u32 << ab;
                        ax_vals_c.push(c.dot(ax_dir));
                    }
                    ax_vals_c.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
                    let ax_span_c = ax_vals_c[(ax_vals_c.len() * 15 / 16).min(ax_vals_c.len() - 1)]
                        - ax_vals_c[ax_vals_c.len() / 16];

                    if inward_c * 100 >= comp.len() * 60
                        && ang_bins_c.count_ones() >= 12
                        && ax_span_c >= diag * 0.0022
                    {
                        let comp_set: FxHashSet<usize> = comp.iter().copied().collect();
                        let mut border_edges: FxHashSet<(u32, u32)> = FxHashSet::default();
                        for &fi in &comp {
                            let f = &mesh.faces[fi];
                            for k in 0..f.len() {
                                let ek = crate::engine::mesh::edge_key(f[k], f[(k + 1) % f.len()]);
                                if let Some(adj_fs) = ef.get(&ek) {
                                    if adj_fs.len() == 2
                                        && (comp_set.contains(&adj_fs[0])
                                            != comp_set.contains(&adj_fs[1]))
                                    {
                                        border_edges.insert(ek);
                                    }
                                }
                            }
                        }
                        for mut loop_pts in extract_edge_chains(mesh, &border_edges) {
                            let len = polyline_length(&loop_pts);
                            if loop_pts.len() < 8 || len < diag * 0.075 {
                                continue;
                            }
                            if loop_pts[0].distance(*loop_pts.last().unwrap()) > diag * 0.025 {
                                continue;
                            }
                            let n = loop_pts.len();
                            for _ in 0..2 {
                                for &w in &[0.42f32, -0.34f32] {
                                    let prev = loop_pts.clone();
                                    for i in 0..n {
                                        let a = if i == 0 { prev[n - 2] } else { prev[i - 1] };
                                        let b = if i + 1 == n { prev[1] } else { prev[i + 1] };
                                        loop_pts[i] = prev[i] + ((a + b) * 0.5 - prev[i]) * w;
                                    }
                                    loop_pts[n - 1] = loop_pts[0];
                                }
                            }
                            let centroid = loop_pts.iter().copied().fold(Vec3::ZERO, |a, b| a + b)
                                / (loop_pts.len() as f32);
                            let dup = cutout_meta.iter().any(|&(mc, ml)| {
                                mc.distance(centroid) <= diag * 0.015
                                    && (ml - len).abs() <= len * 0.18
                            });
                            if !dup && smooth_curves.len() < 40 {
                                cutout_meta.push((centroid, len));
                                smooth_curves.push(loop_pts);
                            }
                        }
                    }
                }
            }

            // -----------------------------------------------------------------
            // PART 0b: Universal Slab Interior-Hole & Cutout Loop Detector!
            // Any macro face slab perpendicular to `ax_dir` (`n · ax >= +0.50`
            // or `<= -0.50`, e.g. front/back wheel spokes, mounting flanges,
            // brackets, perforated plates) has 1 outer boundary loop PLUS exact
            // closed interior boundary loops for EVERY punched window, rounded
            // triangle cutout, rectangular slot, or keyhole — even when one
            // edge of the cutout touches an outer cylinder/barrel!
            // -----------------------------------------------------------------
            for sign in [1.0f32, -1.0f32] {
                let mut in_slab = vec![false; n_faces];
                for fi in 0..n_faces {
                    if f_normals[fi].dot(ax_dir) * sign >= 0.50 {
                        in_slab[fi] = true;
                    }
                }
                let mut vis_s = vec![false; n_faces];
                let mut qs = VecDeque::new();
                for start in 0..n_faces {
                    if !in_slab[start] || vis_s[start] {
                        continue;
                    }
                    vis_s[start] = true;
                    qs.push_back(start);
                    let mut comp = Vec::new();
                    let mut comp_area = 0.0f32;
                    while let Some(cur) = qs.pop_front() {
                        comp.push(cur);
                        comp_area += _f_areas[cur];
                        for &nb in &f_adj[cur] {
                            if in_slab[nb] && !vis_s[nb] {
                                vis_s[nb] = true;
                                qs.push_back(nb);
                            }
                        }
                    }
                    // Only inspect meaningful macro face slabs (>= 1.5% total surface area)
                    if comp.len() < 40 || comp_area < total_area * 0.015 {
                        continue;
                    }
                    let comp_set: FxHashSet<usize> = comp.iter().copied().collect();
                    let mut border_edges: FxHashSet<(u32, u32)> = FxHashSet::default();
                    for &fi in &comp {
                        let f = &mesh.faces[fi];
                        for k in 0..f.len() {
                            let ek = crate::engine::mesh::edge_key(f[k], f[(k + 1) % f.len()]);
                            if let Some(adj_fs) = ef.get(&ek) {
                                if adj_fs.len() == 2
                                    && (comp_set.contains(&adj_fs[0])
                                        != comp_set.contains(&adj_fs[1]))
                                {
                                    border_edges.insert(ek);
                                }
                            }
                        }
                    }
                    if border_edges.is_empty() {
                        continue;
                    }
                    let chains = extract_edge_chains(mesh, &border_edges);
                    if chains.len() < 2 {
                        // A simple disk with 0 interior holes has only 1 outer boundary loop!
                        continue;
                    }
                    // Identify the outer silhouette loop (largest 3D span) vs interior hole/cutout loops!
                    let mut loop_infos: Vec<(f32, f32, Vec<Vec3>)> = chains
                        .into_iter()
                        .filter_map(|pts| {
                            if pts.len() < 8 {
                                return None;
                            }
                            let closed = pts[0].distance(*pts.last().unwrap()) <= diag * 0.025;
                            if !closed {
                                return None;
                            }
                            let len = polyline_length(&pts);
                            let sp = chain_bbox_diag(&pts);
                            if len < diag * 0.06 || sp < diag * 0.020 {
                                return None;
                            }
                            Some((sp, len, pts))
                        })
                        .collect();
                    if loop_infos.len() < 2 {
                        continue;
                    }
                    loop_infos.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(Ordering::Equal));
                    let outer_span = loop_infos[0].0;

                    for (sp, len, mut pts) in loop_infos.into_iter().skip(1) {
                        // Strict interior cutout loop (smaller than outer perimeter AND planar perpendicular to `ax_dir`!)
                        if sp >= outer_span * 0.78 {
                            continue;
                        }
                        let centroid = pts.iter().copied().fold(Vec3::ZERO, |a, b| a + b)
                            / (pts.len() as f32);
                        let c_ax = centroid.dot(ax_dir);
                        let ax_var = pts
                            .iter()
                            .map(|&p| {
                                let d = p.dot(ax_dir) - c_ax;
                                d * d
                            })
                            .sum::<f32>()
                            / (pts.len() as f32);
                        if ax_var.sqrt() > diag * 0.018 {
                            continue;
                        }
                        // Skip loops already represented by an analytical circular hole bore
                        let already_circle = circles.iter().any(|c| {
                            c.center.distance(centroid) <= (c.radius * 0.45).max(diag * 0.015)
                                && (sp - c.radius * 2.0).abs() <= c.radius * 0.65
                        });
                        if already_circle {
                            continue;
                        }
                        // Light Taubin fairing so rounded-triangle/polygonal cutout contours stay crisp & smooth
                        let n = pts.len();
                        for _ in 0..2 {
                            for &w in &[0.42f32, -0.34f32] {
                                let prev = pts.clone();
                                for i in 0..n {
                                    let a = if i == 0 { prev[n - 2] } else { prev[i - 1] };
                                    let b = if i + 1 == n { prev[1] } else { prev[i + 1] };
                                    pts[i] = prev[i] + ((a + b) * 0.5 - prev[i]) * w;
                                }
                                pts[n - 1] = pts[0];
                            }
                        }
                        let dup = cutout_meta.iter().any(|&(mc, ml)| {
                            mc.distance(centroid) <= diag * 0.018
                                && (ml - len).abs() <= len * 0.22
                        });
                        if !dup && smooth_curves.len() < 32 {
                            cutout_meta.push((centroid, len));
                            smooth_curves.push(pts);
                        }
                    }
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // PART 1: Fit Exact Analytical 3D Circles to Closed/Arc Feature Chains
    //         (Catches lug bolt holes, center bores, bowl rims, boss collars!)
    // -------------------------------------------------------------------------
    let pure_shape_seams: FxHashSet<(u32, u32)> = seam_edges
        .iter()
        .copied()
        .filter(|e| !sharp_rim_edges.contains(e))
        .collect();
    let extra_pinch: FxHashSet<(u32, u32)> = pinch_edges
        .iter()
        .copied()
        .filter(|e| !seam_edges.contains(e) && !sharp_rim_edges.contains(e))
        .collect();

    let mut raw_chains: Vec<(u8, Vec<Vec3>)> = Vec::new();
    for ch in extract_edge_chains(mesh, sharp_rim_edges) {
        raw_chains.push((0, ch));
    }
    for ch in extract_edge_chains(mesh, &pure_shape_seams) {
        raw_chains.push((1, ch));
    }
    for ch in extract_edge_chains(mesh, &extra_pinch) {
        raw_chains.push((2, ch));
    }

    let min_circ_r = diag * 0.0065;
    let max_circ_r = diag * 0.56;
    let mut non_circle_chains: Vec<(u8, Vec<Vec3>)> = Vec::new();

    for (prio, chain) in raw_chains {
        let span3 = chain_bbox_diag(&chain);
        if chain.len() < 5 || span3 < min_circ_r * 1.8 {
            continue;
        }

        let mut matched_circle = false;
        if chain.len() >= 8 && circles.len() < 36 {
            // 3x3 covariance PCA to find best-fit 3D plane of the loop
            let n_pts = chain.len() as f64;
            let mut mean = [0.0f64; 3];
            for &p in &chain {
                mean[0] += p.x as f64;
                mean[1] += p.y as f64;
                mean[2] += p.z as f64;
            }
            mean[0] /= n_pts;
            mean[1] /= n_pts;
            mean[2] /= n_pts;
            let mean_v = Vec3::new(mean[0] as f32, mean[1] as f32, mean[2] as f32);

            let mut cov = [[0.0f64; 3]; 3];
            for &p in &chain {
                let d = [
                    p.x as f64 - mean[0],
                    p.y as f64 - mean[1],
                    p.z as f64 - mean[2],
                ];
                for r in 0..3 {
                    for c in 0..3 {
                        cov[r][c] += d[r] * d[c];
                    }
                }
            }
            let (evals, evecs) = symmetric_eigen_3x3(cov);
            let plane_n = evecs[0].normalize_or_zero();
            let sum_e = (evals[0] + evals[1] + evals[2]).max(1e-12);

            // Loop must be reasonably planar and not a straight 1D line!
            if plane_n.length_squared() > 0.5
                && (evals[0] / sum_e) < 0.035
                && (evals[1] / sum_e) > 0.16
            {
                let (bu, bv) = ortho_basis(plane_n);
                let pts2d: Vec<(f64, f64)> = chain
                    .iter()
                    .map(|&p| {
                        let rel = p - mean_v;
                        (rel.dot(bu) as f64, rel.dot(bv) as f64)
                    })
                    .collect();

                if let Some((cu64, cv64, r64)) = fit_circle_2d(&pts2d) {
                    let r = r64 as f32;
                    if r >= min_circ_r && r <= max_circ_r {
                        let center = mean_v + bu * (cu64 as f32) + bv * (cv64 as f32);
                        let mut rad_err2 = 0.0f32;
                        let mut plane_err2 = 0.0f32;
                        let mut ang_bins = 0u32;
                        for &p in &chain {
                            let rel = p - center;
                            let dp = rel.dot(plane_n);
                            plane_err2 += dp * dp;
                            let u = rel.dot(bu);
                            let v = rel.dot(bv);
                            let dr = (u * u + v * v).sqrt() - r;
                            rad_err2 += dr * dr;
                            let ang = v.atan2(u);
                            let ab = (((ang + std::f32::consts::PI) / std::f32::consts::TAU) * 16.0)
                                .floor()
                                .clamp(0.0, 15.0) as u32;
                            ang_bins |= 1u32 << ab;
                        }
                        let rad_rms = (rad_err2 / chain.len() as f32).sqrt() / r;
                        let plane_rms = (plane_err2 / chain.len() as f32).sqrt() / r;
                        let bins_hit = ang_bins.count_ones();

                        if rad_rms <= 0.065 && plane_rms <= 0.075 && bins_hit >= 11 {
                            matched_circle = true;
                            if !is_dup_circle(&circles, center, plane_n, r) {
                                let pts = make_circle_pts(center, plane_n, r, 36);
                                circles.push(FittedCircle {
                                    center,
                                    normal: plane_n,
                                    radius: r,
                                    is_coaxial_profile: false,
                                    is_hole_bore: false,
                                    points: pts,
                                });
                            }
                        }
                    }
                }
            }
        }

        if !matched_circle {
            non_circle_chains.push((prio, chain));
        }
    }

    // -------------------------------------------------------------------------
    // PART 2: Universal Coaxial Revolved-Profile Feature Rings
    //         (Catches rolled rim lips, bead seats, barrel steps & grooves!)
    // -------------------------------------------------------------------------
    let best_rot_cyl = primitives
        .iter()
        .filter(|p| {
            p.kind == PrimitiveKind::Cylinder
                && p.wrap_fraction >= 0.72
                && p.area >= total_area * 0.04
        })
        .max_by(|a, b| a.area.partial_cmp(&b.area).unwrap_or(Ordering::Equal));

    if let Some(dom) = best_rot_cyl {
        let axis = dom.axis.normalize_or_zero();
        let (bu, bv) = ortho_basis(axis);
        let cu = dom.origin.dot(bu);
        let cv = dom.origin.dot(bv);
        let axis_base = bu * cu + bv * cv;

        // Compute axial extent of all faces roughly symmetric around this rotational axis
        let mut ax_min = f32::INFINITY;
        let mut ax_max = f32::NEG_INFINITY;
        let mut profile_pts: Vec<(f32, f32, u32)> = Vec::new(); // (ax, r, ang_bin)
        for fi in 0..f_centers.len() {
            let c = f_centers[fi];
            let rel = c - axis_base;
            let ax = rel.dot(axis);
            let u = rel.dot(bu);
            let v = rel.dot(bv);
            let r = (u * u + v * v).sqrt();
            if r < diag * 0.03 {
                continue;
            }
            // Check radial symmetry: face normal lies near the meridional plane (perpendicular to tangent!)
            let tang = (bv * u - bu * v) / r;
            if f_normals[fi].dot(tang).abs() <= 0.34 {
                ax_min = ax_min.min(ax);
                ax_max = ax_max.max(ax);
                let ang = v.atan2(u);
                let ab = (((ang + std::f32::consts::PI) / std::f32::consts::TAU) * 16.0)
                    .floor()
                    .clamp(0.0, 15.0) as u32;
                profile_pts.push((ax, r, ab));
            }
        }

        let ax_span = ax_max - ax_min;
        if profile_pts.len() >= 64 && ax_span > diag * 0.05 {
            let bin_w = (diag * 0.011).max(ax_span / 64.0).max(1e-4);
            let n_bins = ((ax_span / bin_w).ceil() as usize + 1).clamp(8, 80);
            let mut max_r = vec![0.0f32; n_bins];
            let mut min_r = vec![f32::INFINITY; n_bins];
            let mut wrap_mask = vec![0u32; n_bins];

            for &(ax, r, ab) in &profile_pts {
                let b = (((ax - ax_min) / bin_w) as usize).min(n_bins - 1);
                if r > max_r[b] {
                    max_r[b] = r;
                }
                if r < min_r[b] {
                    min_r[b] = r;
                }
                wrap_mask[b] |= 1u32 << ab;
            }

            // Build fast spatial hash of mesh face centers to verify candidate circles sit ON surface
            let prox_r = diag * 0.032;
            let prox_r2 = prox_r * prox_r;
            let inv_p = 1.0 / prox_r;
            let mut surf_grid: FxHashMap<(i32, i32, i32), Vec<Vec3>> = FxHashMap::default();
            let stride = (f_centers.len() / 6000).max(1);
            for &fc in f_centers.iter().step_by(stride) {
                surf_grid
                    .entry((
                        (fc.x * inv_p).floor() as i32,
                        (fc.y * inv_p).floor() as i32,
                        (fc.z * inv_p).floor() as i32,
                    ))
                    .or_default()
                    .push(fc);
            }
            let near_mesh = |pt: Vec3| -> bool {
                let gx = (pt.x * inv_p).floor() as i32;
                let gy = (pt.y * inv_p).floor() as i32;
                let gz = (pt.z * inv_p).floor() as i32;
                for dx in -1..=1 {
                    for dy in -1..=1 {
                        for dz in -1..=1 {
                            if let Some(bucket) = surf_grid.get(&(gx + dx, gy + dy, gz + dz)) {
                                for &fc in bucket {
                                    if pt.distance_squared(fc) <= prox_r2 {
                                        return true;
                                    }
                                }
                            }
                        }
                    }
                }
                false
            };

            // Score outer envelope profile `max_r[b]` for rolled lips (local maxima) & groove steps!
            let mut prof_cands: Vec<(f32, f32, f32)> = Vec::new(); // (score, ax, r)
            for b in 0..n_bins {
                if wrap_mask[b].count_ones() < 12 || max_r[b] < diag * 0.05 {
                    continue;
                }
                let r_cur = max_r[b];
                let r_prev = if b > 0 && wrap_mask[b - 1].count_ones() >= 10 {
                    max_r[b - 1]
                } else {
                    r_cur * 0.92
                };
                let r_next = if b + 1 < n_bins && wrap_mask[b + 1].count_ones() >= 10 {
                    max_r[b + 1]
                } else {
                    r_cur * 0.92
                };
                let curv = (2.0 * r_cur - r_prev - r_next).abs();
                let is_lip_peak = r_cur >= r_prev && r_cur >= r_next && curv > diag * 0.004;
                let is_groove = r_cur <= r_prev && r_cur <= r_next && curv > diag * 0.005;
                let is_step = (r_next - r_prev).abs() > diag * 0.012 && curv > diag * 0.004;
                if is_lip_peak || is_groove || is_step {
                    let ax_pos = ax_min + (b as f32 + 0.5) * bin_w;
                    let boost = if is_lip_peak { 1.5 } else { 1.0 };
                    prof_cands.push((curv * r_cur * boost, ax_pos, r_cur));
                }
            }

            prof_cands.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(Ordering::Equal));
            let mut added_prof = 0usize;
            for (_, ax_pos, r_val) in prof_cands {
                if added_prof >= 8 {
                    break;
                }
                let center = axis_base + axis * ax_pos;
                if is_dup_circle(&circles, center, axis, r_val) {
                    continue;
                }
                let pts = make_circle_pts(center, axis, r_val, 36);
                let ok_cnt = pts.iter().filter(|&&pt| near_mesh(pt)).count();
                if ok_cnt * 4 >= pts.len() * 3 {
                    circles.push(FittedCircle {
                        center,
                        normal: axis,
                        radius: r_val,
                        is_coaxial_profile: true,
                        is_hole_bore: false,
                        points: pts,
                    });
                    added_prof += 1;
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // PART 3: Smooth Flowing Feature Curves & Straight Structural Ribs/Lines
    //         (Back-face ribs, webbing spokes, rounded bevels & organic ridges!)
    // -------------------------------------------------------------------------
    let cos_corner = 52.0f32.to_radians().cos();
    let mut scored_curves: Vec<(f32, Vec<Vec3>)> = Vec::new();

    for (prio, chain) in non_circle_chains {
        // Split chain at sharp kinks (> 52°) so straight ribs & curved arcs separate cleanly
        let mut segments: Vec<Vec<Vec3>> = Vec::new();
        let mut cur_seg = vec![chain[0]];
        for i in 1..chain.len() {
            cur_seg.push(chain[i]);
            if i + 1 < chain.len() {
                let d0 = (chain[i] - chain[i - 1]).normalize_or_zero();
                let d1 = (chain[i + 1] - chain[i]).normalize_or_zero();
                if d0.length_squared() > 0.5 && d1.length_squared() > 0.5 && d0.dot(d1) < cos_corner
                {
                    if cur_seg.len() >= 4 {
                        segments.push(cur_seg);
                    }
                    cur_seg = vec![chain[i]];
                }
            }
        }
        if cur_seg.len() >= 4 {
            segments.push(cur_seg);
        }

        let min_len_req = if prio == 0 {
            min_guide_len * 0.72
        } else if prio == 1 {
            min_guide_len * 0.92
        } else {
            min_guide_len * 1.15
        };
        let min_span_req = if prio == 2 {
            min_guide_span * 1.05
        } else {
            min_guide_span * 0.90
        };
        let prio_w = match prio {
            0 => 1.5,
            1 => 1.2,
            _ => 0.95,
        };

        for mut seg in segments {
            let len = polyline_length(&seg);
            let span3 = chain_bbox_diag(&seg);
            let end_dist = seg[0].distance(*seg.last().unwrap());
            let linearity = if len > 1e-5 { end_dist / len } else { 0.0 };
            let is_straight = linearity >= 0.90 && len >= diag * 0.038 && span3 >= diag * 0.035;
            if !is_straight && (len < min_len_req || span3 < min_span_req) {
                continue;
            }
            // Endpoint-locked Taubin fairing (3 passes) turns jagged triangle edges into smooth curves/lines!
            let is_closed = seg.len() >= 6 && end_dist <= diag * 0.015;
            let n = seg.len();
            for _ in 0..3 {
                for &w in &[0.45f32, -0.36f32] {
                    let prev = seg.clone();
                    for i in 0..n {
                        if !is_closed && (i == 0 || i + 1 == n) {
                            continue;
                        }
                        let a = if i == 0 { prev[n - 2] } else { prev[i - 1] };
                        let b = if i + 1 == n { prev[1] } else { prev[i + 1] };
                        let mid = (a + b) * 0.5;
                        seg[i] = prev[i] + (mid - prev[i]) * w;
                    }
                    if is_closed && n >= 2 {
                        seg[n - 1] = seg[0];
                    }
                }
            }
            let straight_boost = if is_straight { 1.45 } else { 1.0 };
            scored_curves.push((len * prio_w * straight_boost, seg));
        }
    }

    scored_curves.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(Ordering::Equal));
    let rem_budget = 72usize.saturating_sub(smooth_curves.len());
    smooth_curves.extend(scored_curves.into_iter().take(rem_budget).map(|(_, c)| c));

    (circles, smooth_curves)
}

/// Partitions `mesh` into clean macro feature regions combining **BOTH** fitted geometric shapes
/// (planes, cylinders/bevels, spheres) **AND** sharp corner/rim creases (`>= 26°`), then absorbs
/// tiny noise islands (`< 0.35%` area) into their dominant smooth neighbor so loop pillowing
/// operates strictly on meaningful structural regions!
fn build_unified_feature_regions(
    n_faces: usize,
    ef: &FxHashMap<(u32, u32), Vec<usize>>,
    face_prim_id: &[Option<usize>],
    raw_normals: &[Vec3],
    f_areas: &[f32],
    total_area: f32,
    cos_sharp: f32,
) -> (Vec<u32>, usize) {
    if n_faces == 0 {
        return (Vec::new(), 0);
    }

    // Build face adjacency with barrier flags (blocked if different primitive OR sharp crease)
    let mut adj: Vec<Vec<(usize, bool, bool)>> = vec![Vec::new(); n_faces];
    for fs in ef.values() {
        if fs.len() == 2 {
            let f0 = fs[0];
            let f1 = fs[1];
            let diff_prim = face_prim_id[f0] != face_prim_id[f1];
            let is_sharp = raw_normals[f0].dot(raw_normals[f1]) < cos_sharp;
            adj[f0].push((f1, diff_prim, is_sharp));
            adj[f1].push((f0, diff_prim, is_sharp));
        }
    }

    // 1. Connected-component flood fill across non-barrier edges
    let mut region = vec![u32::MAX; n_faces];
    let mut reg_areas: Vec<f32> = Vec::new();
    let mut reg_faces: Vec<Vec<usize>> = Vec::new();
    let mut q = VecDeque::new();

    for start in 0..n_faces {
        if region[start] != u32::MAX {
            continue;
        }
        let rid = reg_areas.len() as u32;
        region[start] = rid;
        q.push_back(start);
        let mut area = 0.0f32;
        let mut faces = Vec::new();
        while let Some(cur) = q.pop_front() {
            area += f_areas[cur];
            faces.push(cur);
            for &(nb, diff_prim, is_sharp) in &adj[cur] {
                if !diff_prim && !is_sharp && region[nb] == u32::MAX {
                    region[nb] = rid;
                    q.push_back(nb);
                }
            }
        }
        reg_areas.push(area);
        reg_faces.push(faces);
    }

    // 2. Absorb tiny noisy fragments (< 0.35% total area or < 3 faces) into their best neighbor
    let min_keep_area = total_area * 0.0035;
    let mut order: Vec<usize> = (0..reg_areas.len()).collect();
    order.sort_by(|&a, &b| {
        reg_areas[a]
            .partial_cmp(&reg_areas[b])
            .unwrap_or(Ordering::Equal)
    });

    for r_idx in order {
        if reg_faces[r_idx].is_empty() {
            continue;
        }
        if reg_areas[r_idx] >= min_keep_area && reg_faces[r_idx].len() >= 3 {
            continue;
        }
        // Score neighbor regions (prefer non-sharp shared boundaries!)
        let mut nb_scores: FxHashMap<u32, f32> = FxHashMap::default();
        for &fi in &reg_faces[r_idx] {
            for &(nb, _, is_sharp) in &adj[fi] {
                let nr = region[nb];
                if nr != r_idx as u32 {
                    let w = if is_sharp { 0.25 } else { 2.0 };
                    *nb_scores.entry(nr).or_insert(0.0) += w;
                }
            }
        }
        if let Some((&best_nb, _)) = nb_scores
            .iter()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(Ordering::Equal))
        {
            let moving = std::mem::take(&mut reg_faces[r_idx]);
            let add_a = reg_areas[r_idx];
            reg_areas[r_idx] = 0.0;
            reg_areas[best_nb as usize] += add_a;
            for fi in moving {
                region[fi] = best_nb;
                reg_faces[best_nb as usize].push(fi);
            }
        }
    }

    // 3. Compact region IDs cleanly to 0..region_count
    let mut remap: FxHashMap<u32, u32> = FxHashMap::default();
    let mut next_id = 0u32;
    for r in &mut region {
        let mapped = *remap.entry(*r).or_insert_with(|| {
            let id = next_id;
            next_id += 1;
            id
        });
        *r = mapped;
    }

    (region, next_id as usize)
}

/// Fast feature-preserving bilateral mesh denoising used internally before Shape/Pinch detection
/// when `detail_threshold > 0`, erasing tiny cast lettering & scan speckles without blurring corners!
fn bilateral_denoise_mesh_for_features(mesh: &mut PolyMesh, detail_threshold: f32) {
    let n_verts = mesh.positions.len();
    if n_verts < 16 || mesh.faces.is_empty() {
        return;
    }
    let diag = mesh.bbox_diag().max(1e-4);
    let max_disp = (detail_threshold.clamp(0.0, 1.0) * 0.014) * diag;
    let max_disp2 = max_disp * max_disp;
    let adj = mesh.build_vertex_neighbors();
    let orig = mesh.positions.clone();
    let iters = (2.0 + detail_threshold * 5.0).round() as usize;
    let inv_sig2 = 1.0 / (0.14f32 * 0.14f32);

    for _ in 0..iters {
        let v_normals = mesh.compute_vertex_normals();
        let prev = mesh.positions.clone();
        mesh.positions
            .par_iter_mut()
            .enumerate()
            .for_each(|(vi, out_p)| {
                let nbs = &adj[vi];
                if nbs.is_empty() {
                    return;
                }
                let p = prev[vi];
                let vn = v_normals[vi];
                if vn.length_squared() < 0.25 {
                    return;
                }
                let mut w_sum = 0.0f32;
                let mut h_sum = 0.0f32;
                for &ni in nbs {
                    let j = ni as usize;
                    let nd = vn.dot(v_normals[j]).clamp(0.0, 1.0);
                    let diff = 1.0 - nd;
                    let w = (-(diff * diff) * inv_sig2).exp();
                    let h_proj = (prev[j] - p).dot(vn);
                    w_sum += w;
                    h_sum += w * h_proj;
                }
                if w_sum > 1e-6 {
                    let mut cand = p + vn * ((h_sum / w_sum) * 0.55);
                    let total_d = cand - orig[vi];
                    let d2 = total_d.length_squared();
                    if d2 > max_disp2 {
                        cand = orig[vi] + total_d * (max_disp / d2.sqrt());
                    }
                    *out_p = cand;
                }
            });
    }
}

/// **Universal Detail-Threshold Bump Flattener (Works on ALL Shapes — CAD, Rims, Pumps & Organic!):**
/// Flattens small surface bumps, embossed cast lettering, scan dimples, and micro-ripples smaller
/// than `detail_threshold * 1.4%` of model diagonal while strictly preserving macro shapes,
/// deep cutouts, and sharp corners!
///
/// 1. **Analytical Macro-Shape Flattening:** Vertices sitting within `bump_tol` of a fitted Plane
///    or Cylinder (with agreeing normal) smoothly snap onto the exact analytical surface — turning
///    bumpy scanned rim barrels & flat mounting pads mathematically crisp!
/// 2. **Volume-Preserving Bilateral Taubin Smoothing:** Universally melts small freeform/organic
///    bumps (`<= bump_tol`) without shrinking volume or softening sharp creases (`>= 28°`).
pub fn flatten_small_bumps_universal(
    mesh: &mut PolyMesh,
    analysis: &ShapeAnalysis,
    detail_threshold: f32,
    pinned: Option<&[bool]>,
) {
    let dt = detail_threshold.clamp(0.0, 1.0);
    let n_verts = mesh.positions.len();
    if dt <= 0.01 || n_verts < 16 || mesh.faces.is_empty() {
        return;
    }

    let diag = mesh.bbox_diag().max(1e-4);
    let bump_tol = (dt * 0.009) * diag;
    let bump_tol2 = bump_tol * bump_tol;
    let orig = mesh.positions.clone();

    // Pass A: Analytical Plane & Cylinder Macro-Flattening (eliminates cast stamps & barrel ripples
    // without touching rolled rim lips or flange transitions!)
    let active_prims: Vec<&FittedPrimitive> = analysis
        .primitives
        .iter()
        .filter(|p| matches!(p.kind, PrimitiveKind::Plane | PrimitiveKind::Cylinder))
        .collect();

    if !active_prims.is_empty() {
        let v_normals = mesh.compute_vertex_normals();
        struct PrimProj {
            kind: PrimitiveKind,
            axis: Vec3,
            origin: Vec3,
            bu: Vec3,
            bv: Vec3,
            radius: f32,
            taper_slope: f32,
            ax_min: f32,
            ax_max: f32,
            radial_sign: i8,
        }
        let projs: Vec<PrimProj> = active_prims
            .iter()
            .map(|p| {
                let (bu, bv) = ortho_basis(p.axis);
                // Keep STRICTLY inside the fitted barrel span (zero overhang onto rolled rim lips!)
                PrimProj {
                    kind: p.kind,
                    axis: p.axis,
                    origin: p.origin,
                    bu,
                    bv,
                    radius: p.radius,
                    taper_slope: p.taper_slope,
                    ax_min: p.axial_span.0,
                    ax_max: p.axial_span.1,
                    radial_sign: p.radial_sign,
                }
            })
            .collect();

        mesh.positions
            .par_iter_mut()
            .enumerate()
            .for_each(|(vi, pos)| {
                if pinned.and_then(|m| m.get(vi).copied()).unwrap_or(false) {
                    return;
                }
                let p = *pos;
                let vn = v_normals[vi];
                if vn.length_squared() < 0.25 {
                    return;
                }
                let mut best_d = bump_tol;
                let mut best_target: Option<Vec3> = None;

                for pr in &projs {
                    match pr.kind {
                        PrimitiveKind::Plane => {
                            if vn.dot(pr.axis).abs() < 0.78 {
                                continue;
                            }
                            let d = (p - pr.origin).dot(pr.axis);
                            let ad = d.abs();
                            if ad < best_d {
                                best_d = ad;
                                best_target = Some(p - pr.axis * d);
                            }
                        }
                        PrimitiveKind::Cylinder => {
                            let rel = p - pr.origin;
                            let ax = rel.dot(pr.axis);
                            if ax < pr.ax_min || ax > pr.ax_max {
                                continue;
                            }
                            let u = rel.dot(pr.bu);
                            let v = rel.dot(pr.bv);
                            let r = (u * u + v * v).sqrt();
                            if r < 1e-5 {
                                continue;
                            }
                            let r_exp = (pr.radius + pr.taper_slope * ax).max(diag * 0.004);
                            let dr = r - r_exp;
                            let ad = dr.abs();
                            if ad >= best_d {
                                continue;
                            }
                            let rad = (pr.bu * u + pr.bv * v) / r;
                            let exp_n = (rad - pr.axis * pr.taper_slope).normalize_or_zero();
                            let nd = vn.dot(exp_n);
                            let norm_ok = if pr.radial_sign > 0 {
                                nd >= 0.86
                            } else if pr.radial_sign < 0 {
                                nd <= -0.86
                            } else {
                                nd.abs() >= 0.86
                            };
                            if norm_ok {
                                best_d = ad;
                                best_target = Some(pr.origin + pr.axis * ax + rad * r_exp);
                            }
                        }
                        _ => {}
                    }
                }

                if let Some(target) = best_target {
                    let frac = (best_d / bump_tol).clamp(0.0, 1.0);
                    let w = 0.90 * (1.0 - frac * frac * 0.35);
                    *pos = p.lerp(target, w);
                }
            });
    }

    // Pass B: Universal Edge-Preserving Bilateral Taubin Smoothing (shrink-free & thin-lip-safe!)
    let adj = mesh.build_vertex_neighbors();
    let iters = (2.0 + dt * 4.0).round() as usize;
    let inv_sig2 = 1.0 / (0.085f32 * 0.085f32);

    for _ in 0..iters {
        let v_normals = mesh.compute_vertex_normals();
        // Taubin positive smooth step (+lambda) followed by volume-restoring negative step (mu)
        for &step_w in &[0.42f32, -0.34f32] {
            let prev = mesh.positions.clone();
            mesh.positions
                .par_iter_mut()
                .enumerate()
                .for_each(|(vi, out_p)| {
                    if pinned.and_then(|m| m.get(vi).copied()).unwrap_or(false) {
                        return;
                    }
                    let nbs = &adj[vi];
                    if nbs.is_empty() {
                        return;
                    }
                    let p = prev[vi];
                    let vn = v_normals[vi];
                    if vn.length_squared() < 0.25 {
                        return;
                    }
                    let mut w_sum = 0.0f32;
                    let mut avg = Vec3::ZERO;
                    for &ni in nbs {
                        let j = ni as usize;
                        let nd = vn.dot(v_normals[j]).clamp(0.0, 1.0);
                        let diff = 1.0 - nd;
                        let w = (-(diff * diff) * inv_sig2).exp();
                        w_sum += w;
                        avg += prev[j] * w;
                    }
                    if w_sum > 1e-6 {
                        let delta = (avg / w_sum) - p;
                        let mut cand = p + delta * step_w;
                        // Hard cap displacement to `bump_tol` from original surface so silhouettes never melt!
                        let total_d = cand - orig[vi];
                        let d2 = total_d.length_squared();
                        if d2 > bump_tol2 {
                            cand = orig[vi] + total_d * (bump_tol / d2.sqrt());
                        }
                        *out_p = cand;
                    }
                });
        }
    }
}

fn compute_principal_frame(
    primitives: &[FittedPrimitive],
    style: MeshStyle,
    use_symmetry_x: bool,
) -> Option<Mat3> {
    if !matches!(style, MeshStyle::HardSurface | MeshStyle::Hybrid) {
        return None;
    }

    let mut axes: Vec<(Vec3, f32)> = Vec::new();
    for p in primitives {
        match p.kind {
            PrimitiveKind::Plane => {
                axes.push((p.axis.normalize_or_zero(), p.area * 1.6));
                if p.tangent_u.length_squared() > 0.5 {
                    axes.push((p.tangent_u.normalize_or_zero(), p.area * 0.45));
                }
            }
            PrimitiveKind::Cylinder => {
                // Full 360° coaxial barrels & bores strongly anchor the principal rotational axis!
                axes.push((
                    p.axis.normalize_or_zero(),
                    p.area * (1.2 + 2.0 * p.wrap_fraction),
                ));
            }
            _ => {}
        }
    }
    if axes.is_empty() {
        return None;
    }

    let cos_merge = 12.0f32.to_radians().cos();
    let mut clusters: Vec<(Vec3, f32)> = Vec::new();
    for &(dir, w) in &axes {
        if dir.length_squared() < 0.5 {
            continue;
        }
        let mut merged = false;
        for (cdir, cw) in clusters.iter_mut() {
            let dot = cdir.dot(dir);
            if dot.abs() >= cos_merge {
                let aligned = if dot < 0.0 { -dir } else { dir };
                *cdir = (*cdir * *cw + aligned * w).normalize_or_zero();
                *cw += w;
                merged = true;
                break;
            }
        }
        if !merged {
            clusters.push((dir, w));
        }
    }
    clusters.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal));

    let (ex, ey, ez) = if use_symmetry_x {
        let ex = Vec3::X;
        let mut best_y = Vec3::Y;
        let mut best_w = 0.0f32;
        for &(cdir, cw) in &clusters {
            let proj = Vec3::new(0.0, cdir.y, cdir.z);
            if proj.length() > 0.5 && cw > best_w {
                best_y = proj.normalize();
                best_w = cw;
            }
        }
        let ez = ex.cross(best_y).normalize_or_zero();
        (ex, best_y, ez)
    } else {
        let a0 = clusters[0].0.normalize_or_zero();
        let mut a1_opt = None;
        for &(cdir, _) in clusters.iter().skip(1) {
            if cdir.dot(a0).abs() < 0.35 {
                let orth = (cdir - a0 * cdir.dot(a0)).normalize_or_zero();
                if orth.length_squared() > 0.5 {
                    a1_opt = Some(orth);
                    break;
                }
            }
        }
        let a1 = a1_opt.unwrap_or_else(|| ortho_basis(a0).0);
        let a2 = a0.cross(a1).normalize_or_zero();
        (a0, a1, a2)
    };

    if ex.length_squared() < 0.5 || ey.length_squared() < 0.5 || ez.length_squared() < 0.5 {
        return None;
    }

    let world_axes = [Vec3::X, Vec3::Y, Vec3::Z];
    let cos_4deg = 4.0f32.to_radians().cos();
    let aligned_x = world_axes.iter().any(|w| ex.dot(*w).abs() >= cos_4deg);
    let aligned_y = world_axes.iter().any(|w| ey.dot(*w).abs() >= cos_4deg);
    let aligned_z = world_axes.iter().any(|w| ez.dot(*w).abs() >= cos_4deg);
    if aligned_x && aligned_y && aligned_z {
        return None;
    }

    Some(Mat3::from_cols(ex, ey, ez))
}

/// Builds a crisp color-coded 3D preview map of the fitted macro-shapes & clean macro guide loops:
/// - **Planes:** Cool Steel Blue
/// - **Cylinders / Tubes / Limbs:** Vibrant Emerald Teal
/// - **Spheres / Domes:** Electric Violet
/// - **Freeform / Organic:** Warm Neutral Clay
/// - **Primary Lines (Cyan):** Filtered Macro Auto-Guide Loops (zero noisy tiny scraps!)
/// - **Support Lines (Magenta):** Macro Cylinder Collar Rings
pub fn build_shape_preview_heatmap(mesh: &PolyMesh, analysis: &ShapeAnalysis) -> HeatmapPayload {
    let n_verts = mesh.positions.len();
    let mut v_col = vec![[0.0f32; 3]; n_verts];
    let mut v_cnt = vec![0u32; n_verts];

    for (fi, f) in mesh.faces.iter().enumerate() {
        let kind = analysis
            .face_kind
            .get(fi)
            .copied()
            .unwrap_or(PrimitiveKind::Freeform);
        let pid = analysis.face_prim_id.get(fi).copied().flatten().unwrap_or(0);
        let tint = ((pid * 37) % 100) as f32 / 100.0;

        let c = match kind {
            PrimitiveKind::Plane => [
                0.18 + 0.14 * tint,
                0.52 + 0.16 * (1.0 - tint),
                0.86 + 0.10 * tint,
            ],
            PrimitiveKind::Cylinder => [
                0.10 + 0.10 * tint,
                0.78 + 0.16 * (1.0 - tint),
                0.56 + 0.18 * tint,
            ],
            PrimitiveKind::Sphere => [
                0.62 + 0.16 * tint,
                0.34 + 0.14 * (1.0 - tint),
                0.88 + 0.08 * tint,
            ],
            PrimitiveKind::Freeform => [0.58, 0.56, 0.54],
        };

        for &vi in f {
            let i = vi as usize;
            v_col[i][0] += c[0];
            v_col[i][1] += c[1];
            v_col[i][2] += c[2];
            v_cnt[i] += 1;
        }
    }

    let mut vertex_colors = Vec::with_capacity(n_verts * 3);
    for i in 0..n_verts {
        let inv = if v_cnt[i] > 0 {
            1.0 / (v_cnt[i] as f32)
        } else {
            1.0
        };
        vertex_colors.push(v_col[i][0] * inv);
        vertex_colors.push(v_col[i][1] * inv);
        vertex_colors.push(v_col[i][2] * inv);
    }

    // Draw ONLY the clean, filtered macro auto-guides (no 1,200 noisy seam scraps!)
    let mut primary_lines = Vec::new();
    let mut primary_seg_count = 0usize;
    for guide in &analysis.auto_guides {
        for w in guide.windows(2) {
            primary_lines.extend_from_slice(&[w[0].x, w[0].y, w[0].z, w[1].x, w[1].y, w[1].z]);
            primary_seg_count += 1;
        }
    }

    let mut support_lines = Vec::new();
    let mut ring_seg_count = 0usize;
    for ring in &analysis.ring_loops {
        for w in ring.windows(2) {
            support_lines.extend_from_slice(&[w[0].x, w[0].y, w[0].z, w[1].x, w[1].y, w[1].z]);
            ring_seg_count += 1;
        }
    }

    HeatmapPayload {
        vertex_colors,
        primary_lines,
        support_lines,
        primary_edge_count: primary_seg_count,
        support_edge_count: ring_seg_count,
        patch_count: analysis.primitives.len(),
    }
}

pub fn project_shape_preview_to_full_mesh(
    full_mesh: &PolyMesh,
    proxy_mesh: &PolyMesh,
    analysis: &ShapeAnalysis,
) -> HeatmapPayload {
    if full_mesh.positions.len() == proxy_mesh.positions.len()
        && full_mesh.faces.len() == proxy_mesh.faces.len()
    {
        return build_shape_preview_heatmap(full_mesh, analysis);
    }

    let proxy_hm = build_shape_preview_heatmap(proxy_mesh, analysis);
    let diag = full_mesh.bbox_diag().max(1e-4);
    let cell = (diag / 110.0).max(1e-4);
    let inv = 1.0 / cell;

    let mut grid: FxHashMap<(i32, i32, i32), Vec<usize>> =
        FxHashMap::with_capacity_and_hasher(proxy_mesh.positions.len() / 2 + 1, Default::default());
    for (vi, &p) in proxy_mesh.positions.iter().enumerate() {
        let key = (
            (p.x * inv).floor() as i32,
            (p.y * inv).floor() as i32,
            (p.z * inv).floor() as i32,
        );
        grid.entry(key).or_default().push(vi);
    }

    let mut vertex_colors = vec![0.58f32; full_mesh.positions.len() * 3];
    for (vi, &p) in full_mesh.positions.iter().enumerate() {
        let cx = (p.x * inv).floor() as i32;
        let cy = (p.y * inv).floor() as i32;
        let cz = (p.z * inv).floor() as i32;
        let mut best_vi = None;
        let mut best_d2 = f32::INFINITY;
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(bucket) = grid.get(&(cx + dx, cy + dy, cz + dz)) {
                        for &pvi in bucket {
                            let d2 = p.distance_squared(proxy_mesh.positions[pvi]);
                            if d2 < best_d2 {
                                best_d2 = d2;
                                best_vi = Some(pvi);
                            }
                        }
                    }
                }
            }
        }
        if let Some(pvi) = best_vi {
            vertex_colors[vi * 3] = proxy_hm.vertex_colors[pvi * 3];
            vertex_colors[vi * 3 + 1] = proxy_hm.vertex_colors[pvi * 3 + 1];
            vertex_colors[vi * 3 + 2] = proxy_hm.vertex_colors[pvi * 3 + 2];
        } else {
            vertex_colors[vi * 3] = 0.58;
            vertex_colors[vi * 3 + 1] = 0.56;
            vertex_colors[vi * 3 + 2] = 0.54;
        }
    }

    HeatmapPayload {
        vertex_colors,
        primary_lines: proxy_hm.primary_lines,
        support_lines: proxy_hm.support_lines,
        primary_edge_count: proxy_hm.primary_edge_count,
        support_edge_count: proxy_hm.support_edge_count,
        patch_count: proxy_hm.patch_count,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::io::generate_demo_mesh;

    #[test]
    fn verify_auto_shape_detection_across_styles() {
        let hs = generate_demo_mesh("hard_surface");
        let hs_an = analyze_mesh_shapes(&hs, false);
        println!(
            "[ShapeFit hard_surface] style={:?} planes={} cyls={} spheres={} cov={:.1}% guides={} aligned={}",
            hs_an.style,
            hs_an.summary.plane_count,
            hs_an.summary.cylinder_count,
            hs_an.summary.sphere_count,
            hs_an.primitive_coverage * 100.0,
            hs_an.summary.auto_guide_count,
            hs_an.summary.aligned_frame
        );
        assert!(
            matches!(hs_an.style, MeshStyle::HardSurface | MeshStyle::Hybrid),
            "hard_surface should classify as HardSurface or Hybrid, got {:?}",
            hs_an.style
        );
        assert!(hs_an.primitives.len() <= MAX_MACRO_PRIMITIVES);
        assert!(hs_an.summary.auto_guide_count <= MAX_AUTO_GUIDES);
        assert!(hs_an.summary.plane_count >= 3, "Should detect major flat planes");

        let rot = Mat3::from_rotation_y(37.0f32.to_radians())
            * Mat3::from_rotation_x(21.0f32.to_radians());
        let mut hs_rot = hs.clone();
        for p in &mut hs_rot.positions {
            *p = rot * *p;
        }
        let rot_an = analyze_mesh_shapes(&hs_rot, false);
        println!(
            "[ShapeFit rotated_hard_surface] style={:?} planes={} cyls={} spheres={} aligned={}",
            rot_an.style,
            rot_an.summary.plane_count,
            rot_an.summary.cylinder_count,
            rot_an.summary.sphere_count,
            rot_an.summary.aligned_frame
        );
        assert!(
            rot_an.principal_frame.is_some(),
            "Rotated hard-surface mesh should automatically detect a principal alignment frame!"
        );

        let org = generate_demo_mesh("organic_sculpt");
        let org_an = analyze_mesh_shapes(&org, false);
        println!(
            "[ShapeFit organic_sculpt] style={:?} planes={} cyls={} spheres={} cov={:.1}% guides={}",
            org_an.style,
            org_an.summary.plane_count,
            org_an.summary.cylinder_count,
            org_an.summary.sphere_count,
            org_an.primitive_coverage * 100.0,
            org_an.summary.auto_guide_count
        );
        assert_eq!(org_an.style, MeshStyle::Organic, "Organic mesh with spheres/tubes must stay Organic");
        assert!(org_an.primitives.len() <= 6, "Organic mesh should fit minimal macro shapes only");
        assert!(org_an.summary.plane_count == 0, "Organic mesh should not spawn fake flat planes");
        assert!(org_an.summary.auto_guide_count <= MAX_AUTO_GUIDES);
    }

    #[test]
    #[ignore]
    fn verify_water_pump_real_mesh() {
        let p = std::path::Path::new(r"C:\Users\sande\Downloads\Water pump SP2_SmartQuad.obj");
        if !p.is_file() {
            println!("Water pump file not found, skipping.");
            return;
        }
        let t0 = std::time::Instant::now();
        let mesh = crate::engine::io::load_mesh(p).expect("load water pump");
        println!(
            "[WaterPump] Loaded {} verts, {} faces in {:.2}s (diag={:.3})",
            mesh.positions.len(),
            mesh.faces.len(),
            t0.elapsed().as_secs_f32(),
            mesh.bbox_diag()
        );

        let t_proxy = std::time::Instant::now();
        let proxy = mesh.build_display_proxy(90_000);
        println!(
            "[WaterPump] Proxy: {} verts, {} faces in {:.2}s",
            proxy.positions.len(),
            proxy.faces.len(),
            t_proxy.elapsed().as_secs_f32()
        );

        let t_fit = std::time::Instant::now();
        let sa = analyze_mesh_shapes(&proxy, false);
        println!(
            "[WaterPump ShapeFit ({:.2}s)] style={:?} ({}) planes={} cyls={} spheres={} cov={:.1}% guides={} rings={} aligned={}",
            t_fit.elapsed().as_secs_f32(),
            sa.style,
            sa.summary.style_label,
            sa.summary.plane_count,
            sa.summary.cylinder_count,
            sa.summary.sphere_count,
            sa.primitive_coverage * 100.0,
            sa.summary.auto_guide_count,
            sa.ring_loops.len(),
            sa.summary.aligned_frame
        );
        let total_area: f32 = (0..proxy.faces.len()).map(|fi| proxy.face_area(fi)).sum::<f32>().max(1e-6);
        for prim in &sa.primitives {
            println!(
                "   - {:?} #{}: area={:.2}% faces={} r={:.3} taper={:.3} span={:.3}",
                prim.kind,
                prim.id,
                prim.area / total_area * 100.0,
                prim.faces.len(),
                prim.radius,
                prim.taper_slope,
                prim.axial_span.1 - prim.axial_span.0
            );
        }

        // Benchmark Minimum Auto with Max Face Cap = 350,000 on the real 1.29M water pump!
        let t_bvh = std::time::Instant::now();
        let bvh = crate::engine::bvh::SurfaceBvh::build(&mesh);
        println!("[WaterPump] BVH built in {:.2}s (gpu={})", t_bvh.elapsed().as_secs_f32(), bvh.is_gpu_accelerated());

        let cancel = std::sync::atomic::AtomicBool::new(false);
        let t_min = std::time::Instant::now();
        let rep = crate::engine::minimal::minimum_auto_remesh(
            &mesh,
            &bvh,
            &sa,
            &[],
            0.5,
            None,
            Some(350_000),
            false,
            true,
            "auto",
            None,
            &cancel,
        )
        .expect("minimum_auto on water pump");
        let (mh, _) = rep.mesh.analyze_health_and_poles_opts(false);
        println!(
            "[WaterPump MinimumAuto (Balanced, Cap=350k)] {:.2}s -> {} faces ({:.1}% quads) watertight={} open={} nm={} err={:.3}%",
            t_min.elapsed().as_secs_f32(),
            mh.face_count,
            mh.quad_percent,
            mh.is_watertight,
            mh.open_edges,
            mh.non_manifold_edges,
            rep.max_error_pct
        );

        // Benchmark Smart Auto (Parallel Surface Nets, Target=40,000) on the real water pump!
        let t_sn = std::time::Instant::now();
        let sn_base = crate::engine::remesh::field_aligned_quad_remesh(
            &mesh,
            &bvh,
            20_000,
            &FxHashSet::default(),
            &sa.auto_guides,
            0.78,
            false,
            true,
            sa.principal_frame,
            matches!(sa.style, MeshStyle::HardSurface),
            "auto",
            Some(true),
            &cancel,
        )
        .expect("surface nets on water pump");
        let (sn_final, ref_cnt) = crate::engine::adaptive::adaptive_quad_3to1_refine(
            &sn_base,
            &bvh,
            10.5,
            0.50,
            Some(40_000),
            &cancel,
        )
        .expect("adaptive refine on water pump");
        let (sh, _) = sn_final.analyze_health_and_poles_opts(false);
        println!(
            "[WaterPump SmartAuto (Target=40k)] {:.2}s -> base={} final={} faces ({:.1}% quads) refined={} watertight={} open={} nm={}",
            t_sn.elapsed().as_secs_f32(),
            sn_base.faces.len(),
            sh.face_count,
            sh.quad_percent,
            ref_cnt,
            sh.is_watertight,
            sh.open_edges,
            sh.non_manifold_edges
        );
    }

    #[test]
    #[ignore]
    fn verify_car_rim_real_mesh() {
        let p = std::path::Path::new(r"C:\Users\sande\Documents\car-rim-stl\car-rim.stl");
        if !p.is_file() {
            println!("Car rim file not found, skipping.");
            return;
        }
        let t0 = std::time::Instant::now();
        let mesh = crate::engine::io::load_mesh(p).expect("load car rim");
        let (mn, mx) = mesh.bbox();
        let ext = mx - mn;
        let diag = mesh.bbox_diag();
        let (sh_src, _) = mesh.analyze_health_and_poles_opts(false);
        let src_v = mesh.positions.len() as i64;
        let src_f = mesh.faces.len() as i64;
        let src_e = (src_f * 3) / 2;
        let src_genus = (2 * (sh_src.islands as i64) - (src_v - src_e + src_f)) / 2;
        println!(
            "[CarRim] Loaded {} verts, {} faces in {:.2}s | ext=({:.3}, {:.3}, {:.3}) diag={:.3} | src_wt={} islands={} src_genus={}",
            mesh.positions.len(),
            mesh.faces.len(),
            t0.elapsed().as_secs_f32(),
            ext.x,
            ext.y,
            ext.z,
            diag,
            sh_src.is_watertight,
            sh_src.islands,
            src_genus
        );

        let t_proxy = std::time::Instant::now();
        let proxy = mesh.build_display_proxy(90_000);
        println!(
            "[CarRim] Proxy: {} verts, {} faces in {:.2}s",
            proxy.positions.len(),
            proxy.faces.len(),
            t_proxy.elapsed().as_secs_f32()
        );

        let t_fit = std::time::Instant::now();
        let sa = analyze_mesh_shapes(&proxy, false);
        println!(
            "[CarRim ShapeFit ({:.2}s)] style={:?} ({}) planes={} cyls={} spheres={} circles={} curves={} cov={:.1}% guides={} rings={} aligned={}",
            t_fit.elapsed().as_secs_f32(),
            sa.style,
            sa.summary.style_label,
            sa.summary.plane_count,
            sa.summary.cylinder_count,
            sa.summary.sphere_count,
            sa.summary.circle_count,
            sa.summary.curve_count,
            sa.primitive_coverage * 100.0,
            sa.summary.auto_guide_count,
            sa.ring_loops.len(),
            sa.summary.aligned_frame
        );
        for (ci, circ) in sa.circles.iter().enumerate() {
            println!(
                "   - Circle #{}: r={:.2}mm ({:.1}% diag) coaxial={} n=({:.2},{:.2},{:.2})",
                ci,
                circ.radius,
                circ.radius / diag * 100.0,
                circ.is_coaxial_profile,
                circ.normal.x,
                circ.normal.y,
                circ.normal.z
            );
        }
        if let Some(f) = sa.principal_frame {
            println!(
                "   OBB cols: X=({:.2},{:.2},{:.2}) Y=({:.2},{:.2},{:.2}) Z=({:.2},{:.2},{:.2})",
                f.x_axis.x, f.x_axis.y, f.x_axis.z,
                f.y_axis.x, f.y_axis.y, f.y_axis.z,
                f.z_axis.x, f.z_axis.y, f.z_axis.z
            );
        }
        let total_area: f32 = (0..proxy.faces.len())
            .map(|fi| proxy.face_area(fi))
            .sum::<f32>()
            .max(1e-6);
        for prim in &sa.primitives {
            println!(
                "   - {:?} #{}: area={:.2}% faces={} r={:.3} ({:.1}% diag) taper={:.3} span={:.3} axis=({:.2},{:.2},{:.2})",
                prim.kind,
                prim.id,
                prim.area / total_area * 100.0,
                prim.faces.len(),
                prim.radius,
                prim.radius / diag * 100.0,
                prim.taper_slope,
                prim.axial_span.1 - prim.axial_span.0,
                prim.axis.x,
                prim.axis.y,
                prim.axis.z
            );
        }

        let t_bvh = std::time::Instant::now();
        let bvh = crate::engine::bvh::SurfaceBvh::build(&mesh);
        println!(
            "[CarRim] BVH built in {:.2}s (gpu={})",
            t_bvh.elapsed().as_secs_f32(),
            bvh.is_gpu_accelerated()
        );

        let cancel = std::sync::atomic::AtomicBool::new(false);
        let t_sn = std::time::Instant::now();
        let sn_base = crate::engine::remesh::field_aligned_quad_remesh(
            &mesh,
            &bvh,
            80_000,
            &FxHashSet::default(),
            &sa.auto_guides,
            0.85,
            false,
            true,
            sa.principal_frame,
            matches!(sa.style, MeshStyle::HardSurface),
            "auto",
            Some(true),
            &cancel,
        )
        .expect("surface nets on car rim");
        let (bh, _) = sn_base.analyze_health_and_poles_opts(false);
        // Compute Euler genus indicator `V - E + F = 2*(1 - g)` to detect Swiss-cheese hole proliferation!
        // Real car rim has 1 hub hole + 5 lug holes + 5 spoke windows = ~11 genuine topological holes (g ≈ 11..15).
        // Swiss-cheese barrel has g = 80..300+!
        let v_cnt = sn_base.positions.len() as i64;
        let f_cnt = sn_base.faces.len() as i64;
        let e_cnt = (f_cnt * 2) as i64; // pure watertight quad mesh has E = 2*F
        let chi = v_cnt - e_cnt + f_cnt;
        let est_genus = (2 * (bh.islands as i64) - chi) / 2;
        // Measure max distance from source surface back to remesh (detects missing barrel patches!)
        let remesh_bvh = crate::engine::bvh::SurfaceBvh::build(&sn_base);
        let sample_pts: Vec<Vec3> = proxy
            .positions
            .iter()
            .step_by((proxy.positions.len() / 4000).max(1))
            .copied()
            .collect();
        let back_hits = remesh_bvh.nearest_point_batch(&sample_pts);
        let mut back_dists: Vec<f32> = back_hits
            .iter()
            .filter_map(|h| h.map(|(_, _, d2)| d2.sqrt() / diag * 100.0))
            .collect();
        back_dists.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
        let p95_err = back_dists.get((back_dists.len() * 95) / 100).copied().unwrap_or(0.0);
        let max_err = back_dists.last().copied().unwrap_or(0.0);
        // Count non-manifold pinch vertices (vertices with >= 2 disconnected quad fans)
        let mut v_faces: Vec<Vec<usize>> = vec![Vec::new(); sn_base.positions.len()];
        for (fi, f) in sn_base.faces.iter().enumerate() {
            for &vi in f {
                v_faces[vi as usize].push(fi);
            }
        }
        let mut pinch_verts = 0usize;
        for (vi, fs) in v_faces.iter().enumerate() {
            if fs.len() <= 2 { continue; }
            let mut visited = vec![false; fs.len()];
            visited[0] = true;
            let mut stack = vec![0usize];
            let mut seen_cnt = 1usize;
            while let Some(cur) = stack.pop() {
                let f1 = &sn_base.faces[fs[cur]];
                for (j, &fj_idx) in fs.iter().enumerate() {
                    if visited[j] { continue; }
                    let f2 = &sn_base.faces[fj_idx];
                    // Share another vertex besides `vi` (i.e. share an edge incident to `vi`)
                    if f1.iter().any(|&a| a as usize != vi && f2.contains(&a)) {
                        visited[j] = true;
                        stack.push(j);
                        seen_cnt += 1;
                    }
                }
            }
            if seen_cnt < fs.len() {
                pinch_verts += 1;
            }
        }
        println!(
            "[CarRim SurfaceNets (Target=80k)] {:.2}s -> faces={} ({:.1}% quads) watertight={} open={} nm={} islands={} pinch_verts={} est_genus={} (src={}) | src->remesh err p95={:.3}% max={:.3}%",
            t_sn.elapsed().as_secs_f32(),
            bh.face_count,
            bh.quad_percent,
            bh.is_watertight,
            bh.open_edges,
            bh.non_manifold_edges,
            bh.islands,
            pinch_verts,
            est_genus,
            src_genus,
            p95_err,
            max_err
        );

        // Diagnostic: measure actual wall thickness of car-rim barrel by shooting inward normal rays!
        let f_norms = proxy.compute_face_normals();
        let mut thicknesses: Vec<f32> = Vec::new();
        for fi in (0..proxy.faces.len()).step_by((proxy.faces.len() / 2000).max(1)) {
            let c = proxy.face_center(fi);
            let n = f_norms[fi];
            if n.length_squared() < 0.5 { continue; }
            if let Some((hp, _)) = bvh.raycast(c - n * 0.15, -n) {
                let d = c.distance(hp);
                if d > 0.2 && d < 60.0 {
                    thicknesses.push(d);
                }
            }
        }
        thicknesses.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
        if !thicknesses.is_empty() {
            let p10 = thicknesses[thicknesses.len() / 10];
            let p25 = thicknesses[thicknesses.len() / 4];
            let p50 = thicknesses[thicknesses.len() / 2];
            let p75 = thicknesses[(thicknesses.len() * 3) / 4];
            println!(
                "[CarRim Wall Thickness] n={} | p10={:.2}mm p25={:.2}mm median={:.2}mm p75={:.2}mm (area={:.0}mm^2, h@80k={:.2}mm)",
                thicknesses.len(),
                p10, p25, p50, p75,
                mesh.surface_area(),
                (1.22 * mesh.surface_area() / 80_000.0).sqrt()
            );
        }

        // Verify conformal quad-loop pillowing + bump flattening on the full 91K-quad Car Rim!
        let t_pil = std::time::Instant::now();
        let mut pillowed = sn_base.clone();
        let prep = crate::engine::pillowing::pillow_unified_feature_loops(
            &mut pillowed,
            &bvh,
            &proxy,
            &sa,
            &sa.auto_guides,
            true,
        );
        let (ph, _) = pillowed.analyze_health_and_poles_opts(false);
        println!(
            "[CarRim Pillowing] {:.2}s -> faces={} (+{} pillow quads, {} locked seam verts) quad={:.1}% wt={} open={} nm={}",
            t_pil.elapsed().as_secs_f32(),
            ph.face_count,
            prep.pillowed_quads,
            prep.seam_verts,
            ph.quad_percent,
            ph.is_watertight,
            ph.open_edges,
            ph.non_manifold_edges
        );
        assert!(ph.quad_percent > 99.9);
        assert!(ph.is_watertight);
        assert_eq!(ph.open_edges, 0);
        assert_eq!(ph.non_manifold_edges, 0);
        assert_eq!(pinch_verts, 0, "Manifold Multi-Component Surface Nets must emit 0 pinch vertices!");
        assert!(
            est_genus <= src_genus + 6,
            "Car rim remesh must have no Swiss-cheese barrel holes (got genus {} vs src {})",
            est_genus,
            src_genus
        );

        // Also test SmartAuto + Detail Threshold = 0.30 (flattening cast bumps!)
        let t_dt = std::time::Instant::now();
        let mut flattened = pillowed;
        flatten_small_bumps_universal(&mut flattened, &sa, 0.30, Some(&prep.seam_mask));
        let (fh, _) = flattened.analyze_health_and_poles_opts(false);
        println!(
            "[CarRim BumpFlatten (dt=0.30)] {:.2}s | faces={} wt={} open={} nm={}",
            t_dt.elapsed().as_secs_f32(),
            fh.face_count,
            fh.is_watertight,
            fh.open_edges,
            fh.non_manifold_edges
        );
    }
}
