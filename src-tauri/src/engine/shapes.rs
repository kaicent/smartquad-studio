use crate::engine::analyze::{
    compute_curvature_and_pinch_skeleton, extract_edge_chains, HeatmapPayload,
};
use crate::engine::mesh::PolyMesh;
use glam::{Mat3, Vec3};
use rustc_hash::{FxHashMap, FxHashSet};
use serde::Serialize;
use std::cmp::Ordering;
use std::collections::VecDeque;

/// Maximum total macro-shapes fitted to any mesh (supports complex multi-tube assemblies while staying parsimonious).
const MAX_MACRO_PRIMITIVES: usize = 24;
/// Maximum clean structural auto-guide loops kept (prevents noisy guide clutter on sculpted scans).
const MAX_AUTO_GUIDES: usize = 36;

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
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ShapeSummary {
    pub style: MeshStyle,
    pub style_label: String,
    pub plane_count: usize,
    pub cylinder_count: usize,
    pub sphere_count: usize,
    pub auto_guide_count: usize,
    pub primitive_coverage: f32,
    pub aligned_frame: bool,
}

#[derive(Clone, Debug)]
pub struct ShapeAnalysis {
    pub style: MeshStyle,
    pub primitives: Vec<FittedPrimitive>,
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
    /// Clean, filtered macro 3D guide curves ready for the remesher (fused shapes + corners!)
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
}

/// **Industrial Smoothed-Normal PCA Cylinder / Tapered-Tube & Sphere Detector:**
/// 1. Smooths face normals with 3 edge-preserving passes (removes cast-metal grain & proxy noise).
/// 2. Seeds connected local curved patches across a spatial grid covering the entire model and
///    runs 3x3 Normal-Covariance PCA — the smallest eigenvector yields the exact rotation-invariant
///    3D tube axis at ANY angle!
/// 3. Fits both straight cylinders AND slightly tapered cast tubes (`|dr/dt| <= 0.18`), refines
///    via least-squares circle + taper regression, and merges coaxial fragments cleanly.
fn discover_macro_curved_primitives(
    work: &PolyMesh,
    work_plane_assigned: &[bool],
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
            if r0 < diag * 0.008 || r0 > diag * 0.36 {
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
            if r_mid0 < diag * 0.008 || r_mid0 > diag * 0.36 {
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
            // Strict tube quality: tight radial RMS (< 4.8% of radius), strong normal agreement (>= 0.90),
            // and either strong wrap (>= 157° = 7/16 bins) or clearly elongated (>= 112° & span >= 0.95*r).
            // Keeps organic rounded heads/limbs clean while catching ALL real cylindrical pipes, necks & bosses!
            let shape_ok = (bins_hit >= 7 && span >= r_mid0 * 0.42)
                || (bins_hit >= 5 && span >= r_mid0 * 0.95);
            if inlier_area > best_area
                && inliers.len() >= 18
                && shape_ok
                && rms_r_rel <= 0.048
                && mean_ndot >= 0.90
            {
                let mid_ax = 0.5 * (ax_min + ax_max);
                let r_at_mid = (r_mid0 + slope0 * (mid_ax - t_mid0)).max(diag * 0.006);
                let origin = bu * cu + bv * cv + axis * mid_ax;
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
                    if r_new >= diag * 0.008 && r_new <= diag * 0.40 {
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

/// Fits a **minimal, parsimonious set of macro-shapes** (Planes, Cylinders/Tubes, Spheres/Domes)
/// directly onto `mesh`, merges coplanar/coaxial fragments, extracts ONLY clean long macro guide
/// loops (no tiny noisy scraps!), classifies the mesh style, and computes the Principal Orientation Frame.
pub fn analyze_mesh_shapes(mesh: &PolyMesh, use_symmetry_x: bool) -> ShapeAnalysis {
    let n_faces = mesh.faces.len();
    if n_faces == 0 || mesh.positions.is_empty() {
        return ShapeAnalysis {
            style: MeshStyle::Organic,
            primitives: Vec::new(),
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
        });
    }

    // =========================================================================
    // 2. SMOOTHED-NORMAL PCA CYLINDERS, TAPERED TUBES & MACRO-SPHERES (runs on <= 16k proxy!)
    //    Finds ALL real hose necks, bosses, pipes, and domes at ANY 3D orientation!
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

        let macro_curved = discover_macro_curved_primitives(
            ransac_ref,
            &ransac_plane_mask,
            diag,
            budget_left,
        );

        // Project each winning cylinder / tapered tube / sphere onto `mesh` in O(N)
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
            let r_tol = (spec.radius * 0.12).clamp(diag * 0.0045, diag * 0.024);
            let pad_ax = (spec.radius * 0.25).max(diag * 0.008);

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
                                f_normals[fi].dot(exp_n).abs() >= 0.82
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

            // Keep only the main connected component of this primitive (drop distant stray coincidences)
            if matched_area < min_curved_keep || matched_faces.len() < 12 {
                continue;
            }
            let in_set: FxHashSet<usize> = matched_faces.iter().copied().collect();
            let mut seen_c: FxHashSet<usize> = FxHashSet::default();
            let mut best_comp: Vec<usize> = Vec::new();
            let mut best_comp_area = 0.0f32;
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
                if carea > best_comp_area {
                    best_comp_area = carea;
                    best_comp = comp;
                }
            }

            if best_comp_area < min_curved_keep {
                continue;
            }

            let pid = primitives.len();
            let mut ax_min = f32::INFINITY;
            let mut ax_max = f32::NEG_INFINITY;
            for &fi in &best_comp {
                face_prim_id[fi] = Some(pid);
                face_kind[fi] = spec.kind;
                if spec.kind == PrimitiveKind::Cylinder {
                    let t = (f_centers[fi] - spec.origin).dot(spec.axis);
                    ax_min = ax_min.min(t);
                    ax_max = ax_max.max(t);
                }
            }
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
    // so both fitted shapes AND sharp corners/bevel ridges work together!
    let (pinch_edges, _) = compute_curvature_and_pinch_skeleton(mesh, 22.0, 12.0, 0.22);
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

    // Generate 1–2 crisp cross-section rings per fitted macro-cylinder (following taper slope!)
    let mut ring_loops: Vec<Vec<Vec3>> = Vec::new();
    for prim in &primitives {
        if prim.kind != PrimitiveKind::Cylinder {
            continue;
        }
        let span = prim.axial_span.1 - prim.axial_span.0;
        if span > prim.radius * 0.4 {
            let n_rings = ((span / (prim.radius * 1.8)).floor() as usize).clamp(1, 2);
            let (bu, bv) = ortho_basis(prim.axis);
            for r_idx in 1..=n_rings {
                let frac = (r_idx as f32) / ((n_rings + 1) as f32);
                let ax_pos = prim.axial_span.0 + span * frac;
                let ring_c = prim.origin + prim.axis * ax_pos;
                let ring_r = (prim.radius + prim.taper_slope * ax_pos).max(diag * 0.005);
                let segs = 24usize;
                let mut ring = Vec::with_capacity(segs + 1);
                for s in 0..=segs {
                    let ang = (s as f32 / segs as f32) * std::f32::consts::TAU;
                    ring.push(ring_c + (bu * ang.cos() + bv * ang.sin()) * ring_r);
                }
                ring_loops.push(ring);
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

    // Rank & fuse guide chains from BOTH sharp corners/rims AND fitted shape seams/rings!
    let min_guide_len = diag * 0.06;
    let mut scored_guides: Vec<(f32, Vec<Vec3>)> = Vec::new();

    // Priority 1 (2.0x): Explicit sharp crease rims (boss collars, bowl rims, hard steps)
    for chain in extract_edge_chains(mesh, &sharp_rim_edges) {
        let len = polyline_length(&chain);
        if chain.len() >= 4 && len >= min_guide_len * 0.75 {
            scored_guides.push((len * 2.0, chain));
        }
    }
    // Priority 2 (1.6x): Fitted-shape intersection seams (plane-to-bevel, plane-to-cylinder)
    let pure_shape_seams: FxHashSet<(u32, u32)> = seam_edges
        .iter()
        .copied()
        .filter(|e| !sharp_rim_edges.contains(e))
        .collect();
    for chain in extract_edge_chains(mesh, &pure_shape_seams) {
        let len = polyline_length(&chain);
        if chain.len() >= 4 && len >= min_guide_len {
            scored_guides.push((len * 1.6, chain));
        }
    }
    // Priority 3 (1.4x): Macro cylinder/tube collar flow rings
    for ring in &ring_loops {
        let len = polyline_length(ring);
        if len >= min_guide_len * 0.7 {
            scored_guides.push((len * 1.4, ring.clone()));
        }
    }
    // Priority 4 (1.15x): Pinch-Skeleton corner/bevel ridges not already covered by sharp rims/seams
    let extra_pinch: FxHashSet<(u32, u32)> = pinch_edges
        .iter()
        .copied()
        .filter(|e| !seam_edges.contains(e) && !sharp_rim_edges.contains(e))
        .collect();
    for chain in extract_edge_chains(mesh, &extra_pinch) {
        let len = polyline_length(&chain);
        if chain.len() >= 5 && len >= diag * 0.085 {
            scored_guides.push((len * 1.15, chain));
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
        auto_guide_count: auto_guides.len(),
        primitive_coverage,
        aligned_frame: principal_frame.is_some(),
    };

    ShapeAnalysis {
        style,
        primitives,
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
                axes.push((p.axis.normalize_or_zero(), p.area * 1.8));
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
}
