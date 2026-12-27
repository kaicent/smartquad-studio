use crate::engine::adaptive::{
    adaptive_quad_3to1_refine, project_onto_bvh, relax_and_project_mesh,
};
use crate::engine::bvh::SurfaceBvh;
use crate::engine::direct_quad::{
    simplify_preserving_features, triangles_to_pure_quads_preserving_features,
};
use crate::engine::mesh::{edge_key, PolyMesh};
use crate::engine::remesh::{field_aligned_quad_remesh, snap_mesh_to_guides, solid_wrap_remesh};
use crate::engine::shapes::{FittedPrimitive, MeshStyle, PrimitiveKind, ShapeAnalysis};
use glam::Vec3;
use rustc_hash::{FxHashMap, FxHashSet};
use std::cmp::Ordering;
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};

/// Solves 3x3 linear system `M * x = rhs` for exact 3-plane corner intersection (QEF).
fn solve_3x3_f32(mut m: [[f64; 3]; 3], mut rhs: [f64; 3]) -> Option<Vec3> {
    for col in 0..3 {
        let mut piv = col;
        let mut best = m[col][col].abs();
        for r in (col + 1)..3 {
            if m[r][col].abs() > best {
                best = m[r][col].abs();
                piv = r;
            }
        }
        if best < 1e-8 {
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
    let v = Vec3::new(x[0] as f32, x[1] as f32, x[2] as f32);
    if v.is_finite() {
        Some(v)
    } else {
        None
    }
}

/// Snaps coarse quad cage vertices near fitted analytic Planes onto:
/// - **Exact 3-plane corners** (when 3 mutually non-parallel planes meet -> razor-sharp box corners!)
/// - **Exact 2-plane intersection crease lines** (when 2 non-parallel planes meet -> crisp edges!)
/// - **Exact planes** (when 1 plane dominates -> mathematically dead-flat walls!)
/// Only accepts snapped positions that stay close to `source_bvh` so concave/adjacent features never distort.
pub fn snap_cage_to_fitted_planes(
    mesh: &mut PolyMesh,
    source_bvh: &SurfaceBvh,
    shape_analysis: &ShapeAnalysis,
    diag: f32,
) {
    let planes: Vec<&FittedPrimitive> = shape_analysis
        .primitives
        .iter()
        .filter(|p| p.kind == PrimitiveKind::Plane)
        .collect();
    if planes.is_empty() || mesh.positions.is_empty() {
        return;
    }

    // Estimate average edge length of the coarse cage
    let mut edge_sum = 0.0f32;
    let mut edge_cnt = 0usize;
    for f in &mesh.faces {
        for i in 0..f.len() {
            edge_sum += mesh.positions[f[i] as usize]
                .distance(mesh.positions[f[(i + 1) % f.len()] as usize]);
            edge_cnt += 1;
        }
    }
    let avg_len = (edge_sum / (edge_cnt.max(1) as f32)).max(diag * 0.005);
    let plane_capture = (avg_len * 0.90).min(diag * 0.16);
    let max_move = (avg_len * 1.15).min(diag * 0.20);
    let bvh_tol_sq = (diag * 0.015).powi(2);

    // 2 passes: Pass 1 flattens wall vertices & creases; Pass 2 sees crisp face normals & snaps exact 3-plane corners!
    let cos_orient = 64.0f32.to_radians().cos();
    for _pass in 0..2 {
        let f_normals = mesh.compute_face_normals();
        let mut v_fnorms: Vec<Vec<Vec3>> = vec![Vec::new(); mesh.positions.len()];
        for (fi, f) in mesh.faces.iter().enumerate() {
            for &vi in f {
                v_fnorms[vi as usize].push(f_normals[fi]);
            }
        }

        for vi in 0..mesh.positions.len() {
            let p = mesh.positions[vi];
            let mut active: Vec<(Vec3, Vec3, f32)> = Vec::new();

            for pl in &planes {
                let dist = (p - pl.origin).dot(pl.axis).abs();
                if dist > plane_capture {
                    continue;
                }
                let orient_ok = v_fnorms[vi]
                    .iter()
                    .any(|&fn_| fn_.dot(pl.axis) >= cos_orient);
                if !orient_ok {
                    continue;
                }
                if active.iter().all(|(n, _, _)| n.dot(pl.axis).abs() < 0.82) {
                    active.push((pl.axis, pl.origin, dist));
                }
            }

            if active.is_empty() {
                continue;
            }
            active.sort_by(|a, b| a.2.partial_cmp(&b.2).unwrap_or(Ordering::Equal));

            let cand = if active.len() >= 3 {
                let (n0, o0, _) = active[0];
                let (n1, o1, _) = active[1];
                let (n2, o2, _) = active[2];
                let m = [
                    [n0.x as f64, n0.y as f64, n0.z as f64],
                    [n1.x as f64, n1.y as f64, n1.z as f64],
                    [n2.x as f64, n2.y as f64, n2.z as f64],
                ];
                let rhs = [n0.dot(o0) as f64, n1.dot(o1) as f64, n2.dot(o2) as f64];
                solve_3x3_f32(m, rhs)
            } else if active.len() == 2 {
                let (n0, o0, _) = active[0];
                let (n1, o1, _) = active[1];
                let line_dir = n0.cross(n1).normalize_or_zero();
                if line_dir.length_squared() > 0.5 {
                    let m = [
                        [n0.x as f64, n0.y as f64, n0.z as f64],
                        [n1.x as f64, n1.y as f64, n1.z as f64],
                        [line_dir.x as f64, line_dir.y as f64, line_dir.z as f64],
                    ];
                    let rhs = [
                        n0.dot(o0) as f64,
                        n1.dot(o1) as f64,
                        line_dir.dot(p) as f64,
                    ];
                    solve_3x3_f32(m, rhs)
                } else {
                    None
                }
            } else {
                let (n0, o0, _) = active[0];
                Some(p - n0 * (p - o0).dot(n0))
            };

            if let Some(snapped) = cand {
                if snapped.distance(p) <= max_move {
                    let on_surface = source_bvh
                        .nearest_point(snapped)
                        .map(|(_, _, dsq)| dsq <= bvh_tol_sq)
                        .unwrap_or(true);
                    if on_surface {
                        mesh.positions[vi] = snapped;
                    }
                }
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct MinimumAutoReport {
    pub mesh: PolyMesh,
    pub base_faces: usize,
    pub refined_quads: usize,
    pub collapsed_strips: usize,
    pub removed_faces: usize,
    pub max_error_pct: f32,
}

/// Visual-error tolerances derived from user's `detail_level` (0.0 = Ultra-Low, 0.5 = Balanced, 1.0 = High).
#[derive(Clone, Copy, Debug)]
struct VisualTolerance {
    /// Max allowed surface deviation as a fraction of bbox diagonal
    max_dist_frac: f32,
    /// Max allowed normal deviation (radians)
    max_norm_rad: f32,
    /// Steep angle threshold (degrees) for adaptive refinement
    steep_deg: f32,
    /// Hard safety ceiling on total faces so noisy multi-million scans never blow up
    max_faces_cap: usize,
}

fn tolerances_for_level(detail_level: f32, style: MeshStyle) -> VisualTolerance {
    let d = detail_level.clamp(0.0, 1.0);
    // Crisp visual error curve: Ultra-Low (0.45% / 20°) -> Balanced (0.14% / 12°) -> Crisp High (0.028% / 6.0°)
    let base_dist = 0.0045 * (1.0 - d).powi(2) + 0.0014 * 2.0 * d * (1.0 - d) + 0.00028 * d * d;
    let base_deg = 20.0 * (1.0 - d) + 6.0 * d;
    // Generous ceiling so 6M+ high-detail scans keep full shape & detail (40k -> 195k -> 350k default!)
    let cap = (40_000.0 + d * 310_000.0) as usize;

    match style {
        MeshStyle::HardSurface => VisualTolerance {
            max_dist_frac: base_dist * 0.90,
            max_norm_rad: (base_deg * 0.90).to_radians(),
            steep_deg: (base_deg * 0.95).clamp(6.0, 22.0),
            max_faces_cap: cap,
        },
        MeshStyle::Hybrid => VisualTolerance {
            max_dist_frac: base_dist,
            max_norm_rad: base_deg.to_radians(),
            steep_deg: base_deg.clamp(6.5, 22.0),
            max_faces_cap: cap,
        },
        MeshStyle::Organic | MeshStyle::OpenShell => VisualTolerance {
            max_dist_frac: base_dist * 1.05,
            max_norm_rad: (base_deg * 1.05).to_radians(),
            steep_deg: (base_deg * 1.05).clamp(7.0, 24.0),
            max_faces_cap: cap,
        },
    }
}

/// Evaluates how many quads currently exceed visual tolerance (using GPU-accelerated batch BVH!).
/// Returns `(exceeding_fraction, max_dist_err_frac)`.
fn measure_visual_error(
    mesh: &PolyMesh,
    source_bvh: &SurfaceBvh,
    diag: f32,
    tol: VisualTolerance,
) -> (f32, f32) {
    if mesh.faces.is_empty() || source_bvh.is_empty() {
        return (0.0, 0.0);
    }
    let f_normals = mesh.compute_face_normals();
    let sample_step = (mesh.faces.len() / 32).max(1);
    let mut dot_sum = 0.0f32;
    for fi in (0..mesh.faces.len()).step_by(sample_step) {
        if let Some((_, sn, _)) = source_bvh.nearest_point(mesh.face_center(fi)) {
            dot_sum += f_normals[fi].dot(sn);
        }
    }
    let norm_sign = if dot_sum < 0.0 { -1.0f32 } else { 1.0f32 };

    // 5 sample points per quad (center + 4 quarter-corners) in ONE single GPU batch!
    let mut samples = Vec::with_capacity(mesh.faces.len() * 5);
    for f in &mesh.faces {
        if f.len() < 3 {
            for _ in 0..5 {
                samples.push(Vec3::ZERO);
            }
            continue;
        }
        let v0 = mesh.positions[f[0] as usize];
        let v1 = mesh.positions[f[1] as usize];
        let v2 = mesh.positions[f[2] as usize];
        let v3 = mesh.positions[f[f.len() - 1] as usize];
        let c = (v0 + v1 + v2 + v3) * 0.25;
        samples.push(c);
        samples.push(c.lerp(v0, 0.55));
        samples.push(c.lerp(v1, 0.55));
        samples.push(c.lerp(v2, 0.55));
        samples.push(c.lerp(v3, 0.55));
    }

    let hits = source_bvh.nearest_point_batch(&samples);
    let dist_lim_sq = (tol.max_dist_frac * diag).powi(2);
    let cos_lim = tol.max_norm_rad.cos();

    let mut bad_count = 0usize;
    let mut max_dsq = 0.0f32;
    for (fi, f) in mesh.faces.iter().enumerate() {
        if f.len() < 3 {
            continue;
        }
        let fn_ = f_normals[fi];
        let base = fi * 5;
        let mut is_bad = false;
        for s in 0..5 {
            if let Some((_, sn, dsq)) = hits[base + s] {
                if dsq > max_dsq {
                    max_dsq = dsq;
                }
                let ndot = (fn_.dot(sn) * norm_sign).clamp(-1.0, 1.0);
                if dsq > dist_lim_sq || ndot < cos_lim {
                    is_bad = true;
                }
            }
        }
        if is_bad {
            bad_count += 1;
        }
    }

    (
        (bad_count as f32) / (mesh.faces.len().max(1) as f32),
        max_dsq.sqrt() / diag.max(1e-5),
    )
}

/// Checks if a vertex sits on a sharp geometric crease / corner ridge (angle >= `sharp_rad`).
pub fn detect_sharp_vertices(mesh: &PolyMesh, sharp_rad: f32) -> (Vec<bool>, Vec<bool>) {
    let n_verts = mesh.positions.len();
    let mut is_sharp_edge_v = vec![false; n_verts];
    let mut is_corner_v = vec![false; n_verts];
    let f_normals = mesh.compute_face_normals();
    let ef = mesh.build_edge_faces();
    let cos_sharp = sharp_rad.cos();

    let mut sharp_dirs: Vec<Vec<Vec3>> = vec![Vec::new(); n_verts];
    for (&(a, b), fs) in &ef {
        let sharp = if fs.len() == 1 {
            true // open boundary edge
        } else if fs.len() == 2 {
            f_normals[fs[0]].dot(f_normals[fs[1]]) < cos_sharp
        } else {
            true
        };
        if sharp {
            is_sharp_edge_v[a as usize] = true;
            is_sharp_edge_v[b as usize] = true;
            let dir = (mesh.positions[b as usize] - mesh.positions[a as usize]).normalize_or_zero();
            if dir.length_squared() > 0.5 {
                sharp_dirs[a as usize].push(dir);
                sharp_dirs[b as usize].push(-dir);
            }
        }
    }

    // A true corner has >= 2 non-collinear sharp edges meeting (e.g. the 8 corners of a cube!)
    let cos_collinear = 18.0f32.to_radians().cos();
    for vi in 0..n_verts {
        let dirs = &sharp_dirs[vi];
        if dirs.len() >= 3 {
            is_corner_v[vi] = true;
        } else if dirs.len() == 2 {
            // If two sharp edges meet at an angle (not a straight line), it's a corner!
            if dirs[0].dot(dirs[1]).abs() < cos_collinear {
                is_corner_v[vi] = true;
            }
        }
    }

    (is_sharp_edge_v, is_corner_v)
}

/// Pure-Quad Dual-Chord (Edge-Ring Strip) Lossless Coarsener:
/// Walks continuous quad strips across flat/coplanar regions and surgically deletes every
/// redundant strip whose collapse preserves 100% of sharp corners, stays within visual
/// surface & normal tolerance against `source_bvh`, and maintains 100% manifold pure-quad topology!
///
/// On a flat subdivided box, this collapses every flat face all the way down to **4 vertices (1 quad)**!
pub fn coarsen_flat_quad_strips(
    mesh: &mut PolyMesh,
    source_bvh: &SurfaceBvh,
    diag: f32,
    max_dist_frac: f32,
    max_norm_rad: f32,
    protected_verts: Option<&[bool]>,
    cancel: &AtomicBool,
) -> (usize, usize) {
    let mut total_strips = 0usize;
    let mut total_removed = 0usize;
    let max_dist_sq = (max_dist_frac * diag).powi(2);
    let cos_norm_ok = max_norm_rad.cos();
    let sharp_rad = 26.0f32.to_radians();

    for _pass in 0..36 {
        if cancel.load(AtomicOrdering::Relaxed) || mesh.faces.len() <= 6 {
            break;
        }

        // Only operate on pure-quad regions
        let n_faces = mesh.faces.len();
        let n_verts = mesh.positions.len();
        let ef = mesh.build_edge_faces();
        let f_normals = mesh.compute_face_normals();
        let (is_sharp_v, is_corner_v) = detect_sharp_vertices(mesh, sharp_rad);

        // Build vertex-to-faces adjacency for fast local validation
        let mut v_faces: Vec<Vec<usize>> = vec![Vec::new(); n_verts];
        for (fi, f) in mesh.faces.iter().enumerate() {
            for &vi in f {
                v_faces[vi as usize].push(fi);
            }
        }

        // Discover all distinct non-self-crossing quad strips (dual chords)
        let mut visited_edge: FxHashSet<(u32, u32)> = FxHashSet::default();
        struct StripCandidate {
            quads: Vec<usize>,
            cross_edges: Vec<(u32, u32)>, // oriented (left_v, right_v)
            flatness_score: f32,          // lower = flatter = collapse first!
        }
        let mut candidates: Vec<StripCandidate> = Vec::new();

        for (&start_ek, start_fs) in &ef {
            if visited_edge.contains(&start_ek) || start_fs.len() != 2 {
                continue;
            }
            if mesh.faces[start_fs[0]].len() != 4 || mesh.faces[start_fs[1]].len() != 4 {
                continue;
            }

            // Trace the dual chord starting from `start_ek` across `start_fs[0]`
            if let Some((quads, cross_edges)) = trace_quad_strip(mesh, &ef, start_ek) {
                for &(u, v) in &cross_edges {
                    visited_edge.insert(edge_key(u, v));
                }
                if quads.is_empty() || quads.len() >= n_faces.saturating_sub(4) {
                    continue;
                }

                // Quick flatness pre-score: check corners AND measure bend across RAIL edges
                // (i.e. normal change ALONG the collapse direction, NOT across sharp corners
                //  parallel to the strip!).
                let mut max_rail_bend = 0.0f32;
                let mut blocked = false;
                let cross_set: FxHashSet<(u32, u32)> =
                    cross_edges.iter().map(|&(a, b)| edge_key(a, b)).collect();
                for &(u, v) in &cross_edges {
                    let ui = u as usize;
                    let vi = v as usize;
                    if let Some(prot) = protected_verts {
                        if ui < prot.len() && vi < prot.len() && (prot[ui] || prot[vi]) {
                            blocked = true;
                            break;
                        }
                    }
                    // Never collapse an edge connecting TWO 3-way sharp corners (e.g. last quad on a box face!)
                    if is_corner_v[ui] && is_corner_v[vi] {
                        blocked = true;
                        break;
                    }
                    // If BOTH endpoints lie on sharp creases, only allow collapsing if the cross-edge
                    // ITSELF is that shared sharp crease (sliding along a straight box ridge!).
                    // Never merge two separate parallel crease lines into one!
                    if is_sharp_v[ui] && is_sharp_v[vi] {
                        let ek = edge_key(u, v);
                        let is_sharp_itself = ef
                            .get(&ek)
                            .map(|fs| {
                                fs.len() != 2
                                    || f_normals[fs[0]].dot(f_normals[fs[1]]) < sharp_rad.cos()
                            })
                            .unwrap_or(true);
                        if !is_sharp_itself {
                            blocked = true;
                            break;
                        }
                    }
                }
                if blocked {
                    continue;
                }

                // Measure normal bend across RAIL edges (the edges perpendicular to the collapse direction):
                // - If a rail edge is sharp (e.g. the top edge of a cube), one side is pinned at the sharp crease
                //   while the flat interior quad collapses into it -> allowed if the strip quad is flat on its side!
                // - If a strip quad bends sharply across BOTH rails, it's a curved cylinder/bevel -> reject!
                for &qi in &quads {
                    let fn_q = f_normals[qi];
                    let f = &mesh.faces[qi];
                    let mut rail_bends = [0.0f32; 2];
                    let mut r_idx = 0usize;
                    for i in 0..4 {
                        let k = edge_key(f[i], f[(i + 1) % 4]);
                        if cross_set.contains(&k) {
                            continue;
                        }
                        if let Some(adj) = ef.get(&k) {
                            for &nf in adj {
                                if nf != qi {
                                    let dot = fn_q.dot(f_normals[nf]).clamp(-1.0, 1.0);
                                    if r_idx < 2 {
                                        rail_bends[r_idx] = dot.acos();
                                        r_idx += 1;
                                    }
                                }
                            }
                        }
                    }
                    // A flat strip adjacent to a sharp crease has 0° bend on the interior rail and 90° on the crease rail
                    // (which stays pinned!). Only reject if BOTH rails bend sharply (meaning this is a curved ridge!).
                    let eff_bend = if r_idx == 2 {
                        rail_bends[0].min(rail_bends[1])
                    } else if r_idx == 1 {
                        rail_bends[0]
                    } else {
                        0.0
                    };
                    if eff_bend > max_rail_bend {
                        max_rail_bend = eff_bend;
                    }
                }

                if max_rail_bend <= max_norm_rad * 1.15 {
                    candidates.push(StripCandidate {
                        quads,
                        cross_edges,
                        flatness_score: max_rail_bend,
                    });
                }
            }
        }

        if candidates.is_empty() {
            break;
        }

        // Collapse flattest strips first!
        candidates.sort_by(|a, b| {
            a.flatness_score
                .partial_cmp(&b.flatness_score)
                .unwrap_or(Ordering::Equal)
        });

        // Collapse multiple vertex-disjoint strips per pass (10x-50x faster on large meshes!)
        let mut removed_this_pass = 0usize;
        let mut strip_del_mask = vec![false; n_faces];
        let mut locked_verts: FxHashSet<u32> = FxHashSet::default();
        let mut final_remap: FxHashMap<u32, u32> = FxHashMap::default();
        let mut final_pos_override: FxHashMap<u32, Vec3> = FxHashMap::default();

        for cand in candidates {
            // Skip if this strip touches any vertex already modified in this pass
            let conflicts = cand
                .cross_edges
                .iter()
                .any(|&(u, v)| locked_verts.contains(&u) || locked_verts.contains(&v));
            if conflicts {
                continue;
            }
            if let Some((local_remap, local_pos, touched_verts)) = validate_strip_collapse_local(
                mesh,
                &ef,
                &cand.quads,
                &cand.cross_edges,
                &is_sharp_v,
                &is_corner_v,
                &v_faces,
                &f_normals,
                source_bvh,
                max_dist_sq,
                cos_norm_ok,
                n_faces - removed_this_pass,
            ) {
                for &qi in &cand.quads {
                    strip_del_mask[qi] = true;
                }
                for tv in touched_verts {
                    locked_verts.insert(tv);
                }
                for (k, v) in local_remap {
                    final_remap.insert(k, v);
                }
                for (k, p) in local_pos {
                    final_pos_override.insert(k, p);
                }
                total_strips += 1;
                removed_this_pass += cand.quads.len();
                total_removed += cand.quads.len();
            }
        }

        if removed_this_pass == 0 {
            break;
        }

        // Apply all disjoint collapses from this pass in one single O(N) rebuild!
        for (&u, &p) in &final_pos_override {
            mesh.positions[u as usize] = p;
        }
        let mut new_faces = Vec::with_capacity(n_faces - removed_this_pass);
        for (fi, f) in mesh.faces.iter().enumerate() {
            if strip_del_mask[fi] {
                continue;
            }
            new_faces.push(
                f.iter()
                    .map(|&vi| final_remap.get(&vi).copied().unwrap_or(vi))
                    .collect(),
            );
        }
        mesh.faces = new_faces;

        // Stop early on huge meshes once a full pass removes < 0.4% of faces
        if n_faces > 4000 && (removed_this_pass as f32) < (n_faces as f32) * 0.004 {
            break;
        }
    }

    if total_removed > 0 {
        mesh.compact_unused_vertices();
    }
    (total_strips, total_removed)
}

/// Traces a single non-self-crossing quad strip (dual chord) starting at edge `start_ek`.
/// Returns `Some((strip_quads, oriented_cross_edges))` if the strip is clean and non-self-intersecting.
fn trace_quad_strip(
    mesh: &PolyMesh,
    ef: &FxHashMap<(u32, u32), Vec<usize>>,
    start_ek: (u32, u32),
) -> Option<(Vec<usize>, Vec<(u32, u32)>)> {
    let start_fs = ef.get(&start_ek)?;
    if start_fs.len() != 2 {
        return None;
    }

    // Walk forward from start_ek into start_fs[0]
    let mut quads: Vec<usize> = Vec::new();
    let mut cross_edges: Vec<(u32, u32)> = Vec::new();
    let mut seen_quads: FxHashSet<usize> = FxHashSet::default();
    let mut left_verts: FxHashSet<u32> = FxHashSet::default();
    let mut right_verts: FxHashSet<u32> = FxHashSet::default();

    let mut cur_u = start_ek.0;
    let mut cur_v = start_ek.1;
    let mut cur_q = start_fs[0];
    let mut closed = false;

    loop {
        if !seen_quads.insert(cur_q) {
            return None; // self-crossing strip!
        }
        let f = &mesh.faces[cur_q];
        if f.len() != 4 {
            return None;
        }
        // Locate directed edge (cur_u, cur_v) or (cur_v, cur_u) in quad f
        let (opp_u, opp_v) = opposite_edge_aligned(f, cur_u, cur_v)?;

        quads.push(cur_q);
        cross_edges.push((cur_u, cur_v));
        if !left_verts.insert(cur_u) || !right_verts.insert(cur_v) {
            return None; // pinched / self-touching rail
        }

        let opp_k = edge_key(opp_u, opp_v);
        if opp_k == start_ek {
            // Check orientation consistency (not a Möbius twist!)
            if opp_u != start_ek.0 || opp_v != start_ek.1 {
                return None;
            }
            closed = true;
            break;
        }

        let adj = ef.get(&opp_k)?;
        if adj.len() == 1 {
            // Hit open boundary — add final boundary cross-edge and break to walk backward
            cross_edges.push((opp_u, opp_v));
            if !left_verts.insert(opp_u) || !right_verts.insert(opp_v) {
                return None;
            }
            break;
        } else if adj.len() == 2 {
            let next_q = if adj[0] == cur_q { adj[1] } else { adj[0] };
            cur_u = opp_u;
            cur_v = opp_v;
            cur_q = next_q;
        } else {
            return None; // non-manifold edge
        }

        if quads.len() > mesh.faces.len() {
            return None;
        }
    }

    if !closed {
        // Walk backward from start_ek into start_fs[1] until hitting opposite open boundary
        let mut cur_u = start_ek.0;
        let mut cur_v = start_ek.1;
        let mut cur_q = start_fs[1];
        loop {
            if !seen_quads.insert(cur_q) {
                return None;
            }
            let f = &mesh.faces[cur_q];
            if f.len() != 4 {
                return None;
            }
            let (opp_u, opp_v) = opposite_edge_aligned(f, cur_u, cur_v)?;
            quads.push(cur_q);
            cross_edges.push((opp_u, opp_v));
            if !left_verts.insert(opp_u) || !right_verts.insert(opp_v) {
                return None;
            }
            let opp_k = edge_key(opp_u, opp_v);
            let adj = ef.get(&opp_k)?;
            if adj.len() == 1 {
                break;
            } else if adj.len() == 2 {
                let next_q = if adj[0] == cur_q { adj[1] } else { adj[0] };
                cur_u = opp_u;
                cur_v = opp_v;
                cur_q = next_q;
            } else {
                return None;
            }
            if quads.len() > mesh.faces.len() {
                return None;
            }
        }
    }

    // Ensure left rail and right rail are completely disjoint!
    if left_verts.iter().any(|v| right_verts.contains(v)) {
        return None;
    }

    Some((quads, cross_edges))
}

/// Given quad `f` containing edge `(u, v)`, returns the opposite edge `(opp_u, opp_v)`
/// such that `u` shares an edge with `opp_u` (left rail) and `v` shares an edge with `opp_v` (right rail).
#[inline]
fn opposite_edge_aligned(f: &[u32], u: u32, v: u32) -> Option<(u32, u32)> {
    for i in 0..4 {
        let a = f[i];
        let b = f[(i + 1) % 4];
        if a == u && b == v {
            // Winding: u -> v -> opp_v -> opp_u -> u
            return Some((f[(i + 3) % 4], f[(i + 2) % 4]));
        }
        if a == v && b == u {
            // Winding: v -> u -> opp_u -> opp_v -> v
            return Some((f[(i + 2) % 4], f[(i + 3) % 4]));
        }
    }
    None
}

/// O(|local|) validation of one quad-strip collapse: checks geometry, BVH error, and exact
/// manifoldness using ONLY the local 1-ring around the strip (zero O(N) full-mesh scans!).
#[allow(clippy::too_many_arguments)]
fn validate_strip_collapse_local(
    mesh: &PolyMesh,
    ef: &FxHashMap<(u32, u32), Vec<usize>>,
    strip_quads: &[usize],
    cross_edges: &[(u32, u32)],
    is_sharp_v: &[bool],
    is_corner_v: &[bool],
    v_faces: &[Vec<usize>],
    f_normals: &[Vec3],
    source_bvh: &SurfaceBvh,
    max_dist_sq: f32,
    cos_norm_ok: f32,
    current_face_count: usize,
) -> Option<(FxHashMap<u32, u32>, FxHashMap<u32, Vec3>, FxHashSet<u32>)> {
    if current_face_count.saturating_sub(strip_quads.len()) < 6 {
        return None;
    }

    let strip_set: FxHashSet<usize> = strip_quads.iter().copied().collect();
    let mut remap: FxHashMap<u32, u32> = FxHashMap::default();
    let mut new_pos_override: FxHashMap<u32, Vec3> = FxHashMap::default();
    let mut check_pts: Vec<Vec3> = Vec::with_capacity(cross_edges.len());

    // 1. Compute optimal merged positions (pinning sharp corners/creases in place!)
    for &(u, v) in cross_edges {
        let ui = u as usize;
        let vi = v as usize;
        let pu = mesh.positions[ui];
        let pv = mesh.positions[vi];

        let target_p = if is_corner_v[ui] || (is_sharp_v[ui] && !is_sharp_v[vi]) {
            pu
        } else if is_corner_v[vi] || (is_sharp_v[vi] && !is_sharp_v[ui]) {
            pv
        } else {
            (pu + pv) * 0.5
        };

        remap.insert(v, u);
        new_pos_override.insert(u, target_p);
        check_pts.push(target_p);
    }

    // Collect 1-ring surviving faces touching any merged vertex
    let mut affected_faces: FxHashSet<usize> = FxHashSet::default();
    for &(u, v) in cross_edges {
        for &fi in &v_faces[u as usize] {
            if !strip_set.contains(&fi) {
                affected_faces.insert(fi);
            }
        }
        for &fi in &v_faces[v as usize] {
            if !strip_set.contains(&fi) {
                affected_faces.insert(fi);
            }
        }
    }

    let get_v = |vi: u32| -> u32 { remap.get(&vi).copied().unwrap_or(vi) };
    let get_p = |vi: u32| -> Vec3 {
        let m = get_v(vi);
        new_pos_override
            .get(&m)
            .copied()
            .unwrap_or(mesh.positions[m as usize])
    };

    // 2. Verify every surviving affected quad stays valid, non-degenerate, non-flipped & manifold!
    let mut face_check_pts: Vec<Vec3> = Vec::with_capacity(affected_faces.len());
    let mut local_edge_counts: FxHashMap<(u32, u32), u32> = FxHashMap::default();
    let mut local_face_sigs: FxHashSet<[u32; 4]> = FxHashSet::default();
    let mut touched_verts: FxHashSet<u32> = FxHashSet::default();

    for &(u, v) in cross_edges {
        touched_verts.insert(u);
        touched_verts.insert(v);
    }

    for &fi in &affected_faces {
        let f = &mesh.faces[fi];
        if f.len() != 4 {
            return None;
        }
        for &vi in f {
            touched_verts.insert(vi);
        }
        let nv = [get_v(f[0]), get_v(f[1]), get_v(f[2]), get_v(f[3])];
        if nv[0] == nv[1]
            || nv[0] == nv[2]
            || nv[0] == nv[3]
            || nv[1] == nv[2]
            || nv[1] == nv[3]
            || nv[2] == nv[3]
        {
            return None;
        }
        let mut sig = nv;
        sig.sort_unstable();
        if !local_face_sigs.insert(sig) {
            return None;
        }

        let p0 = get_p(f[0]);
        let p1 = get_p(f[1]);
        let p2 = get_p(f[2]);
        let p3 = get_p(f[3]);

        let n_a = (p1 - p0).cross(p2 - p0);
        let n_b = (p2 - p0).cross(p3 - p0);
        let area_a = n_a.length();
        let area_b = n_b.length();
        if area_a < 1e-9 || area_b < 1e-9 {
            return None;
        }
        let new_n = (n_a + n_b).normalize_or_zero();
        let old_n = f_normals[fi];
        if new_n.dot(old_n) < cos_norm_ok {
            return None;
        }
        if (n_a / area_a).dot(old_n) < 0.25 || (n_b / area_b).dot(old_n) < 0.25 {
            return None;
        }
        face_check_pts.push((p0 + p1 + p2 + p3) * 0.25);

        for i in 0..4 {
            let ek = edge_key(nv[i], nv[(i + 1) % 4]);
            *local_edge_counts.entry(ek).or_insert(0) += 1;
        }
    }

    // Exact local-to-global manifoldness check: add any untouched outside faces sharing `ek`!
    for (&ek, &local_cnt) in &local_edge_counts {
        let mut total_cnt = local_cnt;
        if let Some(orig_fs) = ef.get(&ek) {
            for &ofi in orig_fs {
                if !strip_set.contains(&ofi) && !affected_faces.contains(&ofi) {
                    total_cnt += 1;
                }
            }
        }
        if total_cnt > 2 {
            return None;
        }
    }

    // 3. Verify surface error against full-res BVH (for both merged vertices and affected quad centers)
    if !source_bvh.is_empty() {
        for &p in check_pts.iter().chain(face_check_pts.iter()) {
            if let Some((_, _, dsq)) = source_bvh.nearest_point(p) {
                if dsq > max_dist_sq {
                    return None;
                }
            }
        }
    }

    // Also lock 2-ring vertices adjacent to affected faces so two disjoint strips never collide on an edge!
    let extra_ring: Vec<u32> = touched_verts.iter().copied().collect();
    for vi in extra_ring {
        for &fi in &v_faces[vi as usize] {
            for &nv in &mesh.faces[fi] {
                touched_verts.insert(nv);
            }
        }
    }

    Some((remap, new_pos_override, touched_verts))
}

/// **Minimum Auto (Zero-Waste Quads) Universal Solver:**
/// Automatically determines the **lowest possible vertex & quad count** without losing visual detail:
/// 1. Starts from an ultra-coarse, principal-frame-aligned base cage (no manual face count needed!).
/// 2. Iteratively grows pure quads via GPU-accelerated error-driven Schneiders 3-to-1 ONLY on
///    quads that actually exceed visual surface/normal error tolerance.
/// 3. Runs **Flat Quad-Strip Loop Collapse** to shrink flat walls & redundant flat bands down
///    to the absolute minimum vertices (e.g. **4 vertices per flat box face**!) while pinning
///    sharp corners and preserving 100.0% watertight pure-quad topology!
#[allow(clippy::too_many_arguments)]
pub fn minimum_auto_remesh(
    work_mesh: &PolyMesh,
    source_bvh: &SurfaceBvh,
    shape_analysis: &ShapeAnalysis,
    user_guides: &[Vec<Vec3>],
    detail_level: f32,
    target_faces_override: Option<usize>,
    max_faces_cap_override: Option<usize>,
    use_symmetry_x: bool,
    keep_borders: bool,
    solver: &str,
    known_edges: Option<(usize, usize)>,
    cancel: &AtomicBool,
) -> Result<MinimumAutoReport, String> {
    let diag = work_mesh.bbox_diag().max(1e-4);
    let mut tol = tolerances_for_level(detail_level, shape_analysis.style);
    if let Some(cap) = max_faces_cap_override.filter(|&v| v >= 150) {
        tol.max_faces_cap = cap.clamp(150, 1_500_000);
    }
    let effective_cap = tol.max_faces_cap;
    let effective_target = target_faces_override
        .filter(|&tf| tf >= 150)
        .map(|tf| tf.min(effective_cap));

    // =========================================================================
    // PATH A: DIRECT TOPOLOGY-EXACT TRAJECTORY SOLVER (ZERO VOXEL ROUNDING & ZERO MOUTH BRIDGING!)
    // Works on ANY clean manifold mesh of ANY size (500-face CAD models up to 10M+ organic statues!):
    // - Runs parallel independent-set QEM directly on true surface connectivity (open mouths,
    //   horns, ears, fingers, and close limbs can NEVER weld or bridge!)
    // - Locks ALL sharp corners & straight crease trajectories (0% corner rounding!)
    // - Collapses dead-flat walls down to 4 vertices while curved organic surfaces respect Target Faces
    //   and NEVER exceed Max Face Cap!
    // =========================================================================
    let (open_edges, non_manifold_edges) = if let Some(pair) = known_edges {
        pair
    } else {
        let (h_in, _) = work_mesh.analyze_health_and_poles_opts(false);
        (h_in.open_edges, h_in.non_manifold_edges)
    };
    let use_direct_exact = solver != "solid_wrap"
        && solver != "field_aligned"
        && non_manifold_edges == 0
        && (open_edges == 0 || keep_borders);

    if use_direct_exact {
        let sharp_deg = match shape_analysis.style {
            MeshStyle::HardSurface => 20.0,
            MeshStyle::Hybrid => 22.0,
            MeshStyle::Organic | MeshStyle::OpenShell => 26.0,
        };
        // Target curved-region triangle budget (bounded strictly by Max Face Cap!)
        let cap_tris = ((effective_cap as f32) / 2.85).max(32.0) as usize;
        let target_tris_opt = effective_target
            .map(|tf| (((tf as f32) / 2.65).max(32.0) as usize).min(cap_tris));

        let mut simplified = simplify_preserving_features(
            work_mesh,
            source_bvh,
            tol.max_dist_frac,
            tol.max_norm_rad,
            sharp_deg,
            target_tris_opt,
            cancel,
        );
        if cancel.load(AtomicOrdering::Relaxed) {
            return Err("Cancelled by user.".into());
        }
        // Strictly enforce Max Face Cap (and curved target ceiling) so quad conversion stays <= Max Face Cap!
        let strict_tris_limit = target_tris_opt.map(|t| t.min(cap_tris)).unwrap_or(cap_tris);
        if simplified.faces.len() > strict_tris_limit {
            simplified = simplify_preserving_features(
                &simplified,
                source_bvh,
                tol.max_dist_frac * 3.5,
                tol.max_norm_rad * 1.8,
                sharp_deg,
                Some(strict_tris_limit),
                cancel,
            );
        }

        let base_faces = simplified.faces.len();
        let mut quad_mesh =
            triangles_to_pure_quads_preserving_features(&simplified, source_bvh, sharp_deg);

        // Coarsen redundant flat quad strips on CAD/medium meshes (skip on massive >120k organic/cast scans to stay fast!)
        let (collapsed_strips, removed_faces) = if quad_mesh.faces.len() <= 120_000 {
            coarsen_flat_quad_strips(
                &mut quad_mesh,
                source_bvh,
                diag,
                tol.max_dist_frac * 0.95,
                tol.max_norm_rad * 0.95,
                None,
                cancel,
            )
        } else {
            (0, 0)
        };

        // Gently smooth ONLY non-sharp curved interior vertices so smooth domes/spheres look silky,
        // while keeping EVERY flat wall, sharp crease, and corner 100.0% pinned & exact!
        let (sharp_v, corner_v) = detect_sharp_vertices(&quad_mesh, sharp_deg.to_radians());
        let f_normals = quad_mesh.compute_face_normals();
        let mut v_on_flat = vec![false; quad_mesh.positions.len()];
        let mut v_f_norms: Vec<Vec<Vec3>> = vec![Vec::new(); quad_mesh.positions.len()];
        for (fi, f) in quad_mesh.faces.iter().enumerate() {
            for &vi in f {
                v_f_norms[vi as usize].push(f_normals[fi]);
            }
        }
        let cos_flat_v = 3.0f32.to_radians().cos();
        for vi in 0..quad_mesh.positions.len() {
            let ns = &v_f_norms[vi];
            if ns.len() >= 2 && ns.iter().all(|n| n.dot(ns[0]) >= cos_flat_v) {
                v_on_flat[vi] = true;
            }
        }
        let mut pinned = vec![false; quad_mesh.positions.len()];
        for i in 0..pinned.len() {
            pinned[i] = sharp_v[i] || corner_v[i] || v_on_flat[i];
        }
        if !user_guides.is_empty() {
            snap_mesh_to_guides(&mut quad_mesh, source_bvh, user_guides, 0.55);
        }
        relax_and_project_mesh(&mut quad_mesh, source_bvh, 2, 0.25, true, Some(&pinned));

        let (_, final_max_err) = measure_visual_error(&quad_mesh, source_bvh, diag, tol);
        return Ok(MinimumAutoReport {
            mesh: quad_mesh,
            base_faces,
            refined_quads: 0,
            collapsed_strips,
            removed_faces,
            max_error_pct: final_max_err * 100.0,
        });
    }

    // =========================================================================
    // PATH B: PARALLEL SURFACE NETS / SOLID-WRAP / NON-MANIFOLD SCANS
    // Uses Principal-Frame Surface Nets scaled from Target Faces (so organic models keep crisp
    // silhouettes!) + QEF Plane-Corner Snapping + Error-Driven Adaptive + Flat-Strip Coarsening!
    // =========================================================================
    let d = detail_level.clamp(0.0, 1.0);
    let max_base_by_cap = ((effective_cap as f32) * 0.65).max(180.0);
    let initial_base = if let Some(tf) = effective_target {
        let raw = match shape_analysis.style {
            MeshStyle::HardSurface => (tf as f32) / 3.5,
            MeshStyle::Hybrid => (tf as f32) / 2.2,
            MeshStyle::Organic => (tf as f32) / 2.0,
            MeshStyle::OpenShell => (tf as f32) / 2.2,
        };
        raw.clamp(180.0, max_base_by_cap.min(200_000.0)) as usize
    } else {
        let raw = match shape_analysis.style {
            MeshStyle::HardSurface => 180.0 + d * 420.0,
            MeshStyle::Hybrid => 380.0 + d * 820.0,
            MeshStyle::Organic => 420.0 + d * 980.0,
            MeshStyle::OpenShell => 320.0 + d * 780.0,
        };
        raw.min(max_base_by_cap) as usize
    };

    let mut feature_polylines: Vec<Vec<Vec3>> = user_guides.to_vec();
    feature_polylines.extend(shape_analysis.auto_guides.iter().cloned());
    let empty_edges: FxHashSet<(u32, u32)> = FxHashSet::default();
    let hard_surface = shape_analysis.style == MeshStyle::HardSurface;

    let mut quad_mesh = if solver == "solid_wrap" {
        solid_wrap_remesh(work_mesh, source_bvh, initial_base, use_symmetry_x, cancel)?
    } else {
        match field_aligned_quad_remesh(
            work_mesh,
            source_bvh,
            initial_base,
            &empty_edges,
            &feature_polylines,
            if hard_surface { 0.90 } else { 0.78 },
            use_symmetry_x,
            keep_borders,
            shape_analysis.principal_frame,
            hard_surface,
            "field_aligned",
            Some(open_edges == 0),
            cancel,
        ) {
            Ok(m) if m.faces.len() >= 6 => m,
            _ if solver == "auto" && !cancel.load(AtomicOrdering::Relaxed) => {
                solid_wrap_remesh(work_mesh, source_bvh, initial_base, use_symmetry_x, cancel)?
            }
            Err(e) => return Err(e),
            Ok(m) => m,
        }
    };

    let base_faces = quad_mesh.faces.len();

    // 1b. QEF Sharp Plane/Crease/Corner Snapping: restores razor-sharp 90° edges & corners
    //     on flat surfaces BEFORE error evaluation so flat walls have ~0% error and NEVER waste quads!
    snap_cage_to_fitted_planes(&mut quad_mesh, source_bvh, shape_analysis, diag);

    // 1c. Pre-Coarsening on clean orthogonal base cage: immediately collapses redundant flat strips
    //     (e.g., turns a 384-quad flat box into 6 quads / 8 verts BEFORE adaptive refinement!)
    let (pre_strips, pre_removed) = coarsen_flat_quad_strips(
        &mut quad_mesh,
        source_bvh,
        diag,
        tol.max_dist_frac,
        tol.max_norm_rad,
        None,
        cancel,
    );

    // 2. Error-driven Adaptive 3-to-1 Refinement: ONLY subdivide quads that exceed visual tolerance!
    //    Flat faces already have ~0 error -> NEVER subdivided!
    let mut refined_quads = 0usize;
    let max_passes = if detail_level >= 0.75 { 3 } else { 2 };
    for pass in 0..max_passes {
        if cancel.load(AtomicOrdering::Relaxed) || quad_mesh.faces.len() >= tol.max_faces_cap {
            break;
        }
        let (bad_frac, max_err) = measure_visual_error(&quad_mesh, source_bvh, diag, tol);
        // If virtually the whole mesh is already within visual tolerance, STOP growing immediately!
        if bad_frac < 0.015 || max_err <= tol.max_dist_frac * 0.95 {
            break;
        }
        let pass_steep = tol.steep_deg * (1.0 + 0.25 * (pass as f32));
        let pass_cap = if pass == 0 { 0.42 } else { 0.28 };
        let (next_m, r_cnt) = adaptive_quad_3to1_refine(
            &quad_mesh,
            source_bvh,
            pass_steep,
            pass_cap,
            Some(tol.max_faces_cap),
            cancel,
        )?;
        if r_cnt == 0 {
            break;
        }
        quad_mesh = next_m;
        refined_quads += r_cnt;
    }

    // Lock auto-guides gently before coarsening
    if !shape_analysis.auto_guides.is_empty() {
        snap_mesh_to_guides(
            &mut quad_mesh,
            source_bvh,
            &shape_analysis.auto_guides,
            if hard_surface { 0.58 } else { 0.42 },
        );
    }

    // 3. Post-refinement Flat-Surface Quad-Strip Coarsening: collapse any remaining redundant flat loops!
    let (post_strips, post_removed) = coarsen_flat_quad_strips(
        &mut quad_mesh,
        source_bvh,
        diag,
        tol.max_dist_frac * 1.10,
        tol.max_norm_rad * 1.15,
        None,
        cancel,
    );
    let collapsed_strips = pre_strips + post_strips;
    let removed_faces = pre_removed + post_removed;

    // Gentle final surface lock without rounding off sharp box corners!
    let (sharp_v, corner_v) = detect_sharp_vertices(&quad_mesh, 26.0f32.to_radians());
    let mut pinned = vec![false; quad_mesh.positions.len()];
    for i in 0..pinned.len() {
        pinned[i] = sharp_v[i] || corner_v[i];
    }
    relax_and_project_mesh(&mut quad_mesh, source_bvh, 2, 0.28, true, Some(&pinned));
    project_onto_bvh(&mut quad_mesh, source_bvh);

    let (_, final_max_err) = measure_visual_error(&quad_mesh, source_bvh, diag, tol);

    Ok(MinimumAutoReport {
        mesh: quad_mesh,
        base_faces,
        refined_quads,
        collapsed_strips,
        removed_faces,
        max_error_pct: final_max_err * 100.0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::io::generate_demo_mesh;
    use crate::engine::shapes::analyze_mesh_shapes;

    /// Builds a dense subdivided cube (24x24 grid per face -> 6,912 triangles!) to prove
    /// Minimum Auto collapses flat surfaces all the way down to the minimum 6 quads / 8 verts!
    fn make_dense_cube(subdiv: usize) -> PolyMesh {
        let mut positions = Vec::new();
        let mut faces = Vec::new();
        let mut map: FxHashMap<(i32, i32, i32), u32> = FxHashMap::default();
        let n = subdiv as i32;

        let mut get_v = |ix: i32, iy: i32, iz: i32| -> u32 {
            if let Some(&id) = map.get(&(ix, iy, iz)) {
                id
            } else {
                let id = positions.len() as u32;
                let p = Vec3::new(
                    (ix as f32 / n as f32) * 2.0 - 1.0,
                    (iy as f32 / n as f32) * 2.0 - 1.0,
                    (iz as f32 / n as f32) * 2.0 - 1.0,
                );
                positions.push(p);
                map.insert((ix, iy, iz), id);
                id
            }
        };

        // 6 faces with outward CCW winding
        for i in 0..n {
            for j in 0..n {
                // +Z
                let a = get_v(i, j, n);
                let b = get_v(i + 1, j, n);
                let c = get_v(i + 1, j + 1, n);
                let d = get_v(i, j + 1, n);
                faces.push(vec![a, b, c]);
                faces.push(vec![a, c, d]);
                // -Z
                let a = get_v(i, j, 0);
                let b = get_v(i, j + 1, 0);
                let c = get_v(i + 1, j + 1, 0);
                let d = get_v(i + 1, j, 0);
                faces.push(vec![a, b, c]);
                faces.push(vec![a, c, d]);
                // +X
                let a = get_v(n, i, j);
                let b = get_v(n, i + 1, j);
                let c = get_v(n, i + 1, j + 1);
                let d = get_v(n, i, j + 1);
                faces.push(vec![a, b, c]);
                faces.push(vec![a, c, d]);
                // -X
                let a = get_v(0, i, j);
                let b = get_v(0, i, j + 1);
                let c = get_v(0, i + 1, j + 1);
                let d = get_v(0, i + 1, j);
                faces.push(vec![a, b, c]);
                faces.push(vec![a, c, d]);
                // +Y
                let a = get_v(i, n, j);
                let b = get_v(i, n, j + 1);
                let c = get_v(i + 1, n, j + 1);
                let d = get_v(i + 1, n, j);
                faces.push(vec![a, b, c]);
                faces.push(vec![a, c, d]);
                // -Y
                let a = get_v(i, 0, j);
                let b = get_v(i + 1, 0, j);
                let c = get_v(i + 1, 0, j + 1);
                let d = get_v(i, 0, j + 1);
                faces.push(vec![a, b, c]);
                faces.push(vec![a, c, d]);
            }
        }
        PolyMesh::new(positions, faces)
    }

    #[test]
    fn verify_minimum_auto_collapses_flat_cube_to_6_quads() {
        let cancel = AtomicBool::new(false);
        let dense_cube = make_dense_cube(16); // 3,072 tris on a completely flat cube!
        let bvh = SurfaceBvh::build(&dense_cube);
        let sa = analyze_mesh_shapes(&dense_cube, false);

        let rep = minimum_auto_remesh(
            &dense_cube,
            &bvh,
            &sa,
            &[],
            0.5,
            Some(4000), // Even with Target Faces=4000, dead-flat cube MUST still collapse to 6 quads!
            Some(100_000),
            false,
            true,
            "auto",
            None,
            &cancel,
        )
        .unwrap();
        let (h, _) = rep.mesh.analyze_health_and_poles();
        println!(
            "[Minimum Auto DENSE CUBE (3072 tris)] base={} -> final={} faces, {} verts ({:.1}% quads) strips_collapsed={} removed={} watertight={} open={} nm={} max_err={:.3}%",
            rep.base_faces,
            h.face_count,
            h.vertex_count,
            h.quad_percent,
            rep.collapsed_strips,
            rep.removed_faces,
            h.is_watertight,
            h.open_edges,
            h.non_manifold_edges,
            rep.max_error_pct
        );
        assert!(h.quad_percent > 99.9, "Must be 100% quads");
        assert!(h.is_watertight, "Cube must stay watertight");
        assert_eq!(
            h.face_count, 6,
            "Dense 3,072-tri flat cube MUST collapse to literally 6 quads / 8 verts (got {} faces)!",
            h.face_count
        );
        assert_eq!(h.vertex_count, 8);
        assert!(rep.max_error_pct < 0.01);

        // Build a CAD Box + Thin Protruding Tapered Pin (like user's TestObj!) with subdivided flat walls
        let mut pin_box = make_dense_cube(6); // 432 tris on a sharp box
        // Extrude a crisp tapered rectangular pin straight out of the +X face center!
        for p in &mut pin_box.positions {
            if p.x > 0.99 && p.y.abs() <= 0.34 && p.z.abs() <= 0.34 {
                p.x = 2.1;
                p.y *= 0.45;
                p.z *= 0.45;
            }
        }
        let (orig_mn, orig_mx) = pin_box.bbox();
        let pb_bvh = SurfaceBvh::build(&pin_box);
        let pb_sa = analyze_mesh_shapes(&pin_box, false);
        // Test at MAXIMUM detail level (1.0 = Crisp High, just like user's screenshot!)
        let pb_rep =
            minimum_auto_remesh(&pin_box, &pb_bvh, &pb_sa, &[], 1.0, None, None, false, true, "auto", None, &cancel)
                .unwrap();
        let (pb_h, _) = pb_rep.mesh.analyze_health_and_poles();
        let (out_mn, out_mx) = pb_rep.mesh.bbox();
        let bbox_err = (orig_mn - out_mn).length().max((orig_mx - out_mx).length());
        println!(
            "[Minimum Auto CAD BOX+PIN (Crisp High)] src={} tris -> final={} faces, {} verts ({:.1}% quads) watertight={} open={} nm={} bbox_err={:.6} err={:.3}%",
            pin_box.faces.len(),
            pb_h.face_count,
            pb_h.vertex_count,
            pb_h.quad_percent,
            pb_h.is_watertight,
            pb_h.open_edges,
            pb_h.non_manifold_edges,
            bbox_err,
            pb_rep.max_error_pct
        );
        assert!(pb_h.quad_percent > 99.9);
        assert!(pb_h.is_watertight);
        assert!(bbox_err < 1e-4, "Corners & pin tip MUST stay 100% sharp (bbox_err={})!", bbox_err);
        assert!(
            pb_h.face_count <= 200,
            "CAD box+pin should stay ultra-minimal (got {} faces)!",
            pb_h.face_count
        );

        // Build an Organic Head with a VERY NARROW open mouth slot (0.8% gap!) to prove
        // Minimum Auto & Direct Exact Solver NEVER connect/bridge the upper and lower lips!
        let mut head = make_dense_cube(14); // 2,352 tris -> warp into smooth organic sphere + narrow open mouth slot!
        for p in &mut head.positions {
            let mut dir = p.normalize();
            // Carve a deep narrow open mouth cavity on the +Z front face around y in [-0.08, +0.08]
            if dir.z > 0.45 && dir.x.abs() < 0.48 && dir.y.abs() < 0.14 {
                let mouth_w = (1.0 - (dir.x.abs() / 0.48).powi(2)).max(0.0);
                let mouth_h = (1.0 - (dir.y.abs() / 0.14).powi(2)).max(0.0);
                // Deep recess into the mouth while keeping a razor-thin gap between upper & lower jaw!
                let depth = 0.55 * mouth_w * mouth_h;
                dir *= 1.0 - depth;
            }
            *p = dir;
        }
        let head_bvh = SurfaceBvh::build(&head);
        let head_sa = analyze_mesh_shapes(&head, false);
        let head_rep =
            minimum_auto_remesh(&head, &head_bvh, &head_sa, &[], 0.5, None, None, false, true, "auto", None, &cancel)
                .unwrap();
        let (hh, _) = head_rep.mesh.analyze_health_and_poles();
        // Verify a ray shot straight into the open mouth slot (z = +2 -> z = 0 along y = 0)
        // STILL penetrates deep into the mouth cavity (z < 0.65, proving NO lip bridge formed!)
        let out_head_bvh = SurfaceBvh::build(&head_rep.mesh);
        let (hit_pt, _) = out_head_bvh
            .raycast(Vec3::new(0.0, 0.0, 2.0), Vec3::new(0.0, 0.0, -1.0))
            .expect("Ray should hit back of mouth cavity");
        println!(
            "[Minimum Auto OPEN-MOUTH HEAD] src={} tris -> final={} faces ({:.1}% quads) watertight={} mouth_depth_z={:.3} (must be < 0.65!) err={:.2}%",
            head.faces.len(),
            hh.face_count,
            hh.quad_percent,
            hh.is_watertight,
            hit_pt.z,
            head_rep.max_error_pct
        );
        assert!(hh.quad_percent > 99.9);
        assert!(hh.is_watertight);
        assert!(
            hit_pt.z < 0.65,
            "Open mouth cavity was bridged shut (ray hit z={:.3})!",
            hit_pt.z
        );

        // Also verify Minimum Auto on hard_surface, organic_sculpt, and torus_knot!
        for preset in ["hard_surface", "organic_sculpt", "torus_knot"] {
            let src = generate_demo_mesh(preset);
            let bvh = SurfaceBvh::build(&src);
            let sa = analyze_mesh_shapes(&src, false);
            let rep = minimum_auto_remesh(&src, &bvh, &sa, &[], 0.5, None, None, false, true, "auto", None, &cancel)
                .unwrap();
            let (h, _) = rep.mesh.analyze_health_and_poles();
            println!(
                "[Minimum Auto {}] style={} base={} -> final={} faces, {} verts ({:.1}% quads) refined={} strips={} removed={} watertight={} open={} nm={} err={:.2}%",
                preset,
                sa.summary.style_label,
                rep.base_faces,
                h.face_count,
                h.vertex_count,
                h.quad_percent,
                rep.refined_quads,
                rep.collapsed_strips,
                rep.removed_faces,
                h.is_watertight,
                h.open_edges,
                h.non_manifold_edges,
                rep.max_error_pct
            );
            assert!(h.quad_percent > 99.9);
            assert!(h.is_watertight);
        }
    }
}
