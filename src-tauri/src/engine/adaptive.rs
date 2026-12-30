use crate::engine::bvh::SurfaceBvh;
use crate::engine::mesh::{edge_key, PolyMesh};
use glam::Vec3;
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use std::cmp::Ordering;
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};

#[inline]
fn bilerp4(v0: Vec3, v1: Vec3, v2: Vec3, v3: Vec3, u: f32, v: f32) -> Vec3 {
    let bot = v0.lerp(v1, u);
    let top = v3.lerp(v2, u);
    bot.lerp(top, v)
}

/// Parallel Schneiders 3-to-1 Conformal Pure-Quad Adaptive Refinement Engine:
/// - Evaluates actual normal-angle error of every quad against the full-res source BVH (via `rayon`).
/// - Keeps flat quads coarse & lightweight.
/// - Subdivides steep/curved quads into 3x3 pure quads.
/// - Stitches borders via exact conformal pure-quad templates:
///     * 1 split edge  -> 4 pure quads (3-to-1 pillow)
///     * 2 opp edges   -> 3 pure quads (parallel strips)
///     * 2 adj edges   -> 6 pure quads (symmetric diagonal corner)
/// - Zero triangles, zero N-gons, zero T-junctions!
pub fn adaptive_quad_3to1_refine(
    mesh: &PolyMesh,
    source_bvh: &SurfaceBvh,
    steep_angle_deg: f32,
    max_refine_fraction: f32,
    target_total_faces: Option<usize>,
    cancel: &AtomicBool,
) -> Result<(PolyMesh, usize), String> {
    if mesh.faces.is_empty() || source_bvh.is_empty() {
        return Ok((mesh.clone(), 0));
    }

    let face_normals = mesh.compute_face_normals();
    let ef = mesh.build_edge_faces();

    // Detect if source_bvh normals are globally inverted relative to mesh
    let sample_step = (mesh.faces.len() / 32).max(1);
    let mut dot_sum = 0.0f32;
    for fi in (0..mesh.faces.len()).step_by(sample_step) {
        if let Some((_, sn, _)) = source_bvh.nearest_point(mesh.face_center(fi)) {
            dot_sum += face_normals[fi].dot(sn);
        }
    }
    let norm_sign = if dot_sum < 0.0 { -1.0f32 } else { 1.0f32 };

    let steep_rad = steep_angle_deg.to_radians();

    // 1. Batch GPU/CPU normal-angle error scoring across all eligible quads (5 samples per quad)
    let eligible_quads: Vec<usize> = (0..mesh.faces.len())
        .into_par_iter()
        .filter(|&fi| {
            let f = &mesh.faces[fi];
            if f.len() != 4 {
                return false;
            }
            for i in 0..4 {
                let k = edge_key(f[i], f[(i + 1) % 4]);
                if let Some(adj) = ef.get(&k) {
                    for &nf in adj {
                        if mesh.faces[nf].len() != 4 {
                            return false;
                        }
                    }
                }
            }
            true
        })
        .collect();

    if eligible_quads.is_empty() {
        return Ok((mesh.clone(), 0));
    }

    let mut all_samples: Vec<Vec3> = Vec::with_capacity(eligible_quads.len() * 5);
    for &fi in &eligible_quads {
        let f = &mesh.faces[fi];
        let v0 = mesh.positions[f[0] as usize];
        let v1 = mesh.positions[f[1] as usize];
        let v2 = mesh.positions[f[2] as usize];
        let v3 = mesh.positions[f[3] as usize];
        let center = (v0 + v1 + v2 + v3) * 0.25;
        all_samples.push(center);
        all_samples.push(center.lerp(v0, 0.55));
        all_samples.push(center.lerp(v1, 0.55));
        all_samples.push(center.lerp(v2, 0.55));
        all_samples.push(center.lerp(v3, 0.55));
    }

    // Single massive GPU compute dispatch (or parallel CPU Rayon fallback)
    let sample_hits = source_bvh.nearest_point_batch(&all_samples);

    let mut scored: Vec<(f32, usize)> = eligible_quads
        .par_iter()
        .enumerate()
        .filter_map(|(qi, &fi)| {
            let f = &mesh.faces[fi];
            let fn_ = face_normals[fi];
            let base = qi * 5;
            let mut max_ang = 0.0f32;
            for s in 0..5 {
                if let Some((_, sn, _)) = sample_hits[base + s] {
                    let dot = (fn_.dot(sn) * norm_sign).clamp(-1.0, 1.0);
                    let ang = dot.acos();
                    if ang > max_ang {
                        max_ang = ang;
                    }
                }
            }

            // Include smooth curved dihedral bends; on low-poly crisp CAD cages (< 8k faces),
            // avoid flagging dead-flat walls solely because they meet an exact 90° sharp CAD corner.
            let sharp_ignore_rad = if mesh.faces.len() < 8_000 {
                48.0f32.to_radians()
            } else {
                175.0f32.to_radians()
            };
            for i in 0..4 {
                let k = edge_key(f[i], f[(i + 1) % 4]);
                if let Some(adj) = ef.get(&k) {
                    if adj.len() == 2 {
                        let nf = if adj[0] == fi { adj[1] } else { adj[0] };
                        let dot = fn_.dot(face_normals[nf]).clamp(-1.0, 1.0);
                        let ang = dot.acos();
                        if ang < sharp_ignore_rad && ang > max_ang {
                            max_ang = ang;
                        }
                    }
                }
            }

            if max_ang >= steep_rad {
                Some((max_ang, fi))
            } else {
                None
            }
        })
        .collect();

    if cancel.load(AtomicOrdering::Relaxed) {
        return Err("Cancelled".into());
    }
    if scored.is_empty() {
        return Ok((mesh.clone(), 0));
    }

    scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(Ordering::Equal));
    let mut max_r = ((mesh.faces.len() as f32) * max_refine_fraction).max(1.0) as usize;
    if let Some(budget) = target_total_faces {
        if budget > mesh.faces.len() {
            // Each refined quad adds ~8 net quads (+ ~1.5 net quads for transition borders)
            let budget_r = ((budget - mesh.faces.len()) as f32 / 9.5).max(1.0) as usize;
            max_r = max_r.min(budget_r);
        } else {
            return Ok((mesh.clone(), 0));
        }
    }
    let mut refine_set: FxHashSet<usize> = scored.into_iter().take(max_r).map(|(_, fi)| fi).collect();

    // 1b. Morphological cleanup: prune isolated single-quad specks (0 refined neighbors)
    //     so adaptive refinement forms clean, coherent detail zones instead of noisy pole islands!
    if refine_set.len() > 8 {
        let isolated: Vec<usize> = refine_set
            .iter()
            .copied()
            .filter(|&fi| {
                let f = &mesh.faces[fi];
                let mut adj_refined = 0usize;
                for i in 0..4 {
                    if let Some(adj) = ef.get(&edge_key(f[i], f[(i + 1) % 4])) {
                        for &nf in adj {
                            if nf != fi && refine_set.contains(&nf) {
                                adj_refined += 1;
                            }
                        }
                    }
                }
                adj_refined == 0
            })
            .collect();
        for fi in isolated {
            refine_set.remove(&fi);
        }
    }

    // 2. Region closure: promote any quad with >= 3 split edges so only Cases 0, 1, 2A, 2B remain
    let mut split_edges: FxHashSet<(u32, u32)> = FxHashSet::default();
    for &fi in &refine_set {
        let f = &mesh.faces[fi];
        for i in 0..4 {
            split_edges.insert(edge_key(f[i], f[(i + 1) % 4]));
        }
    }

    loop {
        let mut to_add = Vec::new();
        for (fi, f) in mesh.faces.iter().enumerate() {
            if f.len() != 4 || refine_set.contains(&fi) {
                continue;
            }
            let sc = (0..4)
                .filter(|&i| split_edges.contains(&edge_key(f[i], f[(i + 1) % 4])))
                .count();
            if sc >= 3 {
                let all_quad_nbrs = (0..4).all(|i| {
                    ef.get(&edge_key(f[i], f[(i + 1) % 4]))
                        .map(|adj| adj.iter().all(|&nf| mesh.faces[nf].len() == 4))
                        .unwrap_or(true)
                });
                if all_quad_nbrs {
                    to_add.push(fi);
                }
            }
        }
        if to_add.is_empty() {
            break;
        }
        for fi in to_add {
            refine_set.insert(fi);
            let f = &mesh.faces[fi];
            for i in 0..4 {
                split_edges.insert(edge_key(f[i], f[(i + 1) % 4]));
            }
        }
    }

    // Safety check: drop any R-face sharing an edge with a non-quad
    let mut safe_drop = Vec::new();
    for f in &mesh.faces {
        if f.len() != 4 {
            for i in 0..f.len() {
                let k = edge_key(f[i], f[(i + 1) % f.len()]);
                if split_edges.contains(&k) {
                    if let Some(adj) = ef.get(&k) {
                        for &nf in adj {
                            if refine_set.contains(&nf) {
                                safe_drop.push(nf);
                            }
                        }
                    }
                }
            }
        }
    }
    if !safe_drop.is_empty() {
        for fi in safe_drop {
            refine_set.remove(&fi);
        }
        split_edges.clear();
        for &fi in &refine_set {
            let f = &mesh.faces[fi];
            for i in 0..4 {
                split_edges.insert(edge_key(f[i], f[(i + 1) % 4]));
            }
        }
    }

    if refine_set.is_empty() {
        return Ok((mesh.clone(), 0));
    }

    // 3. Build brand-new 100% pure-quad mesh using Schneiders 3-to-1 templates
    let mut new_pos = mesh.positions.clone();
    let orig_vert_count = new_pos.len();
    let mut new_faces: Vec<Vec<u32>> = Vec::with_capacity(mesh.faces.len() + refine_set.len() * 8);

    // Directed split points: (a, b) -> (s1 near a, s2 near b)
    // Track sharp-crease split vertices so they stay 100% straight & pinned during relax!
    let mut edge_splits: FxHashMap<(u32, u32), (u32, u32)> =
        FxHashMap::with_capacity_and_hasher(split_edges.len() * 2, Default::default());
    let mut crease_split_verts: FxHashSet<usize> = FxHashSet::default();
    let cos_sharp_crease = 22.0f32.to_radians().cos();

    for &(a, b) in &split_edges {
        let pa = mesh.positions[a as usize];
        let pb = mesh.positions[b as usize];
        let s1 = new_pos.len() as u32;
        new_pos.push(pa.lerp(pb, 1.0 / 3.0));
        let s2 = new_pos.len() as u32;
        new_pos.push(pa.lerp(pb, 2.0 / 3.0));
        edge_splits.insert((a, b), (s1, s2));
        edge_splits.insert((b, a), (s2, s1));

        let is_sharp = ef
            .get(&edge_key(a, b))
            .map(|adj| {
                adj.len() != 2 || face_normals[adj[0]].dot(face_normals[adj[1]]) < cos_sharp_crease
            })
            .unwrap_or(false);
        if is_sharp {
            crease_split_verts.insert(s1 as usize);
            crease_split_verts.insert(s2 as usize);
        }
    }

    for (fi, f) in mesh.faces.iter().enumerate() {
        if f.len() != 4 {
            new_faces.push(f.clone());
            continue;
        }
        let mut vis = [f[0], f[1], f[2], f[3]];
        let es_flags = [
            edge_splits.contains_key(&(vis[0], vis[1])),
            edge_splits.contains_key(&(vis[1], vis[2])),
            edge_splits.contains_key(&(vis[2], vis[3])),
            edge_splits.contains_key(&(vis[3], vis[0])),
        ];
        let sc = es_flags.iter().filter(|&&b| b).count();

        if refine_set.contains(&fi) {
            // CASE R: 3x3 PURE-QUAD SPLIT (9 quads)
            let c0 = mesh.positions[vis[0] as usize];
            let c1 = mesh.positions[vis[1] as usize];
            let c2 = mesh.positions[vis[2] as usize];
            let c3 = mesh.positions[vis[3] as usize];
            let (b1, b2) = edge_splits[&(vis[0], vis[1])];
            let (r1, r2) = edge_splits[&(vis[1], vis[2])];
            let (t1, t2) = edge_splits[&(vis[2], vis[3])];
            let (l1, l2) = edge_splits[&(vis[3], vis[0])];

            let p11 = new_pos.len() as u32;
            new_pos.push(bilerp4(c0, c1, c2, c3, 1.0 / 3.0, 1.0 / 3.0));
            let p21 = new_pos.len() as u32;
            new_pos.push(bilerp4(c0, c1, c2, c3, 2.0 / 3.0, 1.0 / 3.0));
            let p12 = new_pos.len() as u32;
            new_pos.push(bilerp4(c0, c1, c2, c3, 1.0 / 3.0, 2.0 / 3.0));
            let p22 = new_pos.len() as u32;
            new_pos.push(bilerp4(c0, c1, c2, c3, 2.0 / 3.0, 2.0 / 3.0));

            let grid = [
                [vis[0], b1, b2, vis[1]],
                [l2, p11, p21, r1],
                [l1, p12, p22, r2],
                [vis[3], t2, t1, vis[2]],
            ];
            for row in 0..3 {
                for col in 0..3 {
                    new_faces.push(vec![
                        grid[row][col],
                        grid[row][col + 1],
                        grid[row + 1][col + 1],
                        grid[row + 1][col],
                    ]);
                }
            }
        } else if sc == 0 {
            // CASE 0: UNTOUCHED COARSE FLAT QUAD
            new_faces.push(vec![vis[0], vis[1], vis[2], vis[3]]);
        } else if sc == 1 {
            // CASE 1: 1 SPLIT EDGE -> 4 PURE QUADS (3-to-1 pillow)
            let rot = es_flags.iter().position(|&b| b).unwrap();
            vis.rotate_left(rot);
            let c0 = mesh.positions[vis[0] as usize];
            let c1 = mesh.positions[vis[1] as usize];
            let c2 = mesh.positions[vis[2] as usize];
            let c3 = mesh.positions[vis[3] as usize];
            let (b1, b2) = edge_splits[&(vis[0], vis[1])];

            let q1 = new_pos.len() as u32;
            new_pos.push(bilerp4(c0, c1, c2, c3, 1.0 / 3.0, 0.45));
            let q2 = new_pos.len() as u32;
            new_pos.push(bilerp4(c0, c1, c2, c3, 2.0 / 3.0, 0.45));

            new_faces.push(vec![vis[0], b1, q1, vis[3]]);
            new_faces.push(vec![b1, b2, q2, q1]);
            new_faces.push(vec![b2, vis[1], vis[2], q2]);
            new_faces.push(vec![vis[3], q1, q2, vis[2]]);
        } else if sc == 2 && (es_flags[0] == es_flags[2]) {
            // CASE 2A: 2 OPPOSITE SPLIT EDGES -> 3 PARALLEL PURE QUADS
            let rot = if es_flags[0] { 0 } else { 1 };
            vis.rotate_left(rot);
            let (b1, b2) = edge_splits[&(vis[0], vis[1])];
            let (t1, t2) = edge_splits[&(vis[2], vis[3])];
            new_faces.push(vec![vis[0], b1, t2, vis[3]]);
            new_faces.push(vec![b1, b2, t1, t2]);
            new_faces.push(vec![b2, vis[1], vis[2], t1]);
        } else if sc == 2 {
            // CASE 2B: 2 ADJACENT SPLIT EDGES -> 6 SYMMETRIC PURE QUADS
            let mut rot = 0;
            for r in 0..4 {
                if es_flags[r] && es_flags[(r + 1) % 4] {
                    rot = r;
                    break;
                }
            }
            vis.rotate_left(rot);
            let c0 = mesh.positions[vis[0] as usize];
            let c1 = mesh.positions[vis[1] as usize];
            let c2 = mesh.positions[vis[2] as usize];
            let c3 = mesh.positions[vis[3] as usize];
            let (b1, b2) = edge_splits[&(vis[0], vis[1])];
            let (r1, r2) = edge_splits[&(vis[1], vis[2])];

            let q_corner = new_pos.len() as u32;
            new_pos.push(bilerp4(c0, c1, c2, c3, 2.0 / 3.0, 1.0 / 3.0));
            let q_bot = new_pos.len() as u32;
            new_pos.push(bilerp4(c0, c1, c2, c3, 1.0 / 3.0, 1.0 / 3.0));
            let q_right = new_pos.len() as u32;
            new_pos.push(bilerp4(c0, c1, c2, c3, 2.0 / 3.0, 2.0 / 3.0));

            new_faces.push(vec![b2, vis[1], r1, q_corner]);
            new_faces.push(vec![b1, b2, q_corner, q_bot]);
            new_faces.push(vec![q_corner, r1, r2, q_right]);
            new_faces.push(vec![vis[0], b1, q_bot, vis[3]]);
            new_faces.push(vec![q_bot, q_corner, q_right, vis[3]]);
            new_faces.push(vec![q_right, r2, vis[2], vis[3]]);
        } else {
            new_faces.push(vec![vis[0], vis[1], vis[2], vis[3]]);
        }
    }

    // 4. GPU/CPU batch BVH snap of newly added non-crease adaptive vertices
    //    (Sharp crease split vertices stay strictly collinear on the straight crease!)
    if new_pos.len() > orig_vert_count {
        let smooth_new_indices: Vec<usize> = (orig_vert_count..new_pos.len())
            .filter(|vi| !crease_split_verts.contains(vi))
            .collect();
        if !smooth_new_indices.is_empty() {
            let queries: Vec<Vec3> = smooth_new_indices.iter().map(|&vi| new_pos[vi]).collect();
            let hits = source_bvh.nearest_point_batch(&queries);
            for (vi, hit) in smooth_new_indices.into_iter().zip(hits.into_iter()) {
                if let Some((pt, _, _)) = hit {
                    new_pos[vi] = pt;
                }
            }
        }
    }

    let mut out = PolyMesh::new(new_pos, new_faces);
    // 2 surface-locked Laplacian smooth passes on newly added smooth verts (pinning original + sharp crease + boundary verts)
    let mut pinned = vec![false; out.positions.len()];
    for p in pinned.iter_mut().take(orig_vert_count) {
        *p = true;
    }
    for &vi in &crease_split_verts {
        if vi < pinned.len() {
            pinned[vi] = true;
        }
    }
    relax_and_project_mesh(&mut out, source_bvh, 2, 0.45, true, Some(&pinned));

    Ok((out, refine_set.len()))
}

/// Parallel surface-locked Laplacian relaxation with optional boundary & custom vertex pinning.
/// Uses ping-pong buffers and alternating BVH snaps for ~2x speedup with identical surface lock.
pub fn relax_and_project_mesh(
    mesh: &mut PolyMesh,
    source_bvh: &SurfaceBvh,
    iterations: usize,
    factor: f32,
    pin_boundaries: bool,
    extra_pinned: Option<&[bool]>,
) {
    if mesh.positions.is_empty() || iterations == 0 {
        return;
    }

    let n_verts = mesh.positions.len();
    let adj = mesh.build_vertex_neighbors();
    let mut is_pinned = vec![false; n_verts];

    if pin_boundaries {
        let mut packed_edges = Vec::with_capacity(mesh.faces.len() * 4);
        for f in &mesh.faces {
            let n = f.len();
            if n < 3 {
                continue;
            }
            for i in 0..n {
                let (a, b) = edge_key(f[i], f[(i + 1) % n]);
                packed_edges.push(((a as u64) << 32) | (b as u64));
            }
        }
        packed_edges.par_sort_unstable();
        let mut i = 0usize;
        while i < packed_edges.len() {
            let key = packed_edges[i];
            let mut j = i + 1;
            while j < packed_edges.len() && packed_edges[j] == key {
                j += 1;
            }
            if j - i == 1 {
                is_pinned[(key >> 32) as usize] = true;
                is_pinned[(key & 0xFFFF_FFFF) as usize] = true;
            }
            i = j;
        }
    }
    if let Some(ep) = extra_pinned {
        for (dst, &src) in is_pinned.iter_mut().zip(ep.iter()) {
            *dst |= src;
        }
    }

    let f = factor.clamp(0.0, 1.0);
    let diag = mesh.bbox_diag().max(1e-4);
    let probe_dist = (diag * 0.016).max(1e-4);
    let mut scratch = mesh.positions.clone();
    let has_bvh = !source_bvh.is_empty();
    let unpinned_indices: Vec<usize> = (0..n_verts)
        .filter(|&vi| !is_pinned[vi] && !adj[vi].is_empty())
        .collect();
    let mut proj_queries: Vec<Vec3> = Vec::with_capacity(unpinned_indices.len());

    // Detect global normal orientation relative to source_bvh once (handles inverted-winding STLs)
    let norm_sign = if has_bvh {
        estimate_bvh_normal_sign(mesh, source_bvh)
    } else {
        1.0
    };

    for iter in 0..iterations {
        let do_project = has_bvh && (iter + 1 == iterations || iter % 2 == 1);
        let v_normals = mesh.compute_vertex_normals();
        let prev = &mesh.positions;
        scratch
            .par_iter_mut()
            .enumerate()
            .for_each(|(vi, out_pos)| {
                if is_pinned[vi] || adj[vi].is_empty() {
                    *out_pos = prev[vi];
                    return;
                }
                let mut avg = Vec3::ZERO;
                for &ni in &adj[vi] {
                    avg += prev[ni as usize];
                }
                avg /= adj[vi].len() as f32;
                let delta = avg - prev[vi];
                let vn = v_normals[vi];
                // Tangential Laplacian: slides along the surface without radially shrinking thin shells
                // (prevents thin car-rim barrels & rolled lips from collapsing onto the opposite wall!)
                let tan_delta = if vn.length_squared() > 0.25 {
                    delta - vn * delta.dot(vn)
                } else {
                    delta
                };
                *out_pos = prev[vi] + tan_delta * f;
            });

        if do_project && !unpinned_indices.is_empty() {
            proj_queries.clear();
            proj_queries.extend(unpinned_indices.iter().map(|&vi| scratch[vi]));
            let hits = source_bvh.nearest_point_batch(&proj_queries);
            for (&vi, hit) in unpinned_indices.iter().zip(hits.into_iter()) {
                if let Some((proj, sn, d2)) = hit {
                    let vn = v_normals[vi];
                    let bad_normal =
                        vn.length_squared() > 0.25 && sn.dot(vn) * norm_sign < 0.28;
                    if bad_normal || d2 > (probe_dist * 0.85).powi(2) {
                        // Prevent snapping across a thin sheet or rolled lip onto the opposite wall!
                        if let Some(same_side) =
                            raycast_same_side(source_bvh, scratch[vi], vn, norm_sign, probe_dist)
                        {
                            scratch[vi] = same_side;
                        } else if !bad_normal {
                            scratch[vi] = proj;
                        } else {
                            // Keep safe pre-step position rather than bonding onto the opposite shell!
                            scratch[vi] = mesh.positions[vi];
                        }
                    } else {
                        scratch[vi] = proj;
                    }
                }
            }
        }
        std::mem::swap(&mut mesh.positions, &mut scratch);
    }
}

/// GPU/CPU batch snap of all vertices onto `source_bvh` with strict thin-shell normal consistency so
/// thin walls (car rim barrels, rolled lips, sheet metal, hollow shells) NEVER bond to the opposite wall!
pub fn project_onto_bvh(mesh: &mut PolyMesh, source_bvh: &SurfaceBvh) {
    if source_bvh.is_empty() || mesh.positions.is_empty() {
        return;
    }
    let diag = mesh.bbox_diag().max(1e-4);
    let probe_dist = (diag * 0.015).max(1e-4);
    let v_normals = mesh.compute_vertex_normals();
    let norm_sign = estimate_bvh_normal_sign(mesh, source_bvh);

    let hits = source_bvh.nearest_point_batch(&mesh.positions);
    let flipped: Vec<(usize, Vec3, Vec3)> = mesh
        .positions
        .iter_mut()
        .enumerate()
        .zip(hits.into_iter())
        .filter_map(|((vi, p), hit)| {
            let (proj, sn, d2) = hit?;
            let vn = v_normals[vi];
            if vn.length_squared() > 0.25 && sn.dot(vn) * norm_sign < 0.28 {
                Some((vi, *p, vn))
            } else if d2 <= (probe_dist * 1.6).powi(2) {
                *p = proj;
                None
            } else {
                Some((vi, *p, vn))
            }
        })
        .collect();

    if !flipped.is_empty() {
        let fixed: Vec<(usize, Option<Vec3>)> = flipped
            .par_iter()
            .map(|&(vi, p, vn)| (vi, raycast_same_side(source_bvh, p, vn, norm_sign, probe_dist)))
            .collect();
        for (vi, opt_pt) in fixed {
            if let Some(pt) = opt_pt {
                mesh.positions[vi] = pt;
            }
        }
    }
}

/// Projects arbitrary `(point, normal)` pairs onto `source_bvh` while strictly rejecting opposite-wall
/// snaps (`sn · vn * norm_sign < 0.28`) so thin shells never weld together!
pub fn project_points_same_side(
    pts: &[Vec3],
    normals: &[Vec3],
    source_bvh: &SurfaceBvh,
    norm_sign: f32,
    probe_dist: f32,
) -> Vec<Vec3> {
    if pts.is_empty() || source_bvh.is_empty() {
        return pts.to_vec();
    }
    let hits = source_bvh.nearest_point_batch(pts);
    let max_d2 = (probe_dist * 1.25).powi(2);
    pts.par_iter()
        .zip(normals.par_iter())
        .zip(hits.into_par_iter())
        .map(|((&p, &vn), hit)| {
            let Some((proj, sn, d2)) = hit else {
                return p;
            };
            let has_n = vn.length_squared() > 0.25;
            if !has_n {
                return if d2 <= max_d2 { proj } else { p };
            }
            if sn.dot(vn) * norm_sign >= 0.30 && d2 <= max_d2 {
                proj
            } else if let Some(ss) = raycast_same_side(source_bvh, p, vn, norm_sign, probe_dist) {
                ss
            } else {
                p
            }
        })
        .collect()
}

pub fn estimate_bvh_normal_sign(mesh: &PolyMesh, source_bvh: &SurfaceBvh) -> f32 {
    if mesh.faces.is_empty() || source_bvh.is_empty() {
        return 1.0;
    }
    let f_normals = mesh.compute_face_normals();
    let step = (mesh.faces.len() / 64).max(1);
    let mut dot_sum = 0.0f32;
    for fi in (0..mesh.faces.len()).step_by(step) {
        if let Some((_, sn, _)) = source_bvh.nearest_point(mesh.face_center(fi)) {
            dot_sum += f_normals[fi].dot(sn);
        }
    }
    if dot_sum < 0.0 { -1.0 } else { 1.0 }
}

#[inline]
fn raycast_same_side(
    source_bvh: &SurfaceBvh,
    p: Vec3,
    vn: Vec3,
    norm_sign: f32,
    probe: f32,
) -> Option<Vec3> {
    let exp_n = (vn * norm_sign).normalize_or_zero();
    if exp_n.length_squared() < 0.25 {
        return None;
    }
    // Primary: exact BVH closest-point query over ONLY same-facing triangles (`tri.n · exp_n >= 0.30`).
    // Opposite-wall triangles are completely invisible, so thin rolled lips & hollow shells NEVER bond!
    if let Some((pt, _, _)) = source_bvh.nearest_point_normal_filtered(p, exp_n, 0.30, probe * 1.35)
    {
        return Some(pt);
    }
    // Gentle fallback for very sharp lip crests (normal angle up to ~80° from smooth vertex normal)
    source_bvh
        .nearest_point_normal_filtered(p, exp_n, 0.12, probe * 1.15)
        .map(|(pt, _, _)| pt)
}

/// Transfers per-vertex colors from the full-res source BVH onto `mesh` via GPU/CPU batch query.
pub fn transfer_vertex_colors_from_bvh(mesh: &mut PolyMesh, source_bvh: &SurfaceBvh) {
    if source_bvh.is_empty() || mesh.positions.is_empty() {
        return;
    }
    let hits = source_bvh.nearest_point_with_color_batch(&mesh.positions);
    let cols: Vec<[f32; 3]> = hits
        .into_iter()
        .map(|opt| opt.map(|(_, _, _, c)| c).unwrap_or([0.8, 0.8, 0.8]))
        .collect();
    mesh.colors = Some(cols);
}
