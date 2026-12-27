use crate::engine::mesh::{edge_key, PolyMesh};
use glam::{DMat4, DVec3, DVec4, Vec3};
use rustc_hash::{FxHashMap, FxHashSet};
use std::cmp::Ordering;
use std::collections::{BinaryHeap, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};

#[derive(Clone, Debug)]
pub struct HealOptions {
    pub single_solid_only: bool,
    pub close_holes: bool,
}

/// Fast, non-blocking scan healer:
/// - Clean-mesh early-out (skips heavy ops on manifold watertight meshes)
/// - O(N) spatial-hash vertex welding
/// - Zero-area/degenerate face removal
/// - Non-manifold fin stripping
/// - Single-pass island debris removal
/// - Safe O(E_b) boundary loop tracing & fan-capping
/// - Half-edge winding repair & outward volume orientation
pub fn heal_scan_mesh(
    mesh: &mut PolyMesh,
    opts: &HealOptions,
    cancel: &AtomicBool,
) -> Result<(), String> {
    if cancel.load(AtomicOrdering::Relaxed) {
        return Err("Cancelled".into());
    }
    let diag = mesh.bbox_diag();
    // Fast zero-allocation edge check before building any HashMap
    let (health, _) = mesh.analyze_health_and_poles_opts(false);
    let boundaries = health.open_edges;
    let non_manifold = health.non_manifold_edges;

    let is_clean = boundaries == 0 && non_manifold == 0;
    let mut topo_changed = false;

    if !is_clean {
        // 1. O(N) Spatial-hash vertex welding
        let weld_dist = diag * 1e-4;
        if weld_vertices_spatial(mesh, weld_dist) {
            topo_changed = true;
        }
        if cancel.load(AtomicOrdering::Relaxed) {
            return Err("Cancelled".into());
        }

        // 2. Remove degenerate / collapsed faces
        let area_eps = (diag * 1e-6).powi(2);
        let prev_f = mesh.faces.len();
        mesh.faces.retain(|f| {
            if f.len() < 3 {
                return false;
            }
            for i in 0..f.len() {
                if f[i] == f[(i + 1) % f.len()] {
                    return false;
                }
            }
            let p0 = mesh.positions[f[0] as usize];
            let p1 = mesh.positions[f[1] as usize];
            let p2 = mesh.positions[f[2] as usize];
            (p1 - p0).cross(p2 - p0).length_squared() > area_eps
        });
        if mesh.faces.len() != prev_f {
            topo_changed = true;
        }

        // 3. Strip non-manifold fin faces (up to 3 passes)
        for _ in 0..3 {
            let ef = mesh.build_edge_faces();
            let mut to_remove = vec![false; mesh.faces.len()];
            let mut found_nm = false;
            for fs in ef.values() {
                if fs.len() > 2 {
                    found_nm = true;
                    let mut ranked: Vec<(usize, f32)> =
                        fs.iter().map(|&fi| (fi, mesh.face_area(fi))).collect();
                    ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal));
                    for &(extra_fi, _) in &ranked[2..] {
                        to_remove[extra_fi] = true;
                    }
                }
            }
            if !found_nm {
                break;
            }
            let mut kept = Vec::with_capacity(mesh.faces.len());
            for (fi, f) in mesh.faces.drain(..).enumerate() {
                if !to_remove[fi] {
                    kept.push(f);
                }
            }
            mesh.faces = kept;
            topo_changed = true;
        }
    }

    if cancel.load(AtomicOrdering::Relaxed) {
        return Err("Cancelled".into());
    }

    // 4. Single-pass floating debris removal
    if remove_floating_debris(mesh, opts.single_solid_only, 0.025) {
        topo_changed = true;
    }

    // 5. Safe boundary loop tracing & capping
    if opts.close_holes && (!is_clean || topo_changed) {
        if cap_boundary_loops(mesh) {
            topo_changed = true;
        }
    }

    // 6. Winding consistency check + BFS orientation fix
    if topo_changed || has_inconsistent_winding(mesh) {
        fix_consistent_winding(mesh);
    }

    // 7. Ensure outward-facing orientation on closed shells
    let final_ef = mesh.build_edge_faces();
    let final_bounds = final_ef.values().filter(|fs| fs.len() == 1).count();
    if final_bounds == 0 && !mesh.faces.is_empty() && mesh.signed_volume() < 0.0 {
        for f in &mut mesh.faces {
            f.reverse();
        }
    }

    mesh.compact_unused_vertices();
    Ok(())
}

fn weld_vertices_spatial(mesh: &mut PolyMesh, dist: f32) -> bool {
    if dist <= 0.0 || mesh.positions.is_empty() {
        return false;
    }
    let inv = 1.0 / dist;
    let mut grid: FxHashMap<(i32, i32, i32), u32> =
        FxHashMap::with_capacity_and_hasher(mesh.positions.len(), Default::default());
    let mut remap = vec![0u32; mesh.positions.len()];
    let mut new_pos = Vec::with_capacity(mesh.positions.len());
    let mut new_col = mesh.colors.as_ref().map(|c| Vec::with_capacity(c.len()));
    let mut merged = false;

    for (i, &p) in mesh.positions.iter().enumerate() {
        let key = (
            (p.x * inv).round() as i32,
            (p.y * inv).round() as i32,
            (p.z * inv).round() as i32,
        );
        if let Some(&existing) = grid.get(&key) {
            remap[i] = existing;
            merged = true;
        } else {
            let idx = new_pos.len() as u32;
            grid.insert(key, idx);
            remap[i] = idx;
            new_pos.push(p);
            if let (Some(src), Some(dst)) = (&mesh.colors, &mut new_col) {
                dst.push(src[i]);
            }
        }
    }

    if !merged {
        return false;
    }

    for f in &mut mesh.faces {
        for vi in f.iter_mut() {
            *vi = remap[*vi as usize];
        }
        // Remove consecutive duplicates
        f.dedup();
        if f.len() >= 2 && f.first() == f.last() {
            f.pop();
        }
    }
    mesh.faces.retain(|f| f.len() >= 3);
    mesh.positions = new_pos;
    mesh.colors = new_col;
    true
}

pub fn remove_floating_debris(mesh: &mut PolyMesh, single_solid_only: bool, min_ratio: f32) -> bool {
    let ef = mesh.build_edge_faces();
    let islands = mesh.find_face_islands(&ef);
    if islands.len() <= 1 {
        return false;
    }
    let largest = islands[0].len();
    let min_keep = ((largest as f32) * min_ratio).max(8.0) as usize;
    let mut keep_face = vec![false; mesh.faces.len()];
    for &fi in &islands[0] {
        keep_face[fi] = true;
    }
    let mut removed_any = false;
    for isl in &islands[1..] {
        if !single_solid_only && isl.len() >= min_keep {
            for &fi in isl {
                keep_face[fi] = true;
            }
        } else {
            removed_any = true;
        }
    }
    if !removed_any {
        return false;
    }
    let mut new_faces = Vec::with_capacity(mesh.faces.len());
    for (fi, f) in mesh.faces.drain(..).enumerate() {
        if keep_face[fi] {
            new_faces.push(f);
        }
    }
    mesh.faces = new_faces;
    true
}

fn cap_boundary_loops(mesh: &mut PolyMesh) -> bool {
    let ef = mesh.build_edge_faces();
    // Directed boundary edges opposite to face winding so cap faces match orientation
    let mut next_map: FxHashMap<u32, Vec<u32>> = FxHashMap::default();
    let mut directed_edges = Vec::new();
    for f in &mesh.faces {
        let n = f.len();
        for i in 0..n {
            let a = f[i];
            let b = f[(i + 1) % n];
            if ef.get(&edge_key(a, b)).map(|v| v.len()) == Some(1) {
                // Reverse direction (b -> a) for filling hole consistently
                next_map.entry(b).or_default().push(a);
                directed_edges.push((b, a));
            }
        }
    }
    if directed_edges.is_empty() {
        return false;
    }

    let mut visited: FxHashSet<(u32, u32)> = FxHashSet::default();
    let mut capped = false;

    for &(start_a, start_b) in &directed_edges {
        if visited.contains(&(start_a, start_b)) {
            continue;
        }
        visited.insert((start_a, start_b));
        let mut loop_v = vec![start_a, start_b];
        let mut cur = start_b;
        let mut closed = false;

        for _ in 0..(directed_edges.len() + 2) {
            let mut found = None;
            if let Some(cands) = next_map.get(&cur) {
                for &nxt in cands {
                    if !visited.contains(&(cur, nxt)) {
                        found = Some(nxt);
                        break;
                    }
                }
            }
            if let Some(nxt) = found {
                visited.insert((cur, nxt));
                if nxt == start_a {
                    closed = true;
                    break;
                }
                loop_v.push(nxt);
                cur = nxt;
            } else {
                break;
            }
        }

        if closed && loop_v.len() >= 3 {
            if loop_v.len() == 3 {
                mesh.faces.push(loop_v);
                capped = true;
            } else if loop_v.len() == 4 {
                mesh.faces.push(vec![loop_v[0], loop_v[1], loop_v[2]]);
                mesh.faces.push(vec![loop_v[0], loop_v[2], loop_v[3]]);
                capped = true;
            } else {
                let mut center = Vec3::ZERO;
                for &vi in &loop_v {
                    center += mesh.positions[vi as usize];
                }
                center /= loop_v.len() as f32;
                let vc = mesh.positions.len() as u32;
                mesh.positions.push(center);
                if let Some(cols) = &mut mesh.colors {
                    cols.push([0.8, 0.8, 0.8]);
                }
                let n = loop_v.len();
                for i in 0..n {
                    mesh.faces.push(vec![loop_v[i], loop_v[(i + 1) % n], vc]);
                }
                capped = true;
            }
        }
    }

    capped
}

fn has_inconsistent_winding(mesh: &PolyMesh) -> bool {
    let mut dir_seen: FxHashMap<(u32, u32), (u32, u32)> =
        FxHashMap::with_capacity_and_hasher(mesh.faces.len() * 2, Default::default());
    for f in &mesh.faces {
        let n = f.len();
        for i in 0..n {
            let a = f[i];
            let b = f[(i + 1) % n];
            let k = edge_key(a, b);
            if let Some(&(pa, pb)) = dir_seen.get(&k) {
                if pa == a && pb == b {
                    return true;
                }
            } else {
                dir_seen.insert(k, (a, b));
            }
        }
    }
    false
}

fn fix_consistent_winding(mesh: &mut PolyMesh) {
    let ef = mesh.build_edge_faces();
    let n_faces = mesh.faces.len();
    let mut visited = vec![false; n_faces];

    for start in 0..n_faces {
        if visited[start] {
            continue;
        }
        visited[start] = true;
        let mut q = VecDeque::new();
        q.push_back(start);

        while let Some(fi) = q.pop_front() {
            let f_edges: Vec<(u32, u32)> = {
                let f = &mesh.faces[fi];
                (0..f.len()).map(|i| (f[i], f[(i + 1) % f.len()])).collect()
            };
            for (a, b) in f_edges {
                let k = edge_key(a, b);
                if let Some(adj) = ef.get(&k) {
                    if adj.len() != 2 {
                        continue;
                    }
                    let nf = if adj[0] == fi { adj[1] } else { adj[0] };
                    if visited[nf] {
                        continue;
                    }
                    visited[nf] = true;
                    // Check if nf traverses (a -> b) in the SAME direction (meaning inverted!)
                    let same_dir = {
                        let other = &mesh.faces[nf];
                        (0..other.len()).any(|j| other[j] == a && other[(j + 1) % other.len()] == b)
                    };
                    if same_dir {
                        mesh.faces[nf].reverse();
                    }
                    q.push_back(nf);
                }
            }
        }
    }
}

/// Fast Garland-Heckbert Quadric Error Metric (QEM) edge-collapse decimation
/// for simplifying ultra-dense scans (>120k tris) before analysis & remeshing.
#[allow(dead_code)]
pub fn qem_pre_decimate(
    mesh: &PolyMesh,
    target_faces: usize,
    cancel: &AtomicBool,
) -> Result<PolyMesh, String> {
    let tri = mesh.triangulate();
    if tri.faces.len() <= target_faces || target_faces < 500 {
        return Ok(tri);
    }

    let n_verts = tri.positions.len();
    let mut positions = tri.positions.clone();
    let mut quadrics = vec![[0.0f64; 10]; n_verts]; // Symmetric 4x4 upper triangle

    // Accumulate plane quadrics
    for f in &tri.faces {
        let p0 = positions[f[0] as usize].as_dvec3();
        let p1 = positions[f[1] as usize].as_dvec3();
        let p2 = positions[f[2] as usize].as_dvec3();
        let n = (p1 - p0).cross(p2 - p0).normalize_or_zero();
        if n.length_squared() < 0.5 {
            continue;
        }
        let d = -n.dot(p0);
        let q = plane_quadric(n.x, n.y, n.z, d);
        for &vi in f {
            add_q(&mut quadrics[vi as usize], &q);
        }
    }

    // Track boundary vertices to penalize border collapses
    let ef = tri.build_edge_faces();
    let mut is_boundary = vec![false; n_verts];
    for (&(a, b), fs) in &ef {
        if fs.len() == 1 {
            is_boundary[a as usize] = true;
            is_boundary[b as usize] = true;
        }
    }

    #[derive(Clone, Copy)]
    struct CollapseCand {
        cost: f64,
        a: u32,
        b: u32,
        pos: Vec3,
    }
    impl PartialEq for CollapseCand {
        fn eq(&self, other: &Self) -> bool {
            self.cost == other.cost
        }
    }
    impl Eq for CollapseCand {}
    impl PartialOrd for CollapseCand {
        fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
            other.cost.partial_cmp(&self.cost) // Min-heap
        }
    }
    impl Ord for CollapseCand {
        fn cmp(&self, other: &Self) -> Ordering {
            self.partial_cmp(other).unwrap_or(Ordering::Equal)
        }
    }

    let mut heap = BinaryHeap::with_capacity(ef.len());
    for &(a, b) in ef.keys() {
        let (pos, mut cost) = eval_edge_qem(&positions, &quadrics, a, b);
        if is_boundary[a as usize] || is_boundary[b as usize] {
            cost += 1e3;
        }
        heap.push(CollapseCand { cost, a, b, pos });
    }

    // Union-Find vertex merging
    let mut parent: Vec<u32> = (0..n_verts as u32).collect();
    fn find(parent: &mut [u32], mut x: u32) -> u32 {
        while parent[x as usize] != x {
            parent[x as usize] = parent[parent[x as usize] as usize];
            x = parent[x as usize];
        }
        x
    }

    let mut est_faces = tri.faces.len();
    let mut steps = 0usize;
    while est_faces > target_faces {
        steps += 1;
        if steps % 4096 == 0 && cancel.load(AtomicOrdering::Relaxed) {
            return Err("Cancelled".into());
        }
        let Some(cand) = heap.pop() else { break };
        let ra = find(&mut parent, cand.a);
        let rb = find(&mut parent, cand.b);
        if ra == rb {
            continue;
        }
        // Merge rb -> ra
        parent[rb as usize] = ra;
        positions[ra as usize] = cand.pos;
        let qb = quadrics[rb as usize];
        add_q(&mut quadrics[ra as usize], &qb);
        is_boundary[ra as usize] |= is_boundary[rb as usize];
        est_faces = est_faces.saturating_sub(2);
    }

    // Rebuild faces with collapsed vertex indices
    let mut new_faces = Vec::with_capacity(target_faces);
    for f in &tri.faces {
        let a = find(&mut parent, f[0]);
        let b = find(&mut parent, f[1]);
        let c = find(&mut parent, f[2]);
        if a != b && b != c && c != a {
            new_faces.push(vec![a, b, c]);
        }
    }

    let mut out = PolyMesh::new(positions, new_faces);
    out.compact_unused_vertices();
    Ok(out)
}

#[inline]
fn plane_quadric(a: f64, b: f64, c: f64, d: f64) -> [f64; 10] {
    [
        a * a, a * b, a * c, a * d,
        b * b, b * c, b * d,
        c * c, c * d,
        d * d,
    ]
}

#[inline]
fn add_q(dst: &mut [f64; 10], src: &[f64; 10]) {
    for i in 0..10 {
        dst[i] += src[i];
    }
}

#[inline]
fn eval_q(q: &[f64; 10], p: DVec3) -> f64 {
    let (x, y, z) = (p.x, p.y, p.z);
    (q[0] * x * x
        + 2.0 * q[1] * x * y
        + 2.0 * q[2] * x * z
        + 2.0 * q[3] * x
        + q[4] * y * y
        + 2.0 * q[5] * y * z
        + 2.0 * q[6] * y
        + q[7] * z * z
        + 2.0 * q[8] * z
        + q[9])
        .max(0.0)
}

fn eval_edge_qem(positions: &[Vec3], quadrics: &[[f64; 10]], a: u32, b: u32) -> (Vec3, f64) {
    let mut q = quadrics[a as usize];
    add_q(&mut q, &quadrics[b as usize]);

    let pa = positions[a as usize].as_dvec3();
    let pb = positions[b as usize].as_dvec3();
    let pm = (pa + pb) * 0.5;

    // Try solving 3x3 linear system for optimal vertex position
    let m = DMat4::from_cols(
        DVec4::new(q[0], q[1], q[2], 0.0),
        DVec4::new(q[1], q[4], q[5], 0.0),
        DVec4::new(q[2], q[5], q[7], 0.0),
        DVec4::new(q[3], q[6], q[8], 1.0),
    );
    let det = m.determinant();
    if det.abs() > 1e-10 {
        let inv = m.inverse();
        let opt = inv * DVec4::new(0.0, 0.0, 0.0, 1.0);
        let opt_v = DVec3::new(opt.x, opt.y, opt.z);
        // Clamp against runaway singular placements
        let edge_len = (pb - pa).length().max(1e-6);
        if (opt_v - pm).length() <= edge_len * 1.5 {
            return (opt_v.as_vec3(), eval_q(&q, opt_v));
        }
    }

    // Fallback: best of endpoints or midpoint
    let ca = eval_q(&q, pa);
    let cb = eval_q(&q, pb);
    let cm = eval_q(&q, pm);
    if cm <= ca && cm <= cb {
        (pm.as_vec3(), cm)
    } else if ca <= cb {
        (pa.as_vec3(), ca)
    } else {
        (pb.as_vec3(), cb)
    }
}
