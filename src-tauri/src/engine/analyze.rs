use crate::engine::mesh::{edge_key, PolyMesh};
use glam::Vec3;
use rustc_hash::{FxHashMap, FxHashSet};
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::{BinaryHeap, VecDeque};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HeatmapPayload {
    pub vertex_colors: Vec<f32>,
    pub primary_lines: Vec<f32>,
    pub support_lines: Vec<f32>,
    pub primary_edge_count: usize,
    pub support_edge_count: usize,
    pub patch_count: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HeatmapBinaryHeader {
    pub col_len: usize,
    pub primary_len: usize,
    pub support_len: usize,
    pub primary_edge_count: usize,
    pub support_edge_count: usize,
    pub patch_count: usize,
}

impl HeatmapPayload {
    /// Packs heatmap colors and 3D loop line segments into a compact zero-JSON binary buffer.
    pub fn to_binary(&self) -> Vec<u8> {
        let header = HeatmapBinaryHeader {
            col_len: self.vertex_colors.len(),
            primary_len: self.primary_lines.len(),
            support_len: self.support_lines.len(),
            primary_edge_count: self.primary_edge_count,
            support_edge_count: self.support_edge_count,
            patch_count: self.patch_count,
        };
        let mut hbytes = serde_json::to_vec(&header).unwrap_or_default();
        while hbytes.len() % 4 != 0 {
            hbytes.push(b' ');
        }
        let total = self.vertex_colors.len() + self.primary_lines.len() + self.support_lines.len();
        let mut buf = Vec::with_capacity(4 + hbytes.len() + total * 4);
        buf.extend_from_slice(&(hbytes.len() as u32).to_le_bytes());
        buf.extend_from_slice(&hbytes);
        for &v in &self.vertex_colors {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &self.primary_lines {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &self.support_lines {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        buf
    }
}

/// Analyzes face normal angles to classify Flat / Steep / Pinched geometry and
/// thins pinched bands into a clean 1-edge-wide Pinch-Loop Skeleton.
pub fn compute_curvature_and_pinch_skeleton(
    mesh: &PolyMesh,
    pinch_angle_deg: f32,
    steep_angle_deg: f32,
    organic_sensitivity: f32,
) -> (FxHashSet<(u32, u32)>, Vec<f32>) {
    let n_verts = mesh.positions.len();
    if mesh.faces.is_empty() || n_verts == 0 {
        return (FxHashSet::default(), vec![0.0; n_verts]);
    }

    let face_normals = mesh.compute_face_normals();
    let edge_faces = mesh.build_edge_faces();

    let pinch_rad = pinch_angle_deg.to_radians();
    let steep_rad = steep_angle_deg.to_radians();
    let cos_flat = 3.0f32.to_radians().cos();

    let mut edge_angles: FxHashMap<(u32, u32), f32> =
        FxHashMap::with_capacity_and_hasher(edge_faces.len(), Default::default());
    let mut pinch_candidates: FxHashSet<(u32, u32)> = FxHashSet::default();
    let mut organic_candidates: Vec<(f32, (u32, u32))> = Vec::new();
    let mut vert_edges: Vec<Vec<(u32, u32)>> = vec![Vec::new(); n_verts];

    for (&ek, fs) in &edge_faces {
        vert_edges[ek.0 as usize].push(ek);
        vert_edges[ek.1 as usize].push(ek);
        let ang = if fs.len() == 2 {
            let dot = face_normals[fs[0]].dot(face_normals[fs[1]]).clamp(-1.0, 1.0);
            if dot >= cos_flat {
                0.0
            } else {
                dot.acos()
            }
        } else {
            0.0
        };
        edge_angles.insert(ek, ang);
        if ang >= pinch_rad {
            pinch_candidates.insert(ek);
        } else if ang >= steep_rad {
            organic_candidates.push((ang, ek));
        }
    }

    let norm_scale = (pinch_rad * 1.25).max(0.25);
    let mut vert_curv = vec![0.0f32; n_verts];
    for vi in 0..n_verts {
        let mut mx = 0.0f32;
        for &ek in &vert_edges[vi] {
            let a = edge_angles.get(&ek).copied().unwrap_or(0.0);
            if a > mx {
                mx = a;
            }
        }
        vert_curv[vi] = (mx / norm_scale).min(1.0);
    }

    // Organic ridge/valley peaks (non-maximum suppression)
    if !organic_candidates.is_empty() && organic_sensitivity > 0.0 {
        organic_candidates.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(Ordering::Equal));
        let frac = (organic_sensitivity * 0.35).min(0.35);
        let cutoff = ((organic_candidates.len() as f32) * frac).max(1.0) as usize;
        for &(ang, ek) in organic_candidates.iter().take(cutoff) {
            let mut higher = 0usize;
            for &le in &vert_edges[ek.0 as usize] {
                if le != ek && edge_angles.get(&le).copied().unwrap_or(0.0) > ang * 1.12 {
                    higher += 1;
                }
            }
            for &le in &vert_edges[ek.1 as usize] {
                if le != ek && edge_angles.get(&le).copied().unwrap_or(0.0) > ang * 1.12 {
                    higher += 1;
                }
            }
            if higher <= 2 {
                pinch_candidates.insert(ek);
            }
        }
    }

    // Skeletonize: prune isolated speckles & dead-end twigs
    let mut skeleton = pinch_candidates;
    for _ in 0..3 {
        let mut pruned = FxHashSet::with_capacity_and_hasher(skeleton.len(), Default::default());
        for &ek in &skeleton {
            let d0 = vert_edges[ek.0 as usize]
                .iter()
                .filter(|e| skeleton.contains(e))
                .count();
            let d1 = vert_edges[ek.1 as usize]
                .iter()
                .filter(|e| skeleton.contains(e))
                .count();
            let ang = edge_angles.get(&ek).copied().unwrap_or(0.0);
            if d0 >= 2 || d1 >= 2 || ang >= pinch_rad * 1.35 {
                pruned.insert(ek);
            }
        }
        skeleton = pruned;
    }

    (skeleton, vert_curv)
}

#[derive(Clone, Copy)]
struct HeapItem {
    dist: f32,
    vert: u32,
}
impl PartialEq for HeapItem {
    fn eq(&self, other: &Self) -> bool {
        self.dist == other.dist
    }
}
impl Eq for HeapItem {}
impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        other.dist.partial_cmp(&self.dist)
    }
}
impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        self.partial_cmp(other).unwrap_or(Ordering::Equal)
    }
}

/// Method 2 (Ribbon-First):
/// Multi-source Dijkstra geodesic distance outward from Pinch-Skeleton vertices
/// to locate concentric supporting ribbon loops hugging both sides of every pinch.
pub fn compute_ribbon_support_loops(
    mesh: &PolyMesh,
    pinch_edges: &FxHashSet<(u32, u32)>,
    ribbon_width_mult: f32,
) -> (FxHashSet<(u32, u32)>, Vec<f32>) {
    let n_verts = mesh.positions.len();
    if pinch_edges.is_empty() || n_verts == 0 {
        return (FxHashSet::default(), vec![f32::INFINITY; n_verts]);
    }

    let adj = mesh.build_vertex_neighbors();
    let ef = mesh.build_edge_faces();
    if ef.is_empty() {
        return (FxHashSet::default(), vec![f32::INFINITY; n_verts]);
    }

    let mut sum_len = 0.0f32;
    let mut cnt = 0usize;
    let step = (ef.len() / 2000).max(1);
    for (i, &(a, b)) in ef.keys().enumerate() {
        if i % step == 0 {
            sum_len += mesh.positions[a as usize].distance(mesh.positions[b as usize]);
            cnt += 1;
        }
    }
    let avg_len = (sum_len / cnt.max(1) as f32).max(1e-5);
    let target_d = (avg_len * ribbon_width_mult).max(1e-5);
    let max_d = target_d * 1.65;

    let mut dist = vec![f32::INFINITY; n_verts];
    let mut heap = BinaryHeap::new();
    for &(a, b) in pinch_edges {
        for v in [a, b] {
            if dist[v as usize] != 0.0 {
                dist[v as usize] = 0.0;
                heap.push(HeapItem { dist: 0.0, vert: v });
            }
        }
    }

    while let Some(HeapItem { dist: d, vert: vi }) = heap.pop() {
        if d > dist[vi as usize] || d > max_d {
            continue;
        }
        let vco = mesh.positions[vi as usize];
        for &ni in &adj[vi as usize] {
            let nd = d + vco.distance(mesh.positions[ni as usize]);
            if nd < dist[ni as usize] && nd <= max_d {
                dist[ni as usize] = nd;
                heap.push(HeapItem { dist: nd, vert: ni });
            }
        }
    }

    let band_lo = target_d * 0.72;
    let band_hi = target_d * 1.28;
    let max_diff = avg_len * 0.65;

    let mut support_edges: FxHashSet<(u32, u32)> = FxHashSet::default();
    let mut vert_edges: Vec<Vec<(u32, u32)>> = vec![Vec::new(); n_verts];
    for &ek in ef.keys() {
        if pinch_edges.contains(&ek) {
            continue;
        }
        let d0 = dist[ek.0 as usize];
        let d1 = dist[ek.1 as usize];
        if d0 >= band_lo && d0 <= band_hi && d1 >= band_lo && d1 <= band_hi && (d0 - d1).abs() < max_diff {
            support_edges.insert(ek);
            vert_edges[ek.0 as usize].push(ek);
            vert_edges[ek.1 as usize].push(ek);
        }
    }

    // Prune isolated specks
    for _ in 0..2 {
        let mut pruned = FxHashSet::with_capacity_and_hasher(support_edges.len(), Default::default());
        for &ek in &support_edges {
            let c0 = vert_edges[ek.0 as usize]
                .iter()
                .filter(|e| support_edges.contains(e))
                .count();
            let c1 = vert_edges[ek.1 as usize]
                .iter()
                .filter(|e| support_edges.contains(e))
                .count();
            if c0 >= 2 || c1 >= 2 {
                pruned.insert(ek);
            }
        }
        support_edges = pruned;
    }

    (support_edges, dist)
}

/// Method 3 (Normal-Cluster Patching — Artist Blockout Approach):
/// Flood-fills adjacent faces with similar normals into clean smooth/flat regions,
/// absorbs micro-patches, smooths jagged borders, and extracts patch-boundary loops.
pub fn compute_normal_cluster_patches(
    mesh: &PolyMesh,
    patch_angle_deg: f32,
) -> (FxHashSet<(u32, u32)>, Vec<i32>, usize) {
    let n_faces = mesh.faces.len();
    if n_faces == 0 {
        return (FxHashSet::default(), Vec::new(), 0);
    }

    let normals = mesh.compute_face_normals();
    let ef = mesh.build_edge_faces();

    // Build face adjacency list
    let mut f_adj: Vec<Vec<usize>> = vec![Vec::new(); n_faces];
    for fs in ef.values() {
        if fs.len() == 2 {
            f_adj[fs[0]].push(fs[1]);
            f_adj[fs[1]].push(fs[0]);
        }
    }

    // Seed flattest faces first
    let mut flatness = vec![1.0f32; n_faces];
    for fi in 0..n_faces {
        let n0 = normals[fi];
        let mut mn = 1.0f32;
        for &nf in &f_adj[fi] {
            let d = n0.dot(normals[nf]);
            if d < mn {
                mn = d;
            }
        }
        flatness[fi] = mn;
    }

    let mut seed_order: Vec<usize> = (0..n_faces).collect();
    seed_order.sort_by(|&a, &b| flatness[b].partial_cmp(&flatness[a]).unwrap_or(Ordering::Equal));

    let cos_thresh = patch_angle_deg.to_radians().cos();
    let mut region = vec![-1i32; n_faces];
    let mut region_sizes: Vec<usize> = Vec::new();
    let mut reg_id = 0i32;
    let mut queue = VecDeque::new();

    for seed in seed_order {
        if region[seed] != -1 {
            continue;
        }
        let mut sum_n = normals[seed];
        let mut cnt = 1usize;
        region[seed] = reg_id;
        queue.push_back(seed);

        while let Some(cur) = queue.pop_front() {
            let avg_n = sum_n.normalize_or_zero();
            for &nf in &f_adj[cur] {
                if region[nf] != -1 {
                    continue;
                }
                if normals[nf].dot(avg_n) >= cos_thresh {
                    region[nf] = reg_id;
                    sum_n += normals[nf];
                    cnt += 1;
                    queue.push_back(nf);
                }
            }
        }
        region_sizes.push(cnt);
        reg_id += 1;
    }

    // Absorb micro-patches (< 0.4% of mesh)
    let min_patch = ((n_faces as f32) * 0.004).max(6.0) as usize;
    let small_regs: FxHashSet<i32> = region_sizes
        .iter()
        .enumerate()
        .filter(|(_, &sz)| sz < min_patch)
        .map(|(r, _)| r as i32)
        .collect();

    if !small_regs.is_empty() && small_regs.len() < (reg_id as usize) {
        let mut small_faces: Vec<usize> = (0..n_faces)
            .filter(|&fi| small_regs.contains(&region[fi]))
            .collect();
        for _ in 0..3 {
            let mut next_small = Vec::new();
            let mut changed = false;
            for fi in small_faces {
                let r = region[fi];
                let mut counts: FxHashMap<i32, usize> = FxHashMap::default();
                for &nf in &f_adj[fi] {
                    let nr = region[nf];
                    if nr != r && !small_regs.contains(&nr) {
                        *counts.entry(nr).or_insert(0) += 1;
                    }
                }
                if let Some((&best_r, _)) = counts.iter().max_by_key(|(_, &c)| c) {
                    region[fi] = best_r;
                    changed = true;
                } else {
                    next_small.push(fi);
                }
            }
            small_faces = next_small;
            if !changed || small_faces.is_empty() {
                break;
            }
        }
    }

    // Smooth jagged patch borders (2 majority-vote passes on border faces only)
    let mut border_faces: FxHashSet<usize> = FxHashSet::default();
    for fs in ef.values() {
        if fs.len() == 2 && region[fs[0]] != region[fs[1]] {
            border_faces.insert(fs[0]);
            border_faces.insert(fs[1]);
        }
    }

    for _ in 0..2 {
        let mut updates = Vec::new();
        for &fi in &border_faces {
            let r = region[fi];
            let mut same = 0usize;
            let mut total = 0usize;
            let mut counts: FxHashMap<i32, usize> = FxHashMap::default();
            for &nf in &f_adj[fi] {
                let nr = region[nf];
                total += 1;
                if nr == r {
                    same += 1;
                } else {
                    *counts.entry(nr).or_insert(0) += 1;
                }
            }
            if total >= 3 && same <= 1 {
                if let Some((&best_r, &best_c)) = counts.iter().max_by_key(|(_, &c)| c) {
                    if best_c >= 2 {
                        updates.push((fi, best_r));
                    }
                }
            }
        }
        if updates.is_empty() {
            break;
        }
        let mut next_border = FxHashSet::default();
        for (fi, nr) in updates {
            region[fi] = nr;
            next_border.insert(fi);
            for &nf in &f_adj[fi] {
                next_border.insert(nf);
            }
        }
        border_faces = next_border;
    }

    let mut border_edges = FxHashSet::default();
    let mut active_regs = FxHashSet::default();
    for (&ek, fs) in &ef {
        if fs.len() == 2 {
            let r0 = region[fs[0]];
            let r1 = region[fs[1]];
            active_regs.insert(r0);
            active_regs.insert(r1);
            if r0 != r1 {
                border_edges.insert(ek);
            }
        }
    }

    (border_edges, region, active_regs.len())
}

/// Builds per-vertex heatmap colors + glowing 3D loop line segments for the Three.js viewport.
pub fn build_heatmap_preview(
    mesh: &PolyMesh,
    method: &str,
    pinch_angle: f32,
    steep_angle: f32,
    organic_sensitivity: f32,
    ribbon_width: f32,
    patch_angle: f32,
) -> HeatmapPayload {
    let v_normals = mesh.compute_vertex_normals();
    let eps = mesh.bbox_diag() * 0.0018;

    let edges_to_lines = |edges: &FxHashSet<(u32, u32)>| -> Vec<f32> {
        let mut out = Vec::with_capacity(edges.len() * 6);
        for &(a, b) in edges {
            let p0 = mesh.positions[a as usize] + v_normals[a as usize] * eps;
            let p1 = mesh.positions[b as usize] + v_normals[b as usize] * eps;
            out.extend_from_slice(&[p0.x, p0.y, p0.z, p1.x, p1.y, p1.z]);
        }
        out
    };

    if method == "normal_patch" {
        let (borders, regions, patch_count) = compute_normal_cluster_patches(mesh, patch_angle);
        // Map face patch colors to vertices (majority / first incident face)
        let mut v_reg = vec![0i32; mesh.positions.len()];
        for (fi, f) in mesh.faces.iter().enumerate() {
            let r = regions[fi];
            for &vi in f {
                v_reg[vi as usize] = r;
            }
        }
        let mut vertex_colors = Vec::with_capacity(mesh.positions.len() * 3);
        for &r in &v_reg {
            let h = ((r as f32) * 0.61803398875).fract().abs();
            let c = 0.82 * 0.55;
            let x = c * (1.0 - ((h * 6.0) % 2.0 - 1.0).abs());
            let m = 0.82 - c;
            let (r0, g0, b0) = match ((h * 6.0) as i32) % 6 {
                0 => (c, x, 0.0),
                1 => (x, c, 0.0),
                2 => (0.0, c, x),
                3 => (0.0, x, c),
                4 => (x, 0.0, c),
                _ => (c, 0.0, x),
            };
            vertex_colors.extend_from_slice(&[r0 + m, g0 + m, b0 + m]);
        }
        let primary_lines = edges_to_lines(&borders);
        return HeatmapPayload {
            vertex_colors,
            primary_lines,
            support_lines: Vec::new(),
            primary_edge_count: borders.len(),
            support_edge_count: 0,
            patch_count,
        };
    }

    let (pinch_edges, vert_curv) =
        compute_curvature_and_pinch_skeleton(mesh, pinch_angle, steep_angle, organic_sensitivity);
    let support_edges = if method == "ribbon_first" {
        compute_ribbon_support_loops(mesh, &pinch_edges, ribbon_width).0
    } else {
        FxHashSet::default()
    };

    // Blue (Flat) -> Yellow (Steep) -> Red (Pinched)
    let mut vertex_colors = Vec::with_capacity(mesh.positions.len() * 3);
    for &t in &vert_curv {
        let (r, g, b) = if t < 0.45 {
            let u = t / 0.45;
            (0.06 + 0.84 * u, 0.16 + 0.68 * u, 0.52 * (1.0 - u))
        } else {
            let u = (t - 0.45) / 0.55;
            (0.90 + 0.10 * u, 0.84 * (1.0 - u), 0.05)
        };
        vertex_colors.extend_from_slice(&[r, g, b]);
    }

    HeatmapPayload {
        vertex_colors,
        primary_lines: edges_to_lines(&pinch_edges),
        support_lines: edges_to_lines(&support_edges),
        primary_edge_count: pinch_edges.len(),
        support_edge_count: support_edges.len(),
        patch_count: 0,
    }
}

/// Helper to build ordered polylines from a set of edges (used for Ribbon-First pinning).
pub fn extract_edge_chains(mesh: &PolyMesh, edges: &FxHashSet<(u32, u32)>) -> Vec<Vec<Vec3>> {
    let mut vert_edges: FxHashMap<u32, Vec<(u32, u32)>> = FxHashMap::default();
    for &e in edges {
        vert_edges.entry(e.0).or_default().push(e);
        vert_edges.entry(e.1).or_default().push(e);
    }

    let mut remaining = edges.clone();
    let mut polylines = Vec::new();

    while let Some(&seed) = remaining.iter().next() {
        remaining.remove(&seed);
        let mut chain = vec![seed.0, seed.1];

        for _ in 0..2 {
            for _ in 0..500 {
                let cur = *chain.last().unwrap();
                let mut nxt_edge = None;
                if let Some(es) = vert_edges.get(&cur) {
                    for &e in es {
                        if remaining.contains(&e) {
                            nxt_edge = Some(e);
                            break;
                        }
                    }
                }
                if let Some(e) = nxt_edge {
                    remaining.remove(&e);
                    let nxt_v = if e.0 == cur { e.1 } else { e.0 };
                    chain.push(nxt_v);
                } else {
                    break;
                }
            }
            chain.reverse();
        }

        if chain.len() >= 3 {
            polylines.push(chain.into_iter().map(|vi| mesh.positions[vi as usize]).collect());
        }
    }

    polylines
}

/// Ensures edge key consistency when checking directed edges.
#[allow(dead_code)]
pub fn contains_undirected(set: &FxHashSet<(u32, u32)>, a: u32, b: u32) -> bool {
    set.contains(&edge_key(a, b))
}
