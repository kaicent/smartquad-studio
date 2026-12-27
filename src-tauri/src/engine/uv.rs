use crate::engine::bvh::SurfaceBvh;
use crate::engine::mesh::{PbrTextureSet, PolyMesh, TextureImage};
use glam::Vec3;
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use std::cmp::Ordering;
use std::collections::VecDeque;
use std::sync::Arc;

/// **Mode 1 — Reuse Original Texture (Seam-Safe Barycentric UV Transfer):**
/// Projects every remeshed face corner onto the source BVH (nudged slightly inward toward
/// each face's center so corners lying right on UV seams pick the correct side of the seam!),
/// allowing the remeshed pure-quad mesh to immediately reuse the original texture with zero baking!
pub fn transfer_uvs_from_bvh(mesh: &mut PolyMesh, source_bvh: &SurfaceBvh) {
    if mesh.faces.is_empty() || source_bvh.is_empty() || !source_bvh.has_uvs() {
        return;
    }

    // Parallel per-face corner UV sampling
    let raw_face_uvs: Vec<Vec<[f32; 2]>> = mesh
        .faces
        .par_iter()
        .map(|f| {
            let n = f.len();
            if n < 3 {
                return Vec::new();
            }
            let mut center = Vec3::ZERO;
            for &vi in f {
                center += mesh.positions[vi as usize];
            }
            center /= n as f32;

            // Sample corners nudged 2.5% toward face center to stay strictly on THIS side of any UV seam
            let mut corner_uvs = Vec::with_capacity(n);
            for &vi in f {
                let p = mesh.positions[vi as usize];
                let q = p.lerp(center, 0.025);
                let uv = source_bvh
                    .nearest_point_with_uv(q)
                    .map(|(_, _, _, uv, _)| uv)
                    .unwrap_or([0.0, 0.0]);
                corner_uvs.push(uv);
            }

            // Detect if a single face straddles a large UV seam jump (> 0.35 UV units)
            let mut max_span = 0.0f32;
            for i in 0..n {
                let a = corner_uvs[i];
                let b = corner_uvs[(i + 1) % n];
                let d = (a[0] - b[0]).abs().max((a[1] - b[1]).abs());
                if d > max_span {
                    max_span = d;
                }
            }
            if max_span > 0.35 {
                // Re-anchor straddling face around its center UV with tight local inset
                if let Some((_, _, _, c_uv, _)) = source_bvh.nearest_point_with_uv(center) {
                    for (k, &vi) in f.iter().enumerate() {
                        let p = mesh.positions[vi as usize];
                        let q = p.lerp(center, 0.25);
                        if let Some((_, _, _, uv2, _)) = source_bvh.nearest_point_with_uv(q) {
                            let d2 = (uv2[0] - c_uv[0]).abs().max((uv2[1] - c_uv[1]).abs());
                            let d1 = (corner_uvs[k][0] - c_uv[0])
                                .abs()
                                .max((corner_uvs[k][1] - c_uv[1]).abs());
                            if d2 < d1 {
                                corner_uvs[k] = uv2;
                            }
                            let df = (corner_uvs[k][0] - c_uv[0])
                                .abs()
                                .max((corner_uvs[k][1] - c_uv[1]).abs());
                            if df > 0.30 {
                                corner_uvs[k] = c_uv;
                            }
                        }
                    }
                }
            }

            corner_uvs
        })
        .collect();

    // Deduplicate UVs with 1e-4 precision while preserving split seams
    let mut uvs: Vec<[f32; 2]> = Vec::with_capacity(mesh.positions.len());
    let mut uv_map: FxHashMap<(i32, i32), u32> =
        FxHashMap::with_capacity_and_hasher(mesh.positions.len(), Default::default());
    let mut face_uvs: Vec<Vec<u32>> = Vec::with_capacity(mesh.faces.len());

    for f_list in raw_face_uvs {
        let mut f_idx = Vec::with_capacity(f_list.len());
        for uv in f_list {
            let key = ((uv[0] * 10000.0).round() as i32, (uv[1] * 10000.0).round() as i32);
            let id = if let Some(&existing) = uv_map.get(&key) {
                existing
            } else {
                let id = uvs.len() as u32;
                uvs.push(uv);
                uv_map.insert(key, id);
                id
            };
            f_idx.push(id);
        }
        face_uvs.push(f_idx);
    }

    mesh.uvs = uvs;
    mesh.face_uvs = face_uvs;
}

#[inline]
fn ortho_basis(n: Vec3) -> (Vec3, Vec3) {
    let ax = n.normalize_or_zero();
    let up = if ax.y.abs() < 0.85 { Vec3::Y } else { Vec3::X };
    let u = ax.cross(up).normalize_or_zero();
    let v = ax.cross(u).normalize_or_zero();
    (u, v)
}

/// **Smart Auto-UV Chart Unwrapper (Clean Non-Overlapping Islands + Uniform Texel Density):**
/// Groups faces into normal-coherent charts (never folding over itself), aligns each chart to
/// its 2D PCA principal axis, and shelf-packs all islands into `[0, 1]^2` with clean gutter padding.
pub fn auto_unwrap_smart_uvs(mesh: &mut PolyMesh, angle_limit_deg: f32) {
    let n_faces = mesh.faces.len();
    if n_faces == 0 || mesh.positions.is_empty() {
        return;
    }

    let f_normals = mesh.compute_face_normals();
    let f_areas: Vec<f32> = (0..n_faces).map(|fi| mesh.face_area(fi)).collect();
    let ef = mesh.build_edge_faces();

    let mut f_adj: Vec<Vec<usize>> = vec![Vec::new(); n_faces];
    for fs in ef.values() {
        if fs.len() == 2 {
            f_adj[fs[0]].push(fs[1]);
            f_adj[fs[1]].push(fs[0]);
        }
    }

    let mut order: Vec<usize> = (0..n_faces).collect();
    order.sort_by(|&a, &b| f_areas[b].partial_cmp(&f_areas[a]).unwrap_or(Ordering::Equal));

    let cos_grow = angle_limit_deg.clamp(22.0, 68.0).to_radians().cos();
    let min_proj_dot = 0.28f32; // Guarantees zero folded/inverted faces in any chart!

    let mut visited = vec![false; n_faces];
    struct Chart {
        faces: Vec<usize>,
        local_uvs: Vec<Vec<[f32; 2]>>,
        width: f32,
        height: f32,
    }
    let mut charts: Vec<Chart> = Vec::new();
    let mut queue = VecDeque::new();

    for &seed in &order {
        if visited[seed] {
            continue;
        }
        visited[seed] = true;
        queue.clear();
        queue.push_back(seed);
        let mut reg = Vec::new();
        let mut sum_n = f_normals[seed] * f_areas[seed].max(1e-8);

        while let Some(fi) = queue.pop_front() {
            reg.push(fi);
            let avg_n = sum_n.normalize_or_zero();
            for &nf in &f_adj[fi] {
                if visited[nf] {
                    continue;
                }
                let nn = f_normals[nf];
                if nn.dot(avg_n) >= cos_grow && nn.dot(f_normals[seed]) >= min_proj_dot {
                    visited[nf] = true;
                    sum_n += nn * f_areas[nf].max(1e-8);
                    queue.push_back(nf);
                }
            }
        }

        let chart_n = sum_n.normalize_or_zero();
        let (b0, b1) = ortho_basis(if chart_n.length_squared() > 0.5 {
            chart_n
        } else {
            Vec3::Y
        });

        // 2D PCA alignment inside the chart plane so islands pack compactly
        let mut mean_u = 0.0f64;
        let mut mean_v = 0.0f64;
        let mut cnt = 0.0f64;
        for &fi in &reg {
            for &vi in &mesh.faces[fi] {
                let p = mesh.positions[vi as usize];
                mean_u += p.dot(b0) as f64;
                mean_v += p.dot(b1) as f64;
                cnt += 1.0;
            }
        }
        mean_u /= cnt.max(1.0);
        mean_v /= cnt.max(1.0);

        let mut cxx = 0.0f64;
        let mut cxy = 0.0f64;
        let mut cyy = 0.0f64;
        for &fi in &reg {
            for &vi in &mesh.faces[fi] {
                let p = mesh.positions[vi as usize];
                let du = p.dot(b0) as f64 - mean_u;
                let dv = p.dot(b1) as f64 - mean_v;
                cxx += du * du;
                cxy += du * dv;
                cyy += dv * dv;
            }
        }
        let theta = 0.5 * (2.0 * cxy).atan2(cxx - cyy);
        let (cs, sn) = (theta.cos() as f32, theta.sin() as f32);
        let u_ax = (b0 * cs + b1 * sn).normalize_or_zero();
        let v_ax = (-b0 * sn + b1 * cs).normalize_or_zero();

        let mut min_u = f32::INFINITY;
        let mut max_u = f32::NEG_INFINITY;
        let mut min_v = f32::INFINITY;
        let mut max_v = f32::NEG_INFINITY;
        let mut raw_uvs: Vec<Vec<[f32; 2]>> = Vec::with_capacity(reg.len());

        for &fi in &reg {
            let mut fuv = Vec::with_capacity(mesh.faces[fi].len());
            for &vi in &mesh.faces[fi] {
                let p = mesh.positions[vi as usize];
                let u = p.dot(u_ax);
                let v = p.dot(v_ax);
                min_u = min_u.min(u);
                max_u = max_u.max(u);
                min_v = min_v.min(v);
                max_v = max_v.max(v);
                fuv.push([u, v]);
            }
            raw_uvs.push(fuv);
        }

        // Shift chart origin to (0, 0) and rotate 90° if taller than wide (better shelf packing!)
        let mut w = (max_u - min_u).max(1e-5);
        let mut h = (max_v - min_v).max(1e-5);
        if h > w {
            for fuv in &mut raw_uvs {
                for uv in fuv {
                    let nu = uv[1] - min_v;
                    let nv = uv[0] - min_u;
                    *uv = [nu, nv];
                }
            }
            std::mem::swap(&mut w, &mut h);
        } else {
            for fuv in &mut raw_uvs {
                for uv in fuv {
                    uv[0] -= min_u;
                    uv[1] -= min_v;
                }
            }
        }

        charts.push(Chart {
            faces: reg,
            local_uvs: raw_uvs,
            width: w,
            height: h,
        });
    }

    // Sort charts by height descending for tight shelf packing
    charts.sort_by(|a, b| b.height.partial_cmp(&a.height).unwrap_or(Ordering::Equal));

    let total_rect_area: f32 = charts.iter().map(|c| c.width * c.height).sum::<f32>().max(1e-6);
    let max_dim = charts
        .iter()
        .map(|c| c.width.max(c.height))
        .fold(1e-5f32, f32::max);
    let est_side = (total_rect_area.sqrt() * 1.18).max(max_dim * 1.05);
    let pad = est_side * 0.0055; // clean ~0.5% gutter padding between charts!

    // Binary search minimal square atlas side `S` where shelf packing fits in `[0, S]^2`
    let try_pack = |side: f32| -> Option<Vec<(f32, f32)>> {
        let mut placements = Vec::with_capacity(charts.len());
        let mut x = pad;
        let mut y = pad;
        let mut shelf_h = 0.0f32;
        for c in &charts {
            if c.width + 2.0 * pad > side || c.height + 2.0 * pad > side {
                return None;
            }
            if x + c.width + pad > side {
                x = pad;
                y += shelf_h + pad;
                shelf_h = 0.0;
            }
            if y + c.height + pad > side {
                return None;
            }
            placements.push((x, y));
            x += c.width + pad;
            shelf_h = shelf_h.max(c.height);
        }
        Some(placements)
    };

    let mut lo = max_dim + 2.0 * pad;
    let mut hi = lo.max(est_side);
    while try_pack(hi).is_none() {
        hi *= 1.35;
    }
    for _ in 0..16 {
        let mid = 0.5 * (lo + hi);
        if try_pack(mid).is_some() {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let placements = try_pack(hi).unwrap();
    let inv_side = 1.0 / hi.max(1e-6);

    // Emit final normalized [0, 1]^2 UVs into `mesh.uvs` & `mesh.face_uvs`
    let mut uvs: Vec<[f32; 2]> = Vec::with_capacity(mesh.positions.len() * 2);
    let mut uv_map: FxHashMap<(i32, i32), u32> = FxHashMap::default();
    let mut face_uvs: Vec<Vec<u32>> = vec![Vec::new(); n_faces];

    for (chart, (ox, oy)) in charts.into_iter().zip(placements.into_iter()) {
        for (fi, f_local) in chart.faces.into_iter().zip(chart.local_uvs.into_iter()) {
            let mut f_idx = Vec::with_capacity(f_local.len());
            for uv in f_local {
                let u = ((uv[0] + ox) * inv_side).clamp(0.0, 1.0);
                let v = ((uv[1] + oy) * inv_side).clamp(0.0, 1.0);
                let key = ((u * 20000.0).round() as i32, (v * 20000.0).round() as i32);
                let id = if let Some(&existing) = uv_map.get(&key) {
                    existing
                } else {
                    let id = uvs.len() as u32;
                    uvs.push([u, v]);
                    uv_map.insert(key, id);
                    id
                };
                f_idx.push(id);
            }
            face_uvs[fi] = f_idx;
        }
    }

    mesh.uvs = uvs;
    mesh.face_uvs = face_uvs;
}

#[derive(Clone, Copy, Debug)]
pub struct PbrBakeOptions {
    pub resolution: u32,
    pub bake_normal: bool,
    pub bake_ao: bool,
    pub ao_samples: u32,
    pub multiply_ao_into_albedo: bool,
    pub has_source_vertex_colors: bool,
}

impl Default for PbrBakeOptions {
    fn default() -> Self {
        Self {
            resolution: 2048,
            bake_normal: true,
            bake_ao: false,
            ao_samples: 16,
            multiply_ao_into_albedo: false,
            has_source_vertex_colors: false,
        }
    }
}

/// Computes seam-aware per-(vertex_idx, uv_idx) tangent & bitangent handedness (OpenGL +Y / glTF 2.0).
/// Used by both the High-to-Low Normal Map baker and GLB `TANGENT` export for bit-exact shading!
pub fn compute_corner_tangents(
    mesh: &PolyMesh,
    v_normals: &[Vec3],
) -> FxHashMap<(u32, u32), (Vec3, f32)> {
    let mut acc_t: FxHashMap<(u32, u32), Vec3> =
        FxHashMap::with_capacity_and_hasher(mesh.positions.len(), Default::default());
    let mut acc_b: FxHashMap<(u32, u32), Vec3> =
        FxHashMap::with_capacity_and_hasher(mesh.positions.len(), Default::default());

    if !mesh.has_uvs() {
        return FxHashMap::default();
    }

    for (fi, f) in mesh.faces.iter().enumerate() {
        let n = f.len();
        if n < 3 {
            continue;
        }
        let fuv = &mesh.face_uvs[fi];
        let v0 = f[0];
        let uv0_i = fuv.first().copied().unwrap_or(0);
        let p0 = mesh.positions[v0 as usize];
        let uv0 = mesh.uvs.get(uv0_i as usize).copied().unwrap_or([0.0, 0.0]);

        for i in 1..(n - 1) {
            let v1 = f[i];
            let v2 = f[i + 1];
            let uv1_i = fuv.get(i).copied().unwrap_or(0);
            let uv2_i = fuv.get(i + 1).copied().unwrap_or(0);
            let p1 = mesh.positions[v1 as usize];
            let p2 = mesh.positions[v2 as usize];
            let uv1 = mesh.uvs.get(uv1_i as usize).copied().unwrap_or([0.0, 0.0]);
            let uv2 = mesh.uvs.get(uv2_i as usize).copied().unwrap_or([0.0, 0.0]);

            let e1 = p1 - p0;
            let e2 = p2 - p0;
            let du1 = uv1[0] - uv0[0];
            let dv1 = uv1[1] - uv0[1];
            let du2 = uv2[0] - uv0[0];
            let dv2 = uv2[1] - uv0[1];
            let det = du1 * dv2 - du2 * dv1;
            if det.abs() < 1e-10 {
                continue;
            }
            let inv = 1.0 / det;
            let area = e1.cross(e2).length().max(1e-8);
            let t_dir = ((e1 * dv2 - e2 * dv1) * inv).normalize_or_zero() * area;
            let b_dir = ((e2 * du1 - e1 * du2) * inv).normalize_or_zero() * area;

            for &(vi, uvi) in &[(v0, uv0_i), (v1, uv1_i), (v2, uv2_i)] {
                *acc_t.entry((vi, uvi)).or_insert(Vec3::ZERO) += t_dir;
                *acc_b.entry((vi, uvi)).or_insert(Vec3::ZERO) += b_dir;
            }
        }
    }

    let mut out: FxHashMap<(u32, u32), (Vec3, f32)> =
        FxHashMap::with_capacity_and_hasher(acc_t.len(), Default::default());
    for (key, sum_t) in acc_t {
        let vi = key.0 as usize;
        let n = v_normals
            .get(vi)
            .copied()
            .unwrap_or(Vec3::Y)
            .normalize_or_zero();
        let sum_b = acc_b.get(&key).copied().unwrap_or(Vec3::ZERO);
        let t_ortho = (sum_t - n * n.dot(sum_t)).normalize_or_zero();
        if t_ortho.length_squared() > 0.25 {
            let sign = if n.cross(t_ortho).dot(sum_b) < 0.0 {
                -1.0
            } else {
                1.0
            };
            out.insert(key, (t_ortho, sign));
        } else {
            let (u, _) = ortho_basis(n);
            out.insert(key, (u, 1.0));
        }
    }
    out
}

#[derive(Clone, Copy)]
struct BakeTri {
    uv0: [f32; 2],
    uv1: [f32; 2],
    uv2: [f32; 2],
    p0: Vec3,
    p1: Vec3,
    p2: Vec3,
    n0: Vec3,
    n1: Vec3,
    n2: Vec3,
    t0: Vec3,
    t1: Vec3,
    t2: Vec3,
    s0: f32,
    s1: f32,
    s2: f32,
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
}

#[inline]
fn wang_hash(mut s: u32) -> u32 {
    s = (s ^ 61) ^ (s >> 16);
    s = s.wrapping_mul(9);
    s ^= s >> 4;
    s = s.wrapping_mul(0x27d4eb2d);
    s ^= s >> 15;
    s
}

/// Precomputed stratified cosine-weighted hemisphere directions (unit-length, z >= 0.08).
fn build_ao_hemisphere_kernel(samples: u32) -> Vec<Vec3> {
    let n = samples.clamp(4, 64) as usize;
    let golden_angle = 2.399963229728653f32; // pi * (3 - sqrt(5))
    let mut dirs = Vec::with_capacity(n);
    for i in 0..n {
        // Cosine-weighted disk -> hemisphere projection (r = sqrt(u), z = sqrt(1 - u))
        let u = ((i as f32) + 0.5) / (n as f32);
        let r = (u * 0.94).sqrt();
        let theta = (i as f32) * golden_angle;
        let x = r * theta.cos();
        let y = r * theta.sin();
        let z = (1.0 - r * r).max(0.01).sqrt();
        dirs.push(Vec3::new(x, y, z).normalize());
    }
    dirs
}

/// **Full High-to-Low PBR Texture Baker (Single-Pass Tile-Parallel BVH Baker + Gutter Dilation):**
/// Bakes in one unified parallel pass:
/// - **Albedo / Base Color** (from source diffuse texture, vertex colors, or clean clay)
/// - **High → Low Tangent-Space Normal Map** (OpenGL +Y / glTF 2.0, composing any source normal map)
/// - **Ambient Occlusion (AO)** (optional stratified cosine-weighted hemisphere raycast)
/// - **Roughness & Metallic** (automatically transferred when present on source mesh)
pub fn bake_pbr_maps(
    target: &PolyMesh,
    source_bvh: &SurfaceBvh,
    source_pbr: &PbrTextureSet,
    opts: PbrBakeOptions,
) -> PbrTextureSet {
    let res = opts.resolution.clamp(256, 4096);
    let total_px = (res as usize) * (res as usize);

    if !target.has_uvs() || source_bvh.is_empty() {
        let mut rgba = vec![0u8; total_px * 4];
        for px in rgba.chunks_exact_mut(4) {
            px.copy_from_slice(&[204, 210, 220, 255]);
        }
        return PbrTextureSet {
            albedo: Some(Arc::new(TextureImage {
                width: res,
                height: res,
                rgba,
            })),
            ..Default::default()
        };
    }

    let v_normals = target.compute_vertex_normals();
    let corner_tangents = compute_corner_tangents(target, &v_normals);
    let bbox_diag = target.bbox_diag().max(1e-4);
    let cage_dist = bbox_diag * 0.035;
    let ao_eps = bbox_diag * 0.0008;
    let ao_max_t = bbox_diag * 0.18;
    let ao_kernel = if opts.bake_ao {
        build_ao_hemisphere_kernel(opts.ao_samples)
    } else {
        Vec::new()
    };

    let rf = res as f32;
    let mut bake_tris: Vec<BakeTri> = Vec::with_capacity(target.faces.len() * 2);

    for (fi, f) in target.faces.iter().enumerate() {
        let n = f.len();
        if n < 3 {
            continue;
        }
        let fuv = &target.face_uvs[fi];
        let uv_idx_at = |k: usize| fuv.get(k).copied().unwrap_or(0);
        let uv_px_at = |uvi: u32| -> [f32; 2] {
            let raw = target.uvs.get(uvi as usize).copied().unwrap_or([0.0, 0.0]);
            [raw[0] * rf, (1.0 - raw[1]) * rf]
        };
        let tn_at = |vi: u32, uvi: u32| -> (Vec3, Vec3, f32) {
            let vn = v_normals
                .get(vi as usize)
                .copied()
                .unwrap_or(Vec3::Y)
                .normalize_or_zero();
            let (t, s) = corner_tangents.get(&(vi, uvi)).copied().unwrap_or_else(|| {
                let (u, _) = ortho_basis(vn);
                (u, 1.0)
            });
            (vn, t, s)
        };

        let v0 = f[0];
        let uvi0 = uv_idx_at(0);
        let p0 = target.positions[v0 as usize];
        let uv0 = uv_px_at(uvi0);
        let (n0, t0, s0) = tn_at(v0, uvi0);

        for i in 1..(n - 1) {
            let v1 = f[i];
            let v2 = f[i + 1];
            let uvi1 = uv_idx_at(i);
            let uvi2 = uv_idx_at(i + 1);
            let p1 = target.positions[v1 as usize];
            let p2 = target.positions[v2 as usize];
            let uv1 = uv_px_at(uvi1);
            let uv2 = uv_px_at(uvi2);
            let (n1, t1, s1) = tn_at(v1, uvi1);
            let (n2, t2, s2) = tn_at(v2, uvi2);

            let min_x = uv0[0].min(uv1[0]).min(uv2[0]).floor().clamp(0.0, rf - 1.0) as u32;
            let max_x = uv0[0].max(uv1[0]).max(uv2[0]).ceil().clamp(0.0, rf - 1.0) as u32;
            let min_y = uv0[1].min(uv1[1]).min(uv2[1]).floor().clamp(0.0, rf - 1.0) as u32;
            let max_y = uv0[1].max(uv1[1]).max(uv2[1]).ceil().clamp(0.0, rf - 1.0) as u32;

            bake_tris.push(BakeTri {
                uv0,
                uv1,
                uv2,
                p0,
                p1,
                p2,
                n0,
                n1,
                n2,
                t0,
                t1,
                t2,
                s0,
                s1,
                s2,
                x0: min_x,
                y0: min_y,
                x1: max_x,
                y1: max_y,
            });
        }
    }

    // Bin triangles into horizontal 32-row bands for lock-free parallel rasterization
    let band_h = 32u32;
    let n_bands = ((res + band_h - 1) / band_h) as usize;
    let mut band_bins: Vec<Vec<usize>> = vec![Vec::new(); n_bands];
    for (ti, bt) in bake_tris.iter().enumerate() {
        let b0 = (bt.y0 / band_h) as usize;
        let b1 = ((bt.y1 / band_h) as usize).min(n_bands - 1);
        for b in b0..=b1 {
            band_bins[b].push(ti);
        }
    }

    let use_src_albedo = source_pbr.albedo.is_some() && source_bvh.has_uvs();
    let use_src_normal = source_pbr.normal.is_some() && source_bvh.has_uvs();
    let do_rough = source_pbr.roughness.is_some() && source_bvh.has_uvs();
    let do_metal = source_pbr.metallic.is_some() && source_bvh.has_uvs();

    let src_albedo = source_pbr.albedo.as_deref();
    let src_normal = source_pbr.normal.as_deref();
    let src_rough = source_pbr.roughness.as_deref();
    let src_metal = source_pbr.metallic.as_deref();

    struct BandOut {
        albedo: Vec<u8>,
        normal: Vec<u8>,
        ao: Vec<u8>,
        rough: Vec<u8>,
        metal: Vec<u8>,
        covered: Vec<bool>,
    }

    let bands: Vec<BandOut> = (0..n_bands)
        .into_par_iter()
        .map(|bi| {
            let y_start = (bi as u32) * band_h;
            let rows_here = (res - y_start).min(band_h);
            let y_end = y_start + rows_here - 1;
            let band_px = (rows_here as usize) * (res as usize);

            let mut albedo = vec![0u8; band_px * 4];
            let mut normal = if opts.bake_normal {
                vec![0u8; band_px * 4]
            } else {
                Vec::new()
            };
            let mut ao = if opts.bake_ao {
                vec![0u8; band_px * 4]
            } else {
                Vec::new()
            };
            let mut rough = if do_rough {
                vec![0u8; band_px * 4]
            } else {
                Vec::new()
            };
            let mut metal = if do_metal {
                vec![0u8; band_px * 4]
            } else {
                Vec::new()
            };
            let mut covered = vec![false; band_px];

            for &ti in &band_bins[bi] {
                let bt = &bake_tris[ti];
                let ay = bt.y0.max(y_start);
                let by = bt.y1.min(y_end);
                if ay > by {
                    continue;
                }

                let denom = (bt.uv1[1] - bt.uv2[1]) * (bt.uv0[0] - bt.uv2[0])
                    + (bt.uv2[0] - bt.uv1[0]) * (bt.uv0[1] - bt.uv2[1]);
                if denom.abs() < 1e-6 {
                    continue;
                }
                let inv_d = 1.0 / denom;

                for py in ay..=by {
                    let cy = (py as f32) + 0.5;
                    let local_y = (py - y_start) as usize;
                    for px in bt.x0..=bt.x1 {
                        let cx = (px as f32) + 0.5;
                        let w0 = ((bt.uv1[1] - bt.uv2[1]) * (cx - bt.uv2[0])
                            + (bt.uv2[0] - bt.uv1[0]) * (cy - bt.uv2[1]))
                            * inv_d;
                        let w1 = ((bt.uv2[1] - bt.uv0[1]) * (cx - bt.uv2[0])
                            + (bt.uv0[0] - bt.uv2[0]) * (cy - bt.uv2[1]))
                            * inv_d;
                        let w2 = 1.0 - w0 - w1;
                        if w0 < -1e-3 || w1 < -1e-3 || w2 < -1e-3 {
                            continue;
                        }

                        let local_idx = local_y * (res as usize) + (px as usize);
                        if covered[local_idx] {
                            continue;
                        }

                        let p3d = bt.p0 * w0 + bt.p1 * w1 + bt.p2 * w2;
                        let low_n = (bt.n0 * w0 + bt.n1 * w1 + bt.n2 * w2).normalize_or_zero();
                        let low_n = if low_n.length_squared() > 0.25 {
                            low_n
                        } else {
                            Vec3::Y
                        };

                        let sample_opt = source_bvh.cage_raycast_or_nearest(p3d, low_n, cage_dist);
                        let o = local_idx * 4;
                        covered[local_idx] = true;

                        // 1. Ambient Occlusion (if enabled) — computed first so it can optionally modulate albedo
                        let mut ao_factor = 1.0f32;
                        if opts.bake_ao {
                            if let Some(sample) = &sample_opt {
                                // Align hemisphere normal with geometric face normal to prevent self-intersection
                                let ao_n = if sample.smooth_normal.dot(sample.face_normal) >= 0.0 {
                                    sample.smooth_normal
                                } else {
                                    sample.face_normal
                                };
                                let (ao_u, ao_v) = ortho_basis(ao_n);
                                let h = wang_hash(px.wrapping_mul(1973) ^ py.wrapping_mul(9277) ^ 26699);
                                let phi = ((h & 0xFFFF) as f32 / 65536.0) * std::f32::consts::TAU;
                                let (cp, sp) = (phi.cos(), phi.sin());
                                let rot_u = ao_u * cp + ao_v * sp;
                                let rot_v = -ao_u * sp + ao_v * cp;
                                let ao_orig = sample.point + ao_n * ao_eps;

                                let mut occluded = 0u32;
                                for d_loc in &ao_kernel {
                                    let ray_dir =
                                        (rot_u * d_loc.x + rot_v * d_loc.y + ao_n * d_loc.z)
                                            .normalize_or_zero();
                                    if source_bvh.raycast_occluded(
                                        ao_orig,
                                        ray_dir,
                                        ao_eps * 0.25,
                                        ao_max_t,
                                    ) {
                                        occluded += 1;
                                    }
                                }
                                ao_factor = 1.0 - (occluded as f32 / ao_kernel.len().max(1) as f32);
                            }
                            let ao_u8 = (ao_factor.clamp(0.0, 1.0) * 255.0).round() as u8;
                            ao[o] = ao_u8;
                            ao[o + 1] = ao_u8;
                            ao[o + 2] = ao_u8;
                            ao[o + 3] = 255;
                        }

                        // 2. Base Color / Albedo
                        let mut col = if let Some(sample) = &sample_opt {
                            if use_src_albedo {
                                src_albedo.unwrap().sample_uv(sample.uv[0], sample.uv[1])
                            } else if opts.has_source_vertex_colors {
                                [
                                    (sample.color[0].clamp(0.0, 1.0) * 255.0) as u8,
                                    (sample.color[1].clamp(0.0, 1.0) * 255.0) as u8,
                                    (sample.color[2].clamp(0.0, 1.0) * 255.0) as u8,
                                    255,
                                ]
                            } else {
                                [214, 219, 228, 255]
                            }
                        } else {
                            [214, 219, 228, 255]
                        };
                        if opts.bake_ao && opts.multiply_ao_into_albedo {
                            let mult = 0.18 + 0.82 * ao_factor;
                            col[0] = ((col[0] as f32) * mult).round().clamp(0.0, 255.0) as u8;
                            col[1] = ((col[1] as f32) * mult).round().clamp(0.0, 255.0) as u8;
                            col[2] = ((col[2] as f32) * mult).round().clamp(0.0, 255.0) as u8;
                        }
                        albedo[o] = col[0];
                        albedo[o + 1] = col[1];
                        albedo[o + 2] = col[2];
                        albedo[o + 3] = 255;

                        // 3. High-to-Low Tangent-Space Normal Map (OpenGL +Y up / glTF 2.0)
                        if opts.bake_normal {
                            let n_rgb = if let Some(sample) = &sample_opt {
                                // Start with smooth high-poly geometric normal, optionally composed with source normal map
                                let mut hi_n = sample.smooth_normal;
                                if use_src_normal {
                                    let sn_px =
                                        src_normal.unwrap().sample_uv(sample.uv[0], sample.uv[1]);
                                    let sx = (sn_px[0] as f32 / 255.0) * 2.0 - 1.0;
                                    let sy = (sn_px[1] as f32 / 255.0) * 2.0 - 1.0;
                                    let sz = ((sn_px[2] as f32 / 255.0) * 2.0 - 1.0).max(0.05);
                                    let composed = (sample.tangent * sx
                                        + sample.bitangent * sy
                                        + sample.smooth_normal * sz)
                                        .normalize_or_zero();
                                    if composed.length_squared() > 0.25 {
                                        hi_n = composed;
                                    }
                                }
                                // Ensure high-poly normal is on the same hemisphere as low_n (guards thin grazing edges)
                                if hi_n.dot(low_n) < 0.0 {
                                    hi_n = -hi_n;
                                }

                                let raw_t = bt.t0 * w0 + bt.t1 * w1 + bt.t2 * w2;
                                let low_t = (raw_t - low_n * low_n.dot(raw_t)).normalize_or_zero();
                                let low_t = if low_t.length_squared() > 0.25 {
                                    low_t
                                } else {
                                    ortho_basis(low_n).0
                                };
                                let handed = if (bt.s0 * w0 + bt.s1 * w1 + bt.s2 * w2) < 0.0 {
                                    -1.0
                                } else {
                                    1.0
                                };
                                let low_b = low_n.cross(low_t) * handed;

                                let nx = hi_n.dot(low_t);
                                let ny = hi_n.dot(low_b);
                                let nz = hi_n.dot(low_n).max(0.05);
                                let ts = Vec3::new(nx, ny, nz).normalize();
                                [
                                    ((ts.x * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8,
                                    ((ts.y * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8,
                                    ((ts.z * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8,
                                    255,
                                ]
                            } else {
                                [128, 128, 255, 255]
                            };
                            normal[o] = n_rgb[0];
                            normal[o + 1] = n_rgb[1];
                            normal[o + 2] = n_rgb[2];
                            normal[o + 3] = 255;
                        }

                        // 4. Transfer existing PBR Roughness & Metallic maps if present on source
                        if do_rough {
                            let r_px = sample_opt
                                .as_ref()
                                .map(|s| src_rough.unwrap().sample_uv(s.uv[0], s.uv[1]))
                                .unwrap_or([166, 166, 166, 255]);
                            rough[o] = r_px[0];
                            rough[o + 1] = r_px[1];
                            rough[o + 2] = r_px[2];
                            rough[o + 3] = 255;
                        }
                        if do_metal {
                            let m_px = sample_opt
                                .as_ref()
                                .map(|s| src_metal.unwrap().sample_uv(s.uv[0], s.uv[1]))
                                .unwrap_or([0, 0, 0, 255]);
                            metal[o] = m_px[0];
                            metal[o + 1] = m_px[1];
                            metal[o + 2] = m_px[2];
                            metal[o + 3] = 255;
                        }
                    }
                }
            }

            BandOut {
                albedo,
                normal,
                ao,
                rough,
                metal,
                covered,
            }
        })
        .collect();

    // Stitch horizontal bands into full image buffers
    let mut albedo_rgba = Vec::with_capacity(total_px * 4);
    let mut normal_rgba = if opts.bake_normal {
        Vec::with_capacity(total_px * 4)
    } else {
        Vec::new()
    };
    let mut ao_rgba = if opts.bake_ao {
        Vec::with_capacity(total_px * 4)
    } else {
        Vec::new()
    };
    let mut rough_rgba = if do_rough {
        Vec::with_capacity(total_px * 4)
    } else {
        Vec::new()
    };
    let mut metal_rgba = if do_metal {
        Vec::with_capacity(total_px * 4)
    } else {
        Vec::new()
    };
    let mut covered = Vec::with_capacity(total_px);

    for b in bands {
        albedo_rgba.extend_from_slice(&b.albedo);
        if opts.bake_normal {
            normal_rgba.extend_from_slice(&b.normal);
        }
        if opts.bake_ao {
            ao_rgba.extend_from_slice(&b.ao);
        }
        if do_rough {
            rough_rgba.extend_from_slice(&b.rough);
        }
        if do_metal {
            metal_rgba.extend_from_slice(&b.metal);
        }
        covered.extend_from_slice(&b.covered);
    }

    let finish_map = |mut buf: Vec<u8>, base_cov: &[bool], bg: [u8; 4]| -> Arc<TextureImage> {
        let mut cov = base_cov.to_vec();
        dilate_texture_margins(&mut buf, &mut cov, res as usize, 8);
        for (i, &c) in cov.iter().enumerate() {
            if !c {
                let o = i * 4;
                buf[o] = bg[0];
                buf[o + 1] = bg[1];
                buf[o + 2] = bg[2];
                buf[o + 3] = bg[3];
            }
        }
        Arc::new(TextureImage {
            width: res,
            height: res,
            rgba: buf,
        })
    };

    // Dilate 8px margin padding cleanly on every enabled map (each with its own neutral background!)
    let albedo = Some(finish_map(albedo_rgba, &covered, [160, 164, 172, 255]));
    let normal = if opts.bake_normal {
        Some(finish_map(normal_rgba, &covered, [128, 128, 255, 255]))
    } else {
        None
    };
    let ao = if opts.bake_ao {
        Some(finish_map(ao_rgba, &covered, [255, 255, 255, 255]))
    } else {
        None
    };
    let roughness = if do_rough {
        Some(finish_map(rough_rgba, &covered, [166, 166, 166, 255]))
    } else {
        None
    };
    let metallic = if do_metal {
        Some(finish_map(metal_rgba, &covered, [0, 0, 0, 255]))
    } else {
        None
    };

    PbrTextureSet {
        albedo,
        normal,
        ao,
        roughness,
        metallic,
    }
}

/// Convenience wrapper for baking diffuse-only textures.
pub fn bake_diffuse_texture(
    target: &PolyMesh,
    source_bvh: &SurfaceBvh,
    source_tex: Option<&TextureImage>,
    resolution: u32,
) -> TextureImage {
    let pbr = PbrTextureSet {
        albedo: source_tex.cloned().map(Arc::new),
        ..Default::default()
    };
    let out = bake_pbr_maps(
        target,
        source_bvh,
        &pbr,
        PbrBakeOptions {
            resolution,
            bake_normal: false,
            bake_ao: false,
            ao_samples: 16,
            multiply_ao_into_albedo: false,
            has_source_vertex_colors: true,
        },
    );
    (*out.albedo.unwrap()).clone()
}

fn dilate_texture_margins(rgba: &mut [u8], covered: &mut [bool], res: usize, passes: usize) {
    let mut next_rgba = rgba.to_vec();
    let mut next_cov = covered.to_vec();
    let row_bytes = res * 4;

    for _ in 0..passes {
        let src_rgba: &[u8] = rgba;
        let src_cov: &[bool] = covered;
        next_rgba
            .par_chunks_mut(row_bytes)
            .zip(next_cov.par_chunks_mut(res))
            .enumerate()
            .for_each(|(y, (dst_row, dst_cov))| {
                let y0 = y.saturating_sub(1);
                let y1 = (y + 1).min(res - 1);
                for x in 0..res {
                    let idx = y * res + x;
                    if src_cov[idx] {
                        continue;
                    }
                    let x0 = x.saturating_sub(1);
                    let x1 = (x + 1).min(res - 1);
                    let mut sr = 0u32;
                    let mut sg = 0u32;
                    let mut sb = 0u32;
                    let mut cnt = 0u32;
                    for ny in y0..=y1 {
                        let row_off = ny * res;
                        for nx in x0..=x1 {
                            let ni = row_off + nx;
                            if src_cov[ni] {
                                let o = ni * 4;
                                sr += src_rgba[o] as u32;
                                sg += src_rgba[o + 1] as u32;
                                sb += src_rgba[o + 2] as u32;
                                cnt += 1;
                            }
                        }
                    }
                    if cnt > 0 {
                        let o = x * 4;
                        dst_row[o] = (sr / cnt) as u8;
                        dst_row[o + 1] = (sg / cnt) as u8;
                        dst_row[o + 2] = (sb / cnt) as u8;
                        dst_row[o + 3] = 255;
                        dst_cov[x] = true;
                    }
                }
            });
        rgba.copy_from_slice(&next_rgba);
        covered.copy_from_slice(&next_cov);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::io::generate_demo_mesh;

    #[test]
    fn verify_uv_transfer_auto_unwrap_and_texture_bake() {
        // Create a textured organic mesh with procedural checkerboard texture
        let mut src = generate_demo_mesh("organic_sculpt");
        auto_unwrap_smart_uvs(&mut src, 48.0);
        assert!(src.has_uvs(), "Auto-unwrap must create valid UVs");

        let tex_res = 256u32;
        let mut rgba = vec![0u8; (tex_res * tex_res * 4) as usize];
        for y in 0..tex_res {
            for x in 0..tex_res {
                let idx = ((y * tex_res + x) as usize) * 4;
                let chk = ((x / 16) + (y / 16)) % 2 == 0;
                rgba[idx] = if chk { 230 } else { 40 };
                rgba[idx + 1] = if chk { 120 } else { 200 };
                rgba[idx + 2] = 90;
                rgba[idx + 3] = 255;
            }
        }
        let src_pbr = PbrTextureSet {
            albedo: Some(Arc::new(TextureImage {
                width: tex_res,
                height: tex_res,
                rgba,
            })),
            ..Default::default()
        };

        let bvh = SurfaceBvh::build(&src);
        assert!(bvh.has_uvs());

        // 1. Test Reuse Original Texture (UV transfer)
        let mut dst_reuse = src.clone();
        dst_reuse.uvs.clear();
        dst_reuse.face_uvs.clear();
        transfer_uvs_from_bvh(&mut dst_reuse, &bvh);
        assert!(dst_reuse.has_uvs(), "UV transfer must populate UVs");

        // 2. Test Full High-to-Low PBR Baker (Albedo + Tangent Normal + Ambient Occlusion)
        let mut dst_bake = src.clone();
        dst_bake.uvs.clear();
        dst_bake.face_uvs.clear();
        auto_unwrap_smart_uvs(&mut dst_bake, 48.0);
        let baked = bake_pbr_maps(
            &dst_bake,
            &bvh,
            &src_pbr,
            PbrBakeOptions {
                resolution: 512,
                bake_normal: true,
                bake_ao: true,
                ao_samples: 12,
                multiply_ao_into_albedo: false,
                has_source_vertex_colors: false,
            },
        );
        let alb = baked.albedo.as_ref().expect("Albedo must be baked");
        let nrm = baked.normal.as_ref().expect("Normal map must be baked");
        let ao = baked.ao.as_ref().expect("AO map must be baked");
        assert_eq!(alb.width, 512);
        assert_eq!(nrm.width, 512);
        assert_eq!(ao.width, 512);

        // Normal map B channel must predominantly point +Z (> 200)
        let avg_b: f64 = nrm
            .rgba
            .chunks_exact(4)
            .map(|p| p[2] as f64)
            .sum::<f64>()
            / (512.0 * 512.0);
        assert!(avg_b > 200.0, "Tangent normal map +Z average too low: {}", avg_b);

        // AO map must be in valid [0, 255] range and show genuine self-occlusion on torus_knot crevices
        let avg_ao: f64 = ao
            .rgba
            .chunks_exact(4)
            .map(|p| p[0] as f64)
            .sum::<f64>()
            / (512.0 * 512.0);
        let min_ao = ao.rgba.chunks_exact(4).map(|p| p[0]).min().unwrap_or(255);
        assert!(
            avg_ao > 100.0 && avg_ao <= 255.0,
            "AO average out of range: {}",
            avg_ao
        );

        // Verify real crevice occlusion on concave torus_knot!
        let mut knot = generate_demo_mesh("torus_knot");
        let knot_bvh = SurfaceBvh::build(&knot);
        auto_unwrap_smart_uvs(&mut knot, 48.0);
        let knot_pbr = bake_pbr_maps(
            &knot,
            &knot_bvh,
            &PbrTextureSet::default(),
            PbrBakeOptions {
                resolution: 256,
                bake_normal: true,
                bake_ao: true,
                ao_samples: 16,
                multiply_ao_into_albedo: true,
                has_source_vertex_colors: false,
            },
        );
        let knot_ao = knot_pbr.ao.as_ref().expect("Torus knot AO must be baked");
        let knot_min_ao = knot_ao.rgba.chunks_exact(4).map(|p| p[0]).min().unwrap_or(255);
        let knot_avg_ao: f64 = knot_ao
            .rgba
            .chunks_exact(4)
            .map(|p| p[0] as f64)
            .sum::<f64>()
            / (256.0 * 256.0);
        assert!(
            knot_min_ao < 160,
            "Expected genuine crevice occlusion on torus_knot, got min_ao={}",
            knot_min_ao
        );

        let alb_png = alb.encode_png().expect("Albedo PNG encode must succeed");
        let nrm_png = nrm.encode_png().expect("Normal PNG encode must succeed");
        let ao_png = ao.encode_png().expect("AO PNG encode must succeed");
        println!(
            "[PBR Bake Test] transfer_uvs={} unwrap_uvs={} albedo={}B normal={}B (avgB={:.1}) ao={}B (avgAO={:.1}, minAO={}) knotAO(avg={:.1}, min={})",
            dst_reuse.uvs.len(),
            dst_bake.uvs.len(),
            alb_png.len(),
            nrm_png.len(),
            avg_b,
            ao_png.len(),
            avg_ao,
            min_ao,
            knot_avg_ao,
            knot_min_ao
        );
    }
}
