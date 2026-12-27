use glam::Vec3;
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

#[derive(Clone, Debug)]
pub struct TextureImage {
    pub width: u32,
    pub height: u32,
    /// RGBA8 pixels stored top-to-bottom (row 0 = top of image)
    pub rgba: Vec<u8>,
}

/// Complete PBR texture map set (shared between source imports & baked high-to-low results).
#[derive(Clone, Debug, Default)]
pub struct PbrTextureSet {
    /// Base Color / Albedo (sRGB RGBA8)
    pub albedo: Option<Arc<TextureImage>>,
    /// Tangent-Space Normal Map (OpenGL +Y up, linear RGB: [128, 128, 255] = flat)
    pub normal: Option<Arc<TextureImage>>,
    /// Ambient Occlusion (linear grayscale stored in RGBA8)
    pub ao: Option<Arc<TextureImage>>,
    /// Roughness (linear grayscale stored in RGBA8)
    pub roughness: Option<Arc<TextureImage>>,
    /// Metallic (linear grayscale stored in RGBA8)
    pub metallic: Option<Arc<TextureImage>>,
}

impl PbrTextureSet {
    pub fn is_empty(&self) -> bool {
        self.albedo.is_none()
            && self.normal.is_none()
            && self.ao.is_none()
            && self.roughness.is_none()
            && self.metallic.is_none()
    }

    pub fn any_dimensions(&self) -> (u32, u32) {
        self.albedo
            .as_ref()
            .or(self.normal.as_ref())
            .or(self.ao.as_ref())
            .or(self.roughness.as_ref())
            .or(self.metallic.as_ref())
            .map(|t| (t.width, t.height))
            .unwrap_or((0, 0))
    }

    pub fn get_map(&self, kind: &str) -> Option<Arc<TextureImage>> {
        match kind {
            "normal" => self.normal.clone(),
            "ao" => self.ao.clone(),
            "roughness" => self.roughness.clone(),
            "metallic" => self.metallic.clone(),
            _ => self.albedo.clone(),
        }
    }
}

impl TextureImage {
    /// Extracts a single color channel (0=R, 1=G, 2=B) as a grayscale RGBA8 texture (e.g. splitting glTF metallicRoughness).
    pub fn extract_channel_as_gray(&self, ch: usize) -> TextureImage {
        let ch = ch.min(3);
        let mut rgba = vec![255u8; self.rgba.len()];
        for (dst, src) in rgba.chunks_exact_mut(4).zip(self.rgba.chunks_exact(4)) {
            let v = src[ch];
            dst[0] = v;
            dst[1] = v;
            dst[2] = v;
            dst[3] = 255;
        }
        TextureImage {
            width: self.width,
            height: self.height,
            rgba,
        }
    }
    /// Bilinear texture lookup using Blender/OBJ UV convention (`u` left->right, `v=0` bottom -> `v=1` top).
    #[inline]
    pub fn sample_uv(&self, u: f32, v: f32) -> [u8; 4] {
        if self.width == 0 || self.height == 0 || self.rgba.is_empty() {
            return [204, 204, 204, 255];
        }
        let uu = u.rem_euclid(1.0);
        let vv = 1.0 - v.rem_euclid(1.0);
        let fx = uu * (self.width.saturating_sub(1) as f32);
        let fy = vv * (self.height.saturating_sub(1) as f32);
        let x0 = (fx.floor() as u32).min(self.width - 1);
        let y0 = (fy.floor() as u32).min(self.height - 1);
        let x1 = (x0 + 1).min(self.width - 1);
        let y1 = (y0 + 1).min(self.height - 1);
        let tx = fx - (x0 as f32);
        let ty = fy - (y0 as f32);

        let get = |x: u32, y: u32| -> [f32; 4] {
            let idx = ((y * self.width + x) as usize) * 4;
            [
                self.rgba[idx] as f32,
                self.rgba[idx + 1] as f32,
                self.rgba[idx + 2] as f32,
                self.rgba[idx + 3] as f32,
            ]
        };
        let c00 = get(x0, y0);
        let c10 = get(x1, y0);
        let c01 = get(x0, y1);
        let c11 = get(x1, y1);
        let mut out = [255u8; 4];
        for ch in 0..4 {
            let top = c00[ch] * (1.0 - tx) + c10[ch] * tx;
            let bot = c01[ch] * (1.0 - tx) + c11[ch] * tx;
            out[ch] = (top * (1.0 - ty) + bot * ty).round().clamp(0.0, 255.0) as u8;
        }
        out
    }

    pub fn encode_png(&self) -> Result<Vec<u8>, String> {
        let img = image::RgbaImage::from_raw(self.width, self.height, self.rgba.clone())
            .ok_or_else(|| "Invalid RGBA texture buffer.".to_string())?;
        let mut bytes = Vec::new();
        let mut cursor = std::io::Cursor::new(&mut bytes);
        image::DynamicImage::ImageRgba8(img)
            .write_to(&mut cursor, image::ImageFormat::Png)
            .map_err(|e| format!("Failed to encode PNG texture: {}", e))?;
        Ok(bytes)
    }
}

#[derive(Clone, Debug)]
pub struct PolyMesh {
    pub positions: Vec<Vec3>,
    pub faces: Vec<Vec<u32>>,
    pub colors: Option<Vec<[f32; 3]>>,
    /// Per-corner UV coordinates (OBJ/Blender convention: v=0 bottom, v=1 top)
    pub uvs: Vec<[f32; 2]>,
    /// Parallel to `faces`: UV index per face corner (empty when mesh has no UVs)
    pub face_uvs: Vec<Vec<u32>>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MeshHealth {
    pub vertex_count: usize,
    pub face_count: usize,
    pub tri_count: usize,
    pub quad_count: usize,
    pub ngon_count: usize,
    pub quad_percent: f32,
    pub open_edges: usize,
    pub non_manifold_edges: usize,
    pub islands: usize,
    pub is_watertight: bool,
    pub pole3_count: usize,
    pub pole5_count: usize,
    pub pole6plus_count: usize,
    pub bbox_diag: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PoleData {
    pub pole3_positions: Vec<f32>,
    pub pole5_positions: Vec<f32>,
    pub pole6_positions: Vec<f32>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BinaryMeshHeader {
    pub name: String,
    pub health: MeshHealth,
    pub center: [f32; 3],
    pub radius: f32,
    pub is_proxy_preview: bool,
    pub pos_len: usize,
    pub norm_len: usize,
    pub uv_len: usize,
    pub idx_len: usize,
    pub wire_len: usize,
    pub col_len: usize,
    pub pole3_len: usize,
    pub pole5_len: usize,
    pub pole6_len: usize,
    pub elapsed_secs: Option<f32>,
    pub solver_used: Option<String>,
    pub refined_count: Option<usize>,
    pub patch_count: Option<usize>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RenderMeshPayload {
    pub name: String,
    pub positions: Vec<f32>,
    pub normals: Vec<f32>,
    pub indices: Vec<u32>,
    pub wire_positions: Vec<f32>,
    pub colors: Option<Vec<f32>>,
    pub health: MeshHealth,
    pub poles: PoleData,
    pub center: [f32; 3],
    pub radius: f32,
}

#[inline]
pub fn edge_key(a: u32, b: u32) -> (u32, u32) {
    if a < b {
        (a, b)
    } else {
        (b, a)
    }
}

impl PolyMesh {
    pub fn new(positions: Vec<Vec3>, faces: Vec<Vec<u32>>) -> Self {
        Self {
            positions,
            faces,
            colors: None,
            uvs: Vec::new(),
            face_uvs: Vec::new(),
        }
    }

    pub fn has_uvs(&self) -> bool {
        !self.uvs.is_empty() && self.face_uvs.len() == self.faces.len()
    }

    pub fn bbox(&self) -> (Vec3, Vec3) {
        if self.positions.is_empty() {
            return (Vec3::ZERO, Vec3::ZERO);
        }
        let mut mn = Vec3::splat(f32::INFINITY);
        let mut mx = Vec3::splat(f32::NEG_INFINITY);
        for &p in &self.positions {
            mn = mn.min(p);
            mx = mx.max(p);
        }
        (mn, mx)
    }

    pub fn center_and_extents(&self) -> (Vec3, Vec3) {
        let (mn, mx) = self.bbox();
        ((mn + mx) * 0.5, mx - mn)
    }

    pub fn bbox_diag(&self) -> f32 {
        let (_, ext) = self.center_and_extents();
        ext.length().max(1e-4)
    }

    pub fn face_normal(&self, fi: usize) -> Vec3 {
        let f = &self.faces[fi];
        if f.len() < 3 {
            return Vec3::Y;
        }
        if f.len() == 3 {
            let a = self.positions[f[0] as usize];
            let b = self.positions[f[1] as usize];
            let c = self.positions[f[2] as usize];
            return (b - a).cross(c - a).normalize_or_zero();
        }
        // Newell's method for quads & polygons
        let mut n = Vec3::ZERO;
        let len = f.len();
        for i in 0..len {
            let cur = self.positions[f[i] as usize];
            let nxt = self.positions[f[(i + 1) % len] as usize];
            n.x += (cur.y - nxt.y) * (cur.z + nxt.z);
            n.y += (cur.z - nxt.z) * (cur.x + nxt.x);
            n.z += (cur.x - nxt.x) * (cur.y + nxt.y);
        }
        n.normalize_or_zero()
    }

    pub fn face_center(&self, fi: usize) -> Vec3 {
        let f = &self.faces[fi];
        if f.is_empty() {
            return Vec3::ZERO;
        }
        let mut sum = Vec3::ZERO;
        for &vi in f {
            sum += self.positions[vi as usize];
        }
        sum / (f.len() as f32)
    }

    pub fn face_area(&self, fi: usize) -> f32 {
        let f = &self.faces[fi];
        if f.len() < 3 {
            return 0.0;
        }
        let p0 = self.positions[f[0] as usize];
        let mut area = 0.0f32;
        for i in 1..(f.len() - 1) {
            let p1 = self.positions[f[i] as usize];
            let p2 = self.positions[f[i + 1] as usize];
            area += 0.5 * (p1 - p0).cross(p2 - p0).length();
        }
        area
    }

    pub fn surface_area(&self) -> f32 {
        (0..self.faces.len()).map(|fi| self.face_area(fi)).sum()
    }

    pub fn compute_face_normals(&self) -> Vec<Vec3> {
        (0..self.faces.len()).map(|fi| self.face_normal(fi)).collect()
    }

    pub fn compute_vertex_normals(&self) -> Vec<Vec3> {
        let n_verts = self.positions.len();
        if n_verts == 0 {
            return Vec::new();
        }
        // Parallel face-chunk normal accumulation for medium meshes (<= 250k verts);
        // for huge scans (> 250k verts), single-pass accumulation avoids multi-GB per-thread buffers
        // and stays L3-cache friendly while normalizing in parallel across all cores!
        let mut acc = if self.faces.len() >= 40_000 && n_verts <= 250_000 {
            let n_chunks = rayon::current_num_threads().clamp(2, 8);
            let chunk_size = (self.faces.len() / n_chunks).max(4096);
            let partials: Vec<Vec<Vec3>> = self
                .faces
                .par_chunks(chunk_size)
                .map(|chunk| {
                    let mut local = vec![Vec3::ZERO; n_verts];
                    for f in chunk {
                        if f.len() < 3 {
                            continue;
                        }
                        let v0 = f[0] as usize;
                        let p0 = self.positions[v0];
                        for i in 1..(f.len() - 1) {
                            let v1 = f[i] as usize;
                            let v2 = f[i + 1] as usize;
                            let n = (self.positions[v1] - p0).cross(self.positions[v2] - p0);
                            local[v0] += n;
                            local[v1] += n;
                            local[v2] += n;
                        }
                    }
                    local
                })
                .collect();

            let mut merged = vec![Vec3::ZERO; n_verts];
            for p in partials {
                merged
                    .par_iter_mut()
                    .zip(p.par_iter())
                    .for_each(|(m, &v)| *m += v);
            }
            merged
        } else {
            let mut local = vec![Vec3::ZERO; n_verts];
            for f in &self.faces {
                if f.len() < 3 {
                    continue;
                }
                let v0 = f[0] as usize;
                let p0 = self.positions[v0];
                for i in 1..(f.len() - 1) {
                    let v1 = f[i] as usize;
                    let v2 = f[i + 1] as usize;
                    let n = (self.positions[v1] - p0).cross(self.positions[v2] - p0);
                    local[v0] += n;
                    local[v1] += n;
                    local[v2] += n;
                }
            }
            local
        };

        acc.par_iter_mut().for_each(|n| {
            let l = n.length();
            if l > 1e-8 {
                *n /= l;
            } else {
                *n = Vec3::Y;
            }
        });
        acc
    }

    pub fn triangulate(&self) -> PolyMesh {
        let mut tris = Vec::with_capacity(self.faces.len() * 2);
        for f in &self.faces {
            if f.len() < 3 {
                continue;
            }
            if f.len() == 3 {
                tris.push(f.clone());
            } else if f.len() == 4 {
                // Split along shorter diagonal for better triangle quality
                let d02 = self.positions[f[0] as usize].distance_squared(self.positions[f[2] as usize]);
                let d13 = self.positions[f[1] as usize].distance_squared(self.positions[f[3] as usize]);
                if d02 <= d13 {
                    tris.push(vec![f[0], f[1], f[2]]);
                    tris.push(vec![f[0], f[2], f[3]]);
                } else {
                    tris.push(vec![f[0], f[1], f[3]]);
                    tris.push(vec![f[1], f[2], f[3]]);
                }
            } else {
                for i in 1..(f.len() - 1) {
                    tris.push(vec![f[0], f[i], f[i + 1]]);
                }
            }
        }
        PolyMesh {
            positions: self.positions.clone(),
            faces: tris,
            colors: self.colors.clone(),
            uvs: Vec::new(),
            face_uvs: Vec::new(),
        }
    }

    pub fn build_edge_faces(&self) -> FxHashMap<(u32, u32), Vec<usize>> {
        let mut map: FxHashMap<(u32, u32), Vec<usize>> =
            FxHashMap::with_capacity_and_hasher(self.faces.len() * 2, Default::default());
        for (fi, f) in self.faces.iter().enumerate() {
            let n = f.len();
            if n < 3 {
                continue;
            }
            for i in 0..n {
                let k = edge_key(f[i], f[(i + 1) % n]);
                map.entry(k).or_default().push(fi);
            }
        }
        map
    }

    pub fn build_vertex_neighbors(&self) -> Vec<Vec<u32>> {
        let mut adj: Vec<Vec<u32>> = vec![Vec::new(); self.positions.len()];
        for f in &self.faces {
            let n = f.len();
            if n < 3 {
                continue;
            }
            for i in 0..n {
                let a = f[i];
                let b = f[(i + 1) % n];
                adj[a as usize].push(b);
                adj[b as usize].push(a);
            }
        }
        for nbrs in &mut adj {
            nbrs.sort_unstable();
            nbrs.dedup();
        }
        adj
    }

    pub fn find_face_islands(&self, edge_faces: &FxHashMap<(u32, u32), Vec<usize>>) -> Vec<Vec<usize>> {
        let n_faces = self.faces.len();
        if n_faces == 0 {
            return Vec::new();
        }
        let mut visited = vec![false; n_faces];
        let mut islands: Vec<Vec<usize>> = Vec::new();
        let mut stack = Vec::new();

        for start in 0..n_faces {
            if visited[start] {
                continue;
            }
            visited[start] = true;
            stack.push(start);
            let mut island = Vec::new();
            while let Some(fi) = stack.pop() {
                island.push(fi);
                let f = &self.faces[fi];
                let n = f.len();
                for i in 0..n {
                    let k = edge_key(f[i], f[(i + 1) % n]);
                    if let Some(adj_fs) = edge_faces.get(&k) {
                        for &nf in adj_fs {
                            if !visited[nf] {
                                visited[nf] = true;
                                stack.push(nf);
                            }
                        }
                    }
                }
            }
            islands.push(island);
        }
        islands.sort_by(|a, b| b.len().cmp(&a.len()));
        islands
    }

    pub fn signed_volume(&self) -> f64 {
        let mut vol = 0.0f64;
        for f in &self.faces {
            if f.len() < 3 {
                continue;
            }
            let p0 = self.positions[f[0] as usize].as_dvec3();
            for i in 1..(f.len() - 1) {
                let p1 = self.positions[f[i] as usize].as_dvec3();
                let p2 = self.positions[f[i + 1] as usize].as_dvec3();
                vol += p0.dot(p1.cross(p2)) / 6.0;
            }
        }
        vol
    }

    pub fn compact_unused_vertices(&mut self) {
        let mut used = vec![false; self.positions.len()];
        for f in &self.faces {
            for &vi in f {
                if (vi as usize) < used.len() {
                    used[vi as usize] = true;
                }
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut remap = vec![u32::MAX; self.positions.len()];
        let mut new_pos = Vec::with_capacity(self.positions.len());
        let mut new_col = self.colors.as_ref().map(|c| Vec::with_capacity(c.len()));
        for (old_i, &is_used) in used.iter().enumerate() {
            if is_used {
                remap[old_i] = new_pos.len() as u32;
                new_pos.push(self.positions[old_i]);
                if let (Some(src_c), Some(dst_c)) = (&self.colors, &mut new_col) {
                    dst_c.push(src_c[old_i]);
                }
            }
        }
        for f in &mut self.faces {
            for vi in f.iter_mut() {
                *vi = remap[*vi as usize];
            }
        }
        self.positions = new_pos;
        self.colors = new_col;
    }

    pub fn analyze_health_and_poles(&self) -> (MeshHealth, PoleData) {
        self.analyze_health_and_poles_opts(true)
    }

    /// Fast zero-map edge health analysis using parallel-sorted packed u64 keys.
    /// Set `extract_poles = false` on huge raw scans (>150k faces) to save memory & time.
    pub fn analyze_health_and_poles_opts(&self, extract_poles: bool) -> (MeshHealth, PoleData) {
        let total = self.faces.len();
        let mut tri_count = 0usize;
        let mut quad_count = 0usize;
        let mut ngon_count = 0usize;
        let mut total_half_edges = 0usize;
        for f in &self.faces {
            let n = f.len();
            if n >= 3 {
                total_half_edges += n;
            }
            match n {
                3 => tri_count += 1,
                4 => quad_count += 1,
                m if m > 4 => ngon_count += 1,
                _ => {}
            }
        }

        // Pack undirected edges into flat Vec<u64> and parallel-sort (zero per-edge Vec allocations!)
        let mut packed_edges = Vec::with_capacity(total_half_edges);
        for f in &self.faces {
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

        let mut open_edges = 0usize;
        let mut non_manifold_edges = 0usize;
        let need_poles = extract_poles && total <= 150_000;
        let mut boundary_verts = if need_poles {
            vec![false; self.positions.len()]
        } else {
            Vec::new()
        };
        let mut valence = if need_poles {
            vec![0u32; self.positions.len()]
        } else {
            Vec::new()
        };

        let mut i = 0usize;
        while i < packed_edges.len() {
            let key = packed_edges[i];
            let mut j = i + 1;
            while j < packed_edges.len() && packed_edges[j] == key {
                j += 1;
            }
            let count = j - i;
            if count == 1 {
                open_edges += 1;
            } else if count > 2 {
                non_manifold_edges += 1;
            }
            if need_poles {
                let a = (key >> 32) as usize;
                let b = (key & 0xFFFF_FFFF) as usize;
                valence[a] += 1;
                valence[b] += 1;
                if count == 1 {
                    boundary_verts[a] = true;
                    boundary_verts[b] = true;
                }
            }
            i = j;
        }

        let quad_percent = if total > 0 {
            100.0 * (quad_count as f32) / (total as f32)
        } else {
            0.0
        };

        // Only compute exact island count on meshes <= 150k faces to keep huge scan loads instant
        let islands = if total <= 150_000 {
            let ef = self.build_edge_faces();
            self.find_face_islands(&ef).len()
        } else {
            1
        };

        let mut pole3_positions = Vec::new();
        let mut pole5_positions = Vec::new();
        let mut pole6_positions = Vec::new();
        let mut pole3_count = 0usize;
        let mut pole5_count = 0usize;
        let mut pole6plus_count = 0usize;

        if need_poles {
            for (vi, &val) in valence.iter().enumerate() {
                if val == 0 || boundary_verts[vi] {
                    continue;
                }
                let p = self.positions[vi];
                if val == 3 {
                    pole3_count += 1;
                    pole3_positions.extend_from_slice(&[p.x, p.y, p.z]);
                } else if val == 5 {
                    pole5_count += 1;
                    pole5_positions.extend_from_slice(&[p.x, p.y, p.z]);
                } else if val >= 6 {
                    pole6plus_count += 1;
                    pole6_positions.extend_from_slice(&[p.x, p.y, p.z]);
                }
            }
        }

        let health = MeshHealth {
            vertex_count: self.positions.len(),
            face_count: total,
            tri_count,
            quad_count,
            ngon_count,
            quad_percent,
            open_edges,
            non_manifold_edges,
            islands,
            is_watertight: open_edges == 0 && non_manifold_edges == 0 && total > 0,
            pole3_count,
            pole5_count,
            pole6plus_count,
            bbox_diag: self.bbox_diag(),
        };

        let poles = PoleData {
            pole3_positions,
            pole5_positions,
            pole6_positions,
        };

        (health, poles)
    }

    /// Ultra-fast O(N) spatial-grid vertex-clustering display proxy for massive scans (>120k faces).
    /// Keeps full-res geometry intact in Rust for remeshing while making Three.js viewport instant!
    pub fn build_display_proxy(&self, target_faces: usize) -> PolyMesh {
        if self.faces.len() <= target_faces || self.positions.is_empty() {
            return self.clone();
        }
        let (mn, mx) = self.bbox();
        let ext = mx - mn;
        let area = self.surface_area().max(1e-6);
        // Each grid cluster yields ~2 tris -> cell size h ≈ sqrt(area / (0.65 * target_faces))
        let h = ((area / (0.65 * target_faces as f32)).sqrt())
            .clamp(ext.length().max(1e-4) / 2000.0, ext.length().max(1e-4) / 12.0);
        let inv_h = 1.0 / h;

        let mut cell_map: FxHashMap<(i32, i32, i32), u32> =
            FxHashMap::with_capacity_and_hasher(target_faces, Default::default());
        let mut sums: Vec<Vec3> = Vec::with_capacity(target_faces);
        let mut col_sums: Vec<[f32; 3]> = Vec::new();
        let mut counts: Vec<u32> = Vec::with_capacity(target_faces);
        let has_col = self.colors.is_some();
        if has_col {
            col_sums.reserve(target_faces);
        }

        let mut remap = vec![0u32; self.positions.len()];
        for (vi, &p) in self.positions.iter().enumerate() {
            let key = (
                ((p.x - mn.x) * inv_h).floor() as i32,
                ((p.y - mn.y) * inv_h).floor() as i32,
                ((p.z - mn.z) * inv_h).floor() as i32,
            );
            let cid = if let Some(&id) = cell_map.get(&key) {
                sums[id as usize] += p;
                counts[id as usize] += 1;
                if let Some(cols) = &self.colors {
                    let c = cols[vi];
                    col_sums[id as usize][0] += c[0];
                    col_sums[id as usize][1] += c[1];
                    col_sums[id as usize][2] += c[2];
                }
                id
            } else {
                let id = sums.len() as u32;
                cell_map.insert(key, id);
                sums.push(p);
                counts.push(1);
                if let Some(cols) = &self.colors {
                    col_sums.push(cols[vi]);
                }
                id
            };
            remap[vi] = cid;
        }

        let new_pos: Vec<Vec3> = sums
            .into_iter()
            .zip(counts.iter())
            .map(|(s, &c)| s / (c as f32))
            .collect();
        let new_col = if has_col {
            Some(
                col_sums
                    .into_iter()
                    .zip(counts.iter())
                    .map(|(c, &n)| {
                        let inv = 1.0 / (n as f32);
                        [c[0] * inv, c[1] * inv, c[2] * inv]
                    })
                    .collect(),
            )
        } else {
            None
        };

        let mut new_faces = Vec::with_capacity(target_faces);
        for f in &self.faces {
            if f.len() < 3 {
                continue;
            }
            let a = remap[f[0] as usize];
            for i in 1..(f.len() - 1) {
                let b = remap[f[i] as usize];
                let c = remap[f[i + 1] as usize];
                if a != b && b != c && c != a {
                    new_faces.push(vec![a, b, c]);
                }
            }
        }

        let mut proxy = PolyMesh::new(new_pos, new_faces);
        proxy.colors = new_col;
        proxy.compact_unused_vertices();
        proxy
    }

    /// Packs mesh geometry into a zero-JSON binary buffer for blazing-fast Tauri IPC transfer!
    /// Layout: [u32 header_len][JSON header padded to 4B][f32 pos][f32 norm][u32 idx][f32 wire][f32 col][f32 p3][f32 p5][f32 p6]
    pub fn pack_binary_render_mesh(
        &self,
        name: &str,
        health_override: Option<MeshHealth>,
        poles_override: Option<PoleData>,
        is_proxy_preview: bool,
        include_wireframe: bool,
        remesh_meta: Option<(f32, String, usize, usize)>,
    ) -> Vec<u8> {
        let (health, poles) = match (health_override, poles_override) {
            (Some(h), Some(p)) => (h, p),
            (Some(h), None) => (
                h,
                PoleData {
                    pole3_positions: Vec::new(),
                    pole5_positions: Vec::new(),
                    pole6_positions: Vec::new(),
                },
            ),
            _ => self.analyze_health_and_poles_opts(!is_proxy_preview),
        };

        let v_normals = self.compute_vertex_normals();
        let (center, ext) = self.center_and_extents();
        let radius = (ext.length() * 0.5).max(0.01);

        let mut indices = Vec::with_capacity(self.faces.len() * 6);
        let mut wire_positions = Vec::new();

        if include_wireframe {
            let mut packed_edges = Vec::with_capacity(self.faces.len() * 4);
            for f in &self.faces {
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
            packed_edges.dedup();
            wire_positions.reserve(packed_edges.len() * 6);
            for key in packed_edges {
                let a = (key >> 32) as usize;
                let b = (key & 0xFFFF_FFFF) as usize;
                let pa = self.positions[a];
                let pb = self.positions[b];
                wire_positions.extend_from_slice(&[pa.x, pa.y, pa.z, pb.x, pb.y, pb.z]);
            }
        }

        // When UVs are present, split vertices only at UV seams so textures render with 0% seam streaking!
        let use_uvs = self.has_uvs();
        let (render_pos, render_norm, render_uvs, render_cols): (
            Vec<Vec3>,
            Vec<Vec3>,
            Vec<[f32; 2]>,
            Option<Vec<[f32; 3]>>,
        ) = if use_uvs {
            let mut r_pos: Vec<Vec3> = Vec::with_capacity(self.positions.len());
            let mut r_norm: Vec<Vec3> = Vec::with_capacity(self.positions.len());
            let mut r_uv: Vec<[f32; 2]> = Vec::with_capacity(self.positions.len());
            let mut r_col: Option<Vec<[f32; 3]>> = self
                .colors
                .as_ref()
                .map(|_| Vec::with_capacity(self.positions.len()));
            let mut pair_map: FxHashMap<(u32, u32), u32> =
                FxHashMap::with_capacity_and_hasher(self.positions.len(), Default::default());

            let mut get_rv = |vi: u32, uvi: u32| -> u32 {
                if let Some(&id) = pair_map.get(&(vi, uvi)) {
                    id
                } else {
                    let id = r_pos.len() as u32;
                    r_pos.push(self.positions[vi as usize]);
                    r_norm.push(v_normals[vi as usize]);
                    r_uv.push(
                        self.uvs
                            .get(uvi as usize)
                            .copied()
                            .unwrap_or([0.0, 0.0]),
                    );
                    if let (Some(dst_c), Some(src_c)) = (&mut r_col, &self.colors) {
                        dst_c.push(src_c[vi as usize]);
                    }
                    pair_map.insert((vi, uvi), id);
                    id
                }
            };

            for (fi, f) in self.faces.iter().enumerate() {
                let n = f.len();
                if n < 3 {
                    continue;
                }
                let fuv = &self.face_uvs[fi];
                let uv_at = |k: usize| -> u32 { fuv.get(k).copied().unwrap_or(0) };
                if n == 3 {
                    let a = get_rv(f[0], uv_at(0));
                    let b = get_rv(f[1], uv_at(1));
                    let c = get_rv(f[2], uv_at(2));
                    indices.extend_from_slice(&[a, b, c]);
                } else if n == 4 {
                    let v0 = get_rv(f[0], uv_at(0));
                    let v1 = get_rv(f[1], uv_at(1));
                    let v2 = get_rv(f[2], uv_at(2));
                    let v3 = get_rv(f[3], uv_at(3));
                    let d02 = self.positions[f[0] as usize]
                        .distance_squared(self.positions[f[2] as usize]);
                    let d13 = self.positions[f[1] as usize]
                        .distance_squared(self.positions[f[3] as usize]);
                    if d02 <= d13 {
                        indices.extend_from_slice(&[v0, v1, v2, v0, v2, v3]);
                    } else {
                        indices.extend_from_slice(&[v0, v1, v3, v1, v2, v3]);
                    }
                } else {
                    let v0 = get_rv(f[0], uv_at(0));
                    for i in 1..(n - 1) {
                        let vi = get_rv(f[i], uv_at(i));
                        let vj = get_rv(f[i + 1], uv_at(i + 1));
                        indices.extend_from_slice(&[v0, vi, vj]);
                    }
                }
            }
            (r_pos, r_norm, r_uv, r_col)
        } else {
            for f in &self.faces {
                let n = f.len();
                if n < 3 {
                    continue;
                }
                if n == 3 {
                    indices.push(f[0]);
                    indices.push(f[1]);
                    indices.push(f[2]);
                } else if n == 4 {
                    let d02 = self.positions[f[0] as usize]
                        .distance_squared(self.positions[f[2] as usize]);
                    let d13 = self.positions[f[1] as usize]
                        .distance_squared(self.positions[f[3] as usize]);
                    if d02 <= d13 {
                        indices.extend_from_slice(&[f[0], f[1], f[2], f[0], f[2], f[3]]);
                    } else {
                        indices.extend_from_slice(&[f[0], f[1], f[3], f[1], f[2], f[3]]);
                    }
                } else {
                    for i in 1..(n - 1) {
                        indices.extend_from_slice(&[f[0], f[i], f[i + 1]]);
                    }
                }
            }
            (self.positions.clone(), v_normals, Vec::new(), self.colors.clone())
        };

        let pos_len = render_pos.len() * 3;
        let norm_len = render_norm.len() * 3;
        let uv_len = render_uvs.len() * 2;
        let idx_len = indices.len();
        let wire_len = wire_positions.len();
        let col_len = render_cols.as_ref().map(|c| c.len() * 3).unwrap_or(0);
        let pole3_len = poles.pole3_positions.len();
        let pole5_len = poles.pole5_positions.len();
        let pole6_len = poles.pole6_positions.len();

        let (elapsed_secs, solver_used, refined_count, patch_count) = match remesh_meta {
            Some((t, s, r, p)) => (Some(t), Some(s), Some(r), Some(p)),
            None => (None, None, None, None),
        };

        let header = BinaryMeshHeader {
            name: name.to_string(),
            health,
            center: [center.x, center.y, center.z],
            radius,
            is_proxy_preview,
            pos_len,
            norm_len,
            uv_len,
            idx_len,
            wire_len,
            col_len,
            pole3_len,
            pole5_len,
            pole6_len,
            elapsed_secs,
            solver_used,
            refined_count,
            patch_count,
        };

        let mut header_bytes = serde_json::to_vec(&header).unwrap_or_default();
        while header_bytes.len() % 4 != 0 {
            header_bytes.push(b' ');
        }

        let total_floats_u32s = pos_len
            + norm_len
            + uv_len
            + idx_len
            + wire_len
            + col_len
            + pole3_len
            + pole5_len
            + pole6_len;
        let mut buf = Vec::with_capacity(4 + header_bytes.len() + total_floats_u32s * 4);
        buf.extend_from_slice(&(header_bytes.len() as u32).to_le_bytes());
        buf.extend_from_slice(&header_bytes);

        for p in &render_pos {
            buf.extend_from_slice(&p.x.to_le_bytes());
            buf.extend_from_slice(&p.y.to_le_bytes());
            buf.extend_from_slice(&p.z.to_le_bytes());
        }
        for n in &render_norm {
            buf.extend_from_slice(&n.x.to_le_bytes());
            buf.extend_from_slice(&n.y.to_le_bytes());
            buf.extend_from_slice(&n.z.to_le_bytes());
        }
        for uv in &render_uvs {
            buf.extend_from_slice(&uv[0].to_le_bytes());
            buf.extend_from_slice(&uv[1].to_le_bytes());
        }
        for &idx in &indices {
            buf.extend_from_slice(&idx.to_le_bytes());
        }
        for &w in &wire_positions {
            buf.extend_from_slice(&w.to_le_bytes());
        }
        if let Some(cols) = &render_cols {
            for c in cols {
                buf.extend_from_slice(&c[0].to_le_bytes());
                buf.extend_from_slice(&c[1].to_le_bytes());
                buf.extend_from_slice(&c[2].to_le_bytes());
            }
        }
        for &v in &poles.pole3_positions {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &poles.pole5_positions {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &poles.pole6_positions {
            buf.extend_from_slice(&v.to_le_bytes());
        }

        buf
    }

    #[allow(dead_code)]
    pub fn to_render_payload(&self, name: &str, override_colors: Option<&[[f32; 3]]>) -> RenderMeshPayload {
        let (health, poles) = self.analyze_health_and_poles();
        let v_normals = self.compute_vertex_normals();
        let (center, ext) = self.center_and_extents();
        let radius = (ext.length() * 0.5).max(0.01);

        let mut positions = Vec::with_capacity(self.positions.len() * 3);
        for p in &self.positions {
            positions.push(p.x);
            positions.push(p.y);
            positions.push(p.z);
        }

        let mut normals = Vec::with_capacity(v_normals.len() * 3);
        for n in &v_normals {
            normals.push(n.x);
            normals.push(n.y);
            normals.push(n.z);
        }

        // Triangulated indices for solid rendering
        let mut indices = Vec::with_capacity(self.faces.len() * 6);
        let mut unique_edges: FxHashSet<(u32, u32)> =
            FxHashSet::with_capacity_and_hasher(self.faces.len() * 2, Default::default());

        for f in &self.faces {
            let n = f.len();
            if n < 3 {
                continue;
            }
            for i in 0..n {
                unique_edges.insert(edge_key(f[i], f[(i + 1) % n]));
            }
            if n == 3 {
                indices.push(f[0]);
                indices.push(f[1]);
                indices.push(f[2]);
            } else if n == 4 {
                let d02 = self.positions[f[0] as usize].distance_squared(self.positions[f[2] as usize]);
                let d13 = self.positions[f[1] as usize].distance_squared(self.positions[f[3] as usize]);
                if d02 <= d13 {
                    indices.extend_from_slice(&[f[0], f[1], f[2], f[0], f[2], f[3]]);
                } else {
                    indices.extend_from_slice(&[f[0], f[1], f[3], f[1], f[2], f[3]]);
                }
            } else {
                for i in 1..(n - 1) {
                    indices.extend_from_slice(&[f[0], f[i], f[i + 1]]);
                }
            }
        }

        // Exact polygon wireframe segments (shows clean quads without diagonal lines!)
        let mut wire_positions = Vec::with_capacity(unique_edges.len() * 6);
        for (a, b) in unique_edges {
            let pa = self.positions[a as usize];
            let pb = self.positions[b as usize];
            wire_positions.extend_from_slice(&[pa.x, pa.y, pa.z, pb.x, pb.y, pb.z]);
        }

        let colors = override_colors
            .or(self.colors.as_deref())
            .map(|cols| {
                let mut flat = Vec::with_capacity(cols.len() * 3);
                for c in cols {
                    flat.push(c[0]);
                    flat.push(c[1]);
                    flat.push(c[2]);
                }
                flat
            });

        RenderMeshPayload {
            name: name.to_string(),
            positions,
            normals,
            indices,
            wire_positions,
            colors,
            health,
            poles,
            center: [center.x, center.y, center.z],
            radius,
        }
    }
}
