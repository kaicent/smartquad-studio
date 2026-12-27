use crate::engine::mesh::{PbrTextureSet, PolyMesh, TextureImage};
use glam::{Mat4, Vec3};
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub fn load_mesh(path: &Path) -> Result<PolyMesh, String> {
    load_mesh_with_pbr(path).map(|(m, _)| m)
}

pub fn load_mesh_with_texture(path: &Path) -> Result<(PolyMesh, Option<TextureImage>), String> {
    let (m, pbr) = load_mesh_with_pbr(path)?;
    Ok((m, pbr.albedo.map(|a| (*a).clone())))
}

pub fn load_mesh_with_pbr(path: &Path) -> Result<(PolyMesh, PbrTextureSet), String> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    match ext.as_str() {
        "obj" => load_obj_with_pbr(path),
        "stl" => load_stl(path).map(|m| (m, PbrTextureSet::default())),
        "ply" => load_ply(path).map(|m| (m, PbrTextureSet::default())),
        "glb" | "gltf" => load_gltf_with_pbr(path),
        _ => Err(format!(
            "Unsupported mesh format '.{}' (supported: OBJ, GLB/glTF, PLY, STL)",
            ext
        )),
    }
}

pub fn load_texture_image(path: &Path) -> Result<TextureImage, String> {
    let img = image::open(path)
        .map_err(|e| format!("Failed to load texture '{}': {}", path.display(), e))?
        .to_rgba8();
    let (width, height) = img.dimensions();
    Ok(TextureImage {
        width,
        height,
        rgba: img.into_raw(),
    })
}

pub fn save_mesh(mesh: &PolyMesh, path: &Path) -> Result<(), String> {
    save_mesh_with_pbr(mesh, &PbrTextureSet::default(), path)
}

pub fn save_mesh_with_texture(
    mesh: &PolyMesh,
    texture: Option<&TextureImage>,
    path: &Path,
) -> Result<(), String> {
    let pbr = PbrTextureSet {
        albedo: texture.cloned().map(Arc::new),
        ..Default::default()
    };
    save_mesh_with_pbr(mesh, &pbr, path)
}

pub fn save_mesh_with_pbr(
    mesh: &PolyMesh,
    pbr: &PbrTextureSet,
    path: &Path,
) -> Result<(), String> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    match ext.as_str() {
        "obj" => save_obj(mesh, pbr, path),
        "ply" => save_ply(mesh, path),
        "glb" => save_glb(mesh, pbr, path),
        _ => Err(format!("Unsupported export format '.{}' (supported: OBJ, PLY, GLB)", ext)),
    }
}

/// Fast zero-allocation ASCII f32 parser directly on raw bytes (supports signs, decimals & scientific notation).
#[inline]
fn parse_f32_bytes(b: &[u8]) -> Option<f32> {
    if b.is_empty() {
        return None;
    }
    let mut i = 0usize;
    let neg = if b[i] == b'-' {
        i += 1;
        true
    } else if b[i] == b'+' {
        i += 1;
        false
    } else {
        false
    };
    if i >= b.len() {
        return None;
    }

    let mut int_part: u64 = 0;
    let mut has_digit = false;
    while i < b.len() && b[i].is_ascii_digit() {
        has_digit = true;
        if int_part < 1_000_000_000_000_000_000 {
            int_part = int_part * 10 + (b[i] - b'0') as u64;
        }
        i += 1;
    }

    let mut frac_part: u64 = 0;
    let mut frac_scale: f64 = 1.0;
    if i < b.len() && b[i] == b'.' {
        i += 1;
        while i < b.len() && b[i].is_ascii_digit() {
            has_digit = true;
            if frac_part < 1_000_000_000_000_000 {
                frac_part = frac_part * 10 + (b[i] - b'0') as u64;
                frac_scale *= 10.0;
            }
            i += 1;
        }
    }
    if !has_digit {
        return None;
    }

    let mut val = (int_part as f64) + (frac_part as f64) / frac_scale;

    if i < b.len() && (b[i] == b'e' || b[i] == b'E') {
        i += 1;
        let exp_neg = if i < b.len() && b[i] == b'-' {
            i += 1;
            true
        } else if i < b.len() && b[i] == b'+' {
            i += 1;
            false
        } else {
            false
        };
        let mut exp: i32 = 0;
        while i < b.len() && b[i].is_ascii_digit() {
            exp = (exp * 10 + (b[i] - b'0') as i32).min(300);
            i += 1;
        }
        if exp_neg {
            exp = -exp;
        }
        val *= 10.0f64.powi(exp);
    }

    if neg {
        val = -val;
    }
    Some(val as f32)
}

#[inline]
fn parse_i64_bytes(b: &[u8]) -> Option<i64> {
    if b.is_empty() {
        return None;
    }
    let mut i = 0usize;
    let neg = if b[i] == b'-' {
        i += 1;
        true
    } else if b[i] == b'+' {
        i += 1;
        false
    } else {
        false
    };
    if i >= b.len() || !b[i].is_ascii_digit() {
        return None;
    }
    let mut acc: i64 = 0;
    while i < b.len() && b[i].is_ascii_digit() {
        acc = acc.saturating_mul(10).saturating_add((b[i] - b'0') as i64);
        i += 1;
    }
    Some(if neg { -acc } else { acc })
}

#[inline]
fn next_ws_token<'a>(slice: &'a [u8], pos: &mut usize) -> Option<&'a [u8]> {
    let len = slice.len();
    while *pos < len && slice[*pos].is_ascii_whitespace() {
        *pos += 1;
    }
    if *pos >= len {
        return None;
    }
    let start = *pos;
    while *pos < len && !slice[*pos].is_ascii_whitespace() {
        *pos += 1;
    }
    Some(&slice[start..*pos])
}

struct ObjChunkOut {
    positions: Vec<Vec3>,
    colors: Vec<[f32; 3]>,
    has_colors: bool,
    uvs: Vec<[f32; 2]>,
    mtllibs: Vec<String>,
    // Each face stores (local_v_count, local_vt_count, Vec<(raw_v, Option<raw_vt>)>)
    faces: Vec<(usize, usize, Vec<(i64, Option<i64>)>)>,
}

#[derive(Default)]
struct MtlPbrPaths {
    albedo: Option<PathBuf>,
    normal: Option<PathBuf>,
    ao: Option<PathBuf>,
    roughness: Option<PathBuf>,
    metallic: Option<PathBuf>,
}

fn resolve_mtl_tex_path(dir: &Path, rest: &str) -> Option<PathBuf> {
    let tex_str = rest.trim();
    let direct = dir.join(tex_str);
    if direct.is_file() {
        return Some(direct);
    }
    if let Some(last) = tex_str.split_whitespace().last() {
        let cand = dir.join(last);
        if cand.is_file() {
            return Some(cand);
        }
    }
    None
}

/// Parses companion `.mtl` files and sidecar images for full PBR textures (albedo, normal, AO, roughness, metallic).
fn find_mtl_pbr_textures(obj_path: &Path, mtllibs: &[String]) -> MtlPbrPaths {
    let mut out = MtlPbrPaths::default();
    let Some(dir) = obj_path.parent() else {
        return out;
    };

    for mtl_name in mtllibs {
        let mtl_path = dir.join(mtl_name.trim());
        if let Ok(text) = std::fs::read_to_string(&mtl_path) {
            for line in text.lines() {
                let t = line.trim();
                let lower = t.to_ascii_lowercase();
                if out.albedo.is_none() && (lower.starts_with("map_kd ") || lower.starts_with("map_kd\t")) {
                    out.albedo = resolve_mtl_tex_path(dir, &t[6..]);
                } else if out.normal.is_none()
                    && (lower.starts_with("norm ")
                        || lower.starts_with("norm\t")
                        || lower.starts_with("map_bump ")
                        || lower.starts_with("map_bump\t")
                        || lower.starts_with("bump "))
                {
                    let rest = t.split_once(char::is_whitespace).map(|x| x.1).unwrap_or("");
                    out.normal = resolve_mtl_tex_path(dir, rest);
                } else if out.roughness.is_none()
                    && (lower.starts_with("map_pr ")
                        || lower.starts_with("map_pr\t")
                        || lower.starts_with("map_roughness "))
                {
                    let rest = t.split_once(char::is_whitespace).map(|x| x.1).unwrap_or("");
                    out.roughness = resolve_mtl_tex_path(dir, rest);
                } else if out.metallic.is_none()
                    && (lower.starts_with("map_pm ")
                        || lower.starts_with("map_pm\t")
                        || lower.starts_with("map_metallic "))
                {
                    let rest = t.split_once(char::is_whitespace).map(|x| x.1).unwrap_or("");
                    out.metallic = resolve_mtl_tex_path(dir, rest);
                } else if out.ao.is_none() && (lower.starts_with("map_ao ") || lower.starts_with("map_ao\t")) {
                    let rest = t.split_once(char::is_whitespace).map(|x| x.1).unwrap_or("");
                    out.ao = resolve_mtl_tex_path(dir, rest);
                }
            }
        }
    }

    if let Some(stem) = obj_path.file_stem().and_then(|s| s.to_str()) {
        if out.albedo.is_none() {
            for suffix in [".png", ".jpg", ".jpeg", "_albedo.png", "_diffuse.png", "_diffuse.jpg", "_basecolor.png"] {
                let cand = dir.join(format!("{}{}", stem, suffix));
                if cand.is_file() {
                    out.albedo = Some(cand);
                    break;
                }
            }
        }
        if out.normal.is_none() {
            for suffix in ["_normal.png", "_normal.jpg", "_nrm.png"] {
                let cand = dir.join(format!("{}{}", stem, suffix));
                if cand.is_file() {
                    out.normal = Some(cand);
                    break;
                }
            }
        }
        if out.ao.is_none() {
            for suffix in ["_ao.png", "_ao.jpg", "_occlusion.png"] {
                let cand = dir.join(format!("{}{}", stem, suffix));
                if cand.is_file() {
                    out.ao = Some(cand);
                    break;
                }
            }
        }
        if out.roughness.is_none() {
            for suffix in ["_roughness.png", "_roughness.jpg"] {
                let cand = dir.join(format!("{}{}", stem, suffix));
                if cand.is_file() {
                    out.roughness = Some(cand);
                    break;
                }
            }
        }
        if out.metallic.is_none() {
            for suffix in ["_metallic.png", "_metallic.jpg"] {
                let cand = dir.join(format!("{}{}", stem, suffix));
                if cand.is_file() {
                    out.metallic = Some(cand);
                    break;
                }
            }
        }
    }
    out
}

/// Blender-style parallel raw-byte chunked OBJ importer with full `vt` UV & `.mtl` PBR texture support!
fn load_obj_with_pbr(path: &Path) -> Result<(PolyMesh, PbrTextureSet), String> {
    let data = std::fs::read(path).map_err(|e| format!("Failed to read OBJ: {}", e))?;
    if data.is_empty() {
        return Err("OBJ file is empty.".into());
    }

    let num_threads = rayon::current_num_threads().max(1);
    let target_chunks = if data.len() < 256 * 1024 {
        1
    } else {
        (num_threads * 2).min(32)
    };
    let approx_chunk = (data.len() / target_chunks).max(64 * 1024);

    let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(target_chunks + 1);
    let mut start = 0usize;
    while start < data.len() {
        let mut end = (start + approx_chunk).min(data.len());
        if end < data.len() {
            while end < data.len() && data[end] != b'\n' {
                end += 1;
            }
            if end < data.len() {
                end += 1;
            }
        }
        ranges.push((start, end));
        start = end;
    }

    let chunks: Vec<ObjChunkOut> = ranges
        .par_iter()
        .map(|&(s, e)| {
            let bytes = &data[s..e];
            let est = (bytes.len() / 64).max(16);
            let mut positions = Vec::with_capacity(est);
            let mut colors = Vec::new();
            let mut has_colors = false;
            let mut uvs = Vec::new();
            let mut mtllibs = Vec::new();
            let mut faces = Vec::with_capacity(est * 2);

            let mut idx = 0usize;
            let len = bytes.len();
            while idx < len {
                let line_start = idx;
                while idx < len && bytes[idx] != b'\n' {
                    idx += 1;
                }
                let mut line = &bytes[line_start..idx];
                if idx < len {
                    idx += 1;
                }
                while !line.is_empty() && (line[0] == b' ' || line[0] == b'\t') {
                    line = &line[1..];
                }
                if let Some(&b'\r') = line.last() {
                    line = &line[..line.len() - 1];
                }
                if line.len() < 3 {
                    continue;
                }

                if line[0] == b'v' && (line[1] == b' ' || line[1] == b'\t') {
                    let mut p = 2usize;
                    if let (Some(tx), Some(ty), Some(tz)) = (
                        next_ws_token(line, &mut p),
                        next_ws_token(line, &mut p),
                        next_ws_token(line, &mut p),
                    ) {
                        let x = parse_f32_bytes(tx).unwrap_or(0.0);
                        let y = parse_f32_bytes(ty).unwrap_or(0.0);
                        let z = parse_f32_bytes(tz).unwrap_or(0.0);
                        positions.push(Vec3::new(x, y, z));

                        if let (Some(tr), Some(tg), Some(tb)) = (
                            next_ws_token(line, &mut p),
                            next_ws_token(line, &mut p),
                            next_ws_token(line, &mut p),
                        ) {
                            if !has_colors {
                                has_colors = true;
                                colors.resize(positions.len() - 1, [0.8, 0.8, 0.8]);
                            }
                            colors.push([
                                parse_f32_bytes(tr).unwrap_or(0.8),
                                parse_f32_bytes(tg).unwrap_or(0.8),
                                parse_f32_bytes(tb).unwrap_or(0.8),
                            ]);
                        } else if has_colors {
                            colors.push([0.8, 0.8, 0.8]);
                        }
                    }
                } else if line[0] == b'v' && line[1] == b't' && (line[2] == b' ' || line[2] == b'\t')
                {
                    let mut p = 3usize;
                    if let (Some(tu), Some(tv)) =
                        (next_ws_token(line, &mut p), next_ws_token(line, &mut p))
                    {
                        uvs.push([
                            parse_f32_bytes(tu).unwrap_or(0.0),
                            parse_f32_bytes(tv).unwrap_or(0.0),
                        ]);
                    }
                } else if line[0] == b'f' && (line[1] == b' ' || line[1] == b'\t') {
                    let mut p = 2usize;
                    let mut raw_face = Vec::with_capacity(4);
                    while let Some(tok) = next_ws_token(line, &mut p) {
                        let mut parts = tok.split(|&c| c == b'/');
                        if let Some(v_tok) = parts.next() {
                            if let Some(raw_v) = parse_i64_bytes(v_tok) {
                                let raw_vt = parts.next().and_then(|vt_tok| {
                                    if vt_tok.is_empty() {
                                        None
                                    } else {
                                        parse_i64_bytes(vt_tok)
                                    }
                                });
                                raw_face.push((raw_v, raw_vt));
                            }
                        }
                    }
                    if raw_face.len() >= 3 {
                        faces.push((positions.len(), uvs.len(), raw_face));
                    }
                } else if line.starts_with(b"mtllib ") || line.starts_with(b"mtllib\t") {
                    if let Ok(s) = std::str::from_utf8(&line[7..]) {
                        let trimmed = s.trim();
                        if !trimmed.is_empty() {
                            mtllibs.push(trimmed.to_string());
                        }
                    }
                }
            }

            ObjChunkOut {
                positions,
                colors,
                has_colors,
                uvs,
                mtllibs,
                faces,
            }
        })
        .collect();

    let total_verts: usize = chunks.iter().map(|c| c.positions.len()).sum();
    let total_uvs: usize = chunks.iter().map(|c| c.uvs.len()).sum();
    let total_faces: usize = chunks.iter().map(|c| c.faces.len()).sum();
    let any_colors = chunks.iter().any(|c| c.has_colors);

    if total_verts == 0 || total_faces == 0 {
        return Err("OBJ file contains no valid geometry.".into());
    }

    let mut positions = Vec::with_capacity(total_verts);
    let mut uvs = Vec::with_capacity(total_uvs);
    let mut mtllibs = Vec::new();
    let mut colors = if any_colors {
        Some(Vec::with_capacity(total_verts))
    } else {
        None
    };
    let mut chunk_v_offsets = Vec::with_capacity(chunks.len());
    let mut chunk_vt_offsets = Vec::with_capacity(chunks.len());
    for c in &chunks {
        chunk_v_offsets.push(positions.len());
        chunk_vt_offsets.push(uvs.len());
        positions.extend_from_slice(&c.positions);
        uvs.extend_from_slice(&c.uvs);
        mtllibs.extend(c.mtllibs.iter().cloned());
        if let Some(dst_c) = &mut colors {
            if c.has_colors && c.colors.len() == c.positions.len() {
                dst_c.extend_from_slice(&c.colors);
            } else {
                dst_c.resize(dst_c.len() + c.positions.len(), [0.8, 0.8, 0.8]);
            }
        }
    }

    let vlen_total = positions.len() as i64;
    let vtlen_total = uvs.len() as i64;
    let has_uvs = vtlen_total > 0;
    let mut faces = Vec::with_capacity(total_faces);
    let mut face_uvs = if has_uvs {
        Vec::with_capacity(total_faces)
    } else {
        Vec::new()
    };
    let mut any_face_uv = false;

    for (ci, c) in chunks.into_iter().enumerate() {
        let base_v = chunk_v_offsets[ci] as i64;
        let base_vt = chunk_vt_offsets[ci] as i64;
        for (local_v, local_vt, raw_face) in c.faces {
            let vlen_here = base_v + local_v as i64;
            let vtlen_here = base_vt + local_vt as i64;
            let mut face = Vec::with_capacity(raw_face.len());
            let mut fuv = if has_uvs {
                Vec::with_capacity(raw_face.len())
            } else {
                Vec::new()
            };
            for (raw_v, raw_vt) in raw_face {
                let idx = if raw_v > 0 { raw_v - 1 } else { vlen_here + raw_v };
                if idx >= 0 && idx < vlen_total {
                    face.push(idx as u32);
                    if has_uvs {
                        let uv_idx = if let Some(rvt) = raw_vt {
                            let u_i = if rvt > 0 { rvt - 1 } else { vtlen_here + rvt };
                            if u_i >= 0 && u_i < vtlen_total {
                                any_face_uv = true;
                                u_i as u32
                            } else {
                                0
                            }
                        } else {
                            0
                        };
                        fuv.push(uv_idx);
                    }
                }
            }
            if face.len() >= 3 {
                faces.push(face);
                if has_uvs {
                    face_uvs.push(fuv);
                }
            }
        }
    }

    let mut mesh = PolyMesh::new(positions, faces);
    mesh.colors = colors;
    if has_uvs && any_face_uv {
        mesh.uvs = uvs;
        mesh.face_uvs = face_uvs;
    }

    let mtl_paths = find_mtl_pbr_textures(path, &mtllibs);
    let pbr = PbrTextureSet {
        albedo: mtl_paths.albedo.and_then(|tp| load_texture_image(&tp).ok()).map(Arc::new),
        normal: mtl_paths.normal.and_then(|tp| load_texture_image(&tp).ok()).map(Arc::new),
        ao: mtl_paths.ao.and_then(|tp| load_texture_image(&tp).ok()).map(Arc::new),
        roughness: mtl_paths.roughness.and_then(|tp| load_texture_image(&tp).ok()).map(Arc::new),
        metallic: mtl_paths.metallic.and_then(|tp| load_texture_image(&tp).ok()).map(Arc::new),
    };
    Ok((mesh, pbr))
}

fn load_stl(path: &Path) -> Result<PolyMesh, String> {
    let mut data = Vec::new();
    File::open(path)
        .and_then(|mut f| f.read_to_end(&mut data))
        .map_err(|e| format!("Failed to read STL: {}", e))?;

    if data.len() < 84 {
        return Err("STL file too small.".into());
    }

    // Check binary STL size match first
    let tri_count = u32::from_le_bytes([data[80], data[81], data[82], data[83]]) as usize;
    let expected_bin_len = 84usize.saturating_add(tri_count.saturating_mul(50));
    let is_binary = data.len() == expected_bin_len || !data.starts_with(b"solid");

    let mut positions = Vec::with_capacity(if is_binary { tri_count / 2 } else { 1024 });
    let mut faces = Vec::with_capacity(if is_binary { tri_count } else { 1024 });
    let mut vert_map: FxHashMap<(i64, i64, i64), u32> =
        FxHashMap::with_capacity_and_hasher(if is_binary { tri_count / 2 } else { 1024 }, Default::default());
    let quant = 1e4f64;

    let mut add_vert = |p: Vec3| -> u32 {
        let key = (
            (p.x as f64 * quant).round() as i64,
            (p.y as f64 * quant).round() as i64,
            (p.z as f64 * quant).round() as i64,
        );
        if let Some(&idx) = vert_map.get(&key) {
            idx
        } else {
            let idx = positions.len() as u32;
            positions.push(p);
            vert_map.insert(key, idx);
            idx
        }
    };

    if is_binary {
        let mut off = 84;
        for _ in 0..tri_count {
            if off + 50 > data.len() {
                break;
            }
            // Skip normal (12 bytes), read 3 vertices (36 bytes)
            let read_v = |o: usize| -> Vec3 {
                let x = f32::from_le_bytes(data[o..o + 4].try_into().unwrap());
                let y = f32::from_le_bytes(data[o + 4..o + 8].try_into().unwrap());
                let z = f32::from_le_bytes(data[o + 8..o + 12].try_into().unwrap());
                Vec3::new(x, y, z)
            };
            let v0 = add_vert(read_v(off + 12));
            let v1 = add_vert(read_v(off + 24));
            let v2 = add_vert(read_v(off + 36));
            if v0 != v1 && v1 != v2 && v2 != v0 {
                faces.push(vec![v0, v1, v2]);
            }
            off += 50;
        }
    } else {
        let text = String::from_utf8_lossy(&data);
        let mut cur_tri = Vec::with_capacity(3);
        for line in text.lines() {
            let t = line.trim();
            if let Some(rest) = t.strip_prefix("vertex ") {
                let parts: Vec<&str> = rest.split_whitespace().collect();
                if parts.len() >= 3 {
                    let p = Vec3::new(
                        parts[0].parse().unwrap_or(0.0),
                        parts[1].parse().unwrap_or(0.0),
                        parts[2].parse().unwrap_or(0.0),
                    );
                    cur_tri.push(add_vert(p));
                    if cur_tri.len() == 3 {
                        if cur_tri[0] != cur_tri[1] && cur_tri[1] != cur_tri[2] && cur_tri[2] != cur_tri[0] {
                            faces.push(cur_tri.clone());
                        }
                        cur_tri.clear();
                    }
                }
            }
        }
    }

    if positions.is_empty() || faces.is_empty() {
        return Err("STL file contains no valid triangles.".into());
    }
    Ok(PolyMesh::new(positions, faces))
}

#[derive(Clone, Copy)]
enum PlyType {
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    F32,
    F64,
}

impl PlyType {
    fn from_str(s: &str) -> Option<Self> {
        match s {
            "char" | "int8" => Some(Self::I8),
            "uchar" | "uint8" => Some(Self::U8),
            "short" | "int16" => Some(Self::I16),
            "ushort" | "uint16" => Some(Self::U16),
            "int" | "int32" => Some(Self::I32),
            "uint" | "uint32" => Some(Self::U32),
            "float" | "float32" => Some(Self::F32),
            "double" | "float64" => Some(Self::F64),
            _ => None,
        }
    }

    fn read_le(&self, data: &[u8], off: &mut usize) -> Result<f64, String> {
        let rem = data.len().saturating_sub(*off);
        match self {
            Self::I8 => {
                if rem < 1 { return Err("Unexpected EOF in PLY".into()); }
                let v = data[*off] as i8 as f64;
                *off += 1;
                Ok(v)
            }
            Self::U8 => {
                if rem < 1 { return Err("Unexpected EOF in PLY".into()); }
                let v = data[*off] as f64;
                *off += 1;
                Ok(v)
            }
            Self::I16 => {
                if rem < 2 { return Err("Unexpected EOF in PLY".into()); }
                let v = i16::from_le_bytes(data[*off..*off + 2].try_into().unwrap()) as f64;
                *off += 2;
                Ok(v)
            }
            Self::U16 => {
                if rem < 2 { return Err("Unexpected EOF in PLY".into()); }
                let v = u16::from_le_bytes(data[*off..*off + 2].try_into().unwrap()) as f64;
                *off += 2;
                Ok(v)
            }
            Self::I32 => {
                if rem < 4 { return Err("Unexpected EOF in PLY".into()); }
                let v = i32::from_le_bytes(data[*off..*off + 4].try_into().unwrap()) as f64;
                *off += 4;
                Ok(v)
            }
            Self::U32 => {
                if rem < 4 { return Err("Unexpected EOF in PLY".into()); }
                let v = u32::from_le_bytes(data[*off..*off + 4].try_into().unwrap()) as f64;
                *off += 4;
                Ok(v)
            }
            Self::F32 => {
                if rem < 4 { return Err("Unexpected EOF in PLY".into()); }
                let v = f32::from_le_bytes(data[*off..*off + 4].try_into().unwrap()) as f64;
                *off += 4;
                Ok(v)
            }
            Self::F64 => {
                if rem < 8 { return Err("Unexpected EOF in PLY".into()); }
                let v = f64::from_le_bytes(data[*off..*off + 8].try_into().unwrap());
                *off += 8;
                Ok(v)
            }
        }
    }
}

fn load_ply(path: &Path) -> Result<PolyMesh, String> {
    let mut data = Vec::new();
    File::open(path)
        .and_then(|mut f| f.read_to_end(&mut data))
        .map_err(|e| format!("Failed to read PLY: {}", e))?;

    let marker = b"end_header";
    let end_pos = data
        .windows(marker.len())
        .position(|w| w == marker)
        .ok_or_else(|| "Invalid PLY header (missing end_header)".to_string())?;
    let mut body_start = end_pos + marker.len();
    while body_start < data.len() && (data[body_start] == b'\r' || data[body_start] == b'\n') {
        body_start += 1;
    }

    let header = String::from_utf8_lossy(&data[..end_pos]);
    let mut is_ascii = true;
    let mut vert_count = 0usize;
    let mut face_count = 0usize;
    let mut in_vertex = false;
    let mut in_face = false;
    let mut vert_props: Vec<(String, PlyType)> = Vec::new();
    let mut face_count_type = PlyType::U8;
    let mut face_idx_type = PlyType::I32;

    for line in header.lines() {
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.is_empty() {
            continue;
        }
        match parts[0] {
            "format" => {
                if parts.get(1) == Some(&"binary_little_endian") {
                    is_ascii = false;
                } else if parts.get(1) == Some(&"binary_big_endian") {
                    return Err("Big-endian binary PLY is not supported yet; re-save as little-endian or ASCII PLY.".into());
                }
            }
            "element" => {
                in_vertex = parts.get(1) == Some(&"vertex");
                in_face = parts.get(1) == Some(&"face");
                if in_vertex {
                    vert_count = parts.get(2).and_then(|s| s.parse().ok()).unwrap_or(0);
                } else if in_face {
                    face_count = parts.get(2).and_then(|s| s.parse().ok()).unwrap_or(0);
                }
            }
            "property" => {
                if in_vertex && parts.len() >= 3 && parts[1] != "list" {
                    if let Some(ty) = PlyType::from_str(parts[1]) {
                        vert_props.push((parts[2].to_string(), ty));
                    }
                } else if in_face && parts.len() >= 5 && parts[1] == "list" {
                    if let (Some(ct), Some(it)) = (PlyType::from_str(parts[2]), PlyType::from_str(parts[3])) {
                        face_count_type = ct;
                        face_idx_type = it;
                    }
                }
            }
            _ => {}
        }
    }

    let ix = vert_props.iter().position(|(n, _)| n == "x").unwrap_or(0);
    let iy = vert_props.iter().position(|(n, _)| n == "y").unwrap_or(1);
    let iz = vert_props.iter().position(|(n, _)| n == "z").unwrap_or(2);
    let ir = vert_props.iter().position(|(n, _)| n == "red" || n == "r");
    let ig = vert_props.iter().position(|(n, _)| n == "green" || n == "g");
    let ib = vert_props.iter().position(|(n, _)| n == "blue" || n == "b");
    let has_rgb = ir.is_some() && ig.is_some() && ib.is_some();

    let mut positions = Vec::with_capacity(vert_count);
    let mut colors = if has_rgb {
        Some(Vec::with_capacity(vert_count))
    } else {
        None
    };
    let mut faces = Vec::with_capacity(face_count);

    if is_ascii {
        let body = String::from_utf8_lossy(&data[body_start..]);
        let mut lines = body.lines().filter(|l| !l.trim().is_empty());
        for _ in 0..vert_count {
            let line = lines.next().ok_or_else(|| "Truncated ASCII PLY vertices".to_string())?;
            let vals: Vec<f64> = line
                .split_whitespace()
                .filter_map(|s| s.parse::<f64>().ok())
                .collect();
            if vals.len() < 3 {
                continue;
            }
            positions.push(Vec3::new(vals[ix] as f32, vals[iy] as f32, vals[iz] as f32));
            if let (Some(cvec), Some(r), Some(g), Some(b)) = (&mut colors, ir, ig, ib) {
                let scale = if matches!(vert_props[r].1, PlyType::U8) { 1.0 / 255.0 } else { 1.0 };
                cvec.push([
                    (vals[r] * scale) as f32,
                    (vals[g] * scale) as f32,
                    (vals[b] * scale) as f32,
                ]);
            }
        }
        for _ in 0..face_count {
            if let Some(line) = lines.next() {
                let vals: Vec<u32> = line
                    .split_whitespace()
                    .filter_map(|s| s.parse::<u32>().ok())
                    .collect();
                if let Some(&cnt) = vals.first() {
                    let cnt = cnt as usize;
                    if cnt >= 3 && vals.len() >= 1 + cnt {
                        faces.push(vals[1..1 + cnt].to_vec());
                    }
                }
            }
        }
    } else {
        let mut off = body_start;
        let mut vals = vec![0.0f64; vert_props.len()];
        for _ in 0..vert_count {
            for (i, (_, ty)) in vert_props.iter().enumerate() {
                vals[i] = ty.read_le(&data, &mut off)?;
            }
            positions.push(Vec3::new(vals[ix] as f32, vals[iy] as f32, vals[iz] as f32));
            if let (Some(cvec), Some(r), Some(g), Some(b)) = (&mut colors, ir, ig, ib) {
                let scale = if matches!(vert_props[r].1, PlyType::U8) { 1.0 / 255.0 } else { 1.0 };
                cvec.push([
                    (vals[r] * scale) as f32,
                    (vals[g] * scale) as f32,
                    (vals[b] * scale) as f32,
                ]);
            }
        }
        for _ in 0..face_count {
            let cnt = face_count_type.read_le(&data, &mut off)? as usize;
            let mut face = Vec::with_capacity(cnt);
            for _ in 0..cnt {
                let idx = face_idx_type.read_le(&data, &mut off)? as u32;
                face.push(idx);
            }
            if face.len() >= 3 {
                faces.push(face);
            }
        }
    }

    if positions.is_empty() || faces.is_empty() {
        return Err("PLY file contains no valid mesh faces.".into());
    }
    let mut mesh = PolyMesh::new(positions, faces);
    mesh.colors = colors;
    Ok(mesh)
}

fn gltf_image_to_rgba(img: &gltf::image::Data) -> Option<TextureImage> {
    let w = img.width;
    let h = img.height;
    if w == 0 || h == 0 {
        return None;
    }
    let rgba = match img.format {
        gltf::image::Format::R8G8B8A8 => img.pixels.clone(),
        gltf::image::Format::R8G8B8 => {
            let mut out = Vec::with_capacity((w * h * 4) as usize);
            for c in img.pixels.chunks_exact(3) {
                out.extend_from_slice(&[c[0], c[1], c[2], 255]);
            }
            out
        }
        gltf::image::Format::R8 => {
            let mut out = Vec::with_capacity((w * h * 4) as usize);
            for &g in &img.pixels {
                out.extend_from_slice(&[g, g, g, 255]);
            }
            out
        }
        gltf::image::Format::R8G8 => {
            let mut out = Vec::with_capacity((w * h * 4) as usize);
            for c in img.pixels.chunks_exact(2) {
                out.extend_from_slice(&[c[0], c[0], c[0], c[1]]);
            }
            out
        }
        _ => return None,
    };
    Some(TextureImage {
        width: w,
        height: h,
        rgba,
    })
}

#[derive(Default)]
struct GltfTexIndices {
    albedo: Option<usize>,
    normal: Option<usize>,
    ao: Option<usize>,
    metallic_roughness: Option<usize>,
}

fn load_gltf_with_pbr(path: &Path) -> Result<(PolyMesh, PbrTextureSet), String> {
    let (doc, buffers, images) =
        gltf::import(path).map_err(|e| format!("Failed to import GLB/glTF: {}", e))?;

    let mut positions = Vec::new();
    let mut colors = Vec::new();
    let mut has_colors = false;
    let mut uvs = Vec::new();
    let mut has_uvs = false;
    let mut faces = Vec::new();
    let mut face_uvs = Vec::new();
    let mut tex_idxs = GltfTexIndices::default();

    #[allow(clippy::too_many_arguments)]
    fn visit_node(
        node: gltf::Node,
        parent_mat: Mat4,
        buffers: &[gltf::buffer::Data],
        positions: &mut Vec<Vec3>,
        colors: &mut Vec<[f32; 3]>,
        has_colors: &mut bool,
        uvs: &mut Vec<[f32; 2]>,
        has_uvs: &mut bool,
        faces: &mut Vec<Vec<u32>>,
        face_uvs: &mut Vec<Vec<u32>>,
        tex_idxs: &mut GltfTexIndices,
    ) {
        let local = Mat4::from_cols_array_2d(&node.transform().matrix());
        let world = parent_mat * local;

        if let Some(mesh) = node.mesh() {
            for prim in mesh.primitives() {
                let mat = prim.material();
                let pbr_mr = mat.pbr_metallic_roughness();
                if tex_idxs.albedo.is_none() {
                    if let Some(info) = pbr_mr.base_color_texture() {
                        tex_idxs.albedo = Some(info.texture().source().index());
                    }
                }
                if tex_idxs.normal.is_none() {
                    if let Some(info) = mat.normal_texture() {
                        tex_idxs.normal = Some(info.texture().source().index());
                    }
                }
                if tex_idxs.ao.is_none() {
                    if let Some(info) = mat.occlusion_texture() {
                        tex_idxs.ao = Some(info.texture().source().index());
                    }
                }
                if tex_idxs.metallic_roughness.is_none() {
                    if let Some(info) = pbr_mr.metallic_roughness_texture() {
                        tex_idxs.metallic_roughness = Some(info.texture().source().index());
                    }
                }
                let reader = prim.reader(|b| Some(&buffers[b.index()]));
                let base = positions.len() as u32;
                let uv_base = uvs.len() as u32;
                if let Some(iter) = reader.read_positions() {
                    let mut count = 0usize;
                    for p in iter {
                        positions.push(world.transform_point3(Vec3::from_array(p)));
                        count += 1;
                    }
                    if let Some(c_iter) = reader.read_colors(0) {
                        *has_colors = true;
                        for c in c_iter.into_rgb_f32() {
                            colors.push(c);
                        }
                    } else {
                        for _ in 0..count {
                            colors.push([0.8, 0.8, 0.8]);
                        }
                    }
                    if let Some(uv_iter) = reader.read_tex_coords(0) {
                        *has_uvs = true;
                        for uv in uv_iter.into_f32() {
                            // Convert glTF V-down -> OBJ/Blender V-up!
                            uvs.push([uv[0], 1.0 - uv[1]]);
                        }
                    } else {
                        for _ in 0..count {
                            uvs.push([0.0, 0.0]);
                        }
                    }
                    if let Some(indices) = reader.read_indices() {
                        let idxs: Vec<u32> = indices.into_u32().collect();
                        for tri in idxs.chunks_exact(3) {
                            faces.push(vec![base + tri[0], base + tri[1], base + tri[2]]);
                            face_uvs.push(vec![
                                uv_base + tri[0],
                                uv_base + tri[1],
                                uv_base + tri[2],
                            ]);
                        }
                    } else {
                        for i in (0..count as u32).step_by(3) {
                            if i + 2 < count as u32 {
                                faces.push(vec![base + i, base + i + 1, base + i + 2]);
                                face_uvs.push(vec![uv_base + i, uv_base + i + 1, uv_base + i + 2]);
                            }
                        }
                    }
                }
            }
        }

        for child in node.children() {
            visit_node(
                child,
                world,
                buffers,
                positions,
                colors,
                has_colors,
                uvs,
                has_uvs,
                faces,
                face_uvs,
                tex_idxs,
            );
        }
    }

    if let Some(scene) = doc.default_scene().or_else(|| doc.scenes().next()) {
        for node in scene.nodes() {
            visit_node(
                node,
                Mat4::IDENTITY,
                &buffers,
                &mut positions,
                &mut colors,
                &mut has_colors,
                &mut uvs,
                &mut has_uvs,
                &mut faces,
                &mut face_uvs,
                &mut tex_idxs,
            );
        }
    }

    if positions.is_empty() || faces.is_empty() {
        return Err("GLB/glTF file contains no valid meshes.".into());
    }
    let mut mesh = PolyMesh::new(positions, faces);
    if has_colors && colors.len() == mesh.positions.len() {
        mesh.colors = Some(colors);
    }
    if has_uvs && !uvs.is_empty() {
        mesh.uvs = uvs;
        mesh.face_uvs = face_uvs;
    }

    let get_img = |idx: Option<usize>| -> Option<TextureImage> {
        idx.and_then(|i| images.get(i)).and_then(gltf_image_to_rgba)
    };
    let albedo = get_img(tex_idxs.albedo.or(if !images.is_empty() { Some(0) } else { None })).map(Arc::new);
    let normal = get_img(tex_idxs.normal).map(Arc::new);
    let ao = get_img(tex_idxs.ao).map(|img| Arc::new(img.extract_channel_as_gray(0)));
    let (roughness, metallic) = if let Some(mr) = get_img(tex_idxs.metallic_roughness) {
        (
            Some(Arc::new(mr.extract_channel_as_gray(1))),
            Some(Arc::new(mr.extract_channel_as_gray(2))),
        )
    } else {
        (None, None)
    };

    Ok((
        mesh,
        PbrTextureSet {
            albedo,
            normal,
            ao,
            roughness,
            metallic,
        },
    ))
}

fn save_obj(mesh: &PolyMesh, pbr: &PbrTextureSet, path: &Path) -> Result<(), String> {
    let file = File::create(path).map_err(|e| format!("Failed to create OBJ: {}", e))?;
    let mut w = BufWriter::new(file);
    writeln!(w, "# Exported by SmartQuad Studio").map_err(|e| e.to_string())?;

    let has_uvs = mesh.has_uvs();
    if has_uvs && !pbr.is_empty() {
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("SmartQuad");
        let dir = path.parent().unwrap_or_else(|| Path::new("."));
        let mtl_name = format!("{}.mtl", stem);

        let mut mtl = String::from(
            "# SmartQuad Studio PBR Material\nnewmtl SmartQuadMat\nKa 1.0 1.0 1.0\nKd 1.0 1.0 1.0\nKs 0.05 0.05 0.05\nd 1.0\nillum 2\n",
        );

        if let Some(tex) = &pbr.albedo {
            let fname = format!("{}_albedo.png", stem);
            std::fs::write(dir.join(&fname), tex.encode_png()?)
                .map_err(|e| format!("Failed to save albedo PNG: {}", e))?;
            mtl.push_str(&format!("map_Kd {}\n", fname));
        }
        if let Some(tex) = &pbr.normal {
            let fname = format!("{}_normal.png", stem);
            std::fs::write(dir.join(&fname), tex.encode_png()?)
                .map_err(|e| format!("Failed to save normal PNG: {}", e))?;
            mtl.push_str(&format!("norm {}\nmap_Bump {}\n", fname, fname));
        }
        if let Some(tex) = &pbr.ao {
            let fname = format!("{}_ao.png", stem);
            std::fs::write(dir.join(&fname), tex.encode_png()?)
                .map_err(|e| format!("Failed to save AO PNG: {}", e))?;
            mtl.push_str(&format!("map_Ao {}\n", fname));
        }
        if let Some(tex) = &pbr.roughness {
            let fname = format!("{}_roughness.png", stem);
            std::fs::write(dir.join(&fname), tex.encode_png()?)
                .map_err(|e| format!("Failed to save roughness PNG: {}", e))?;
            mtl.push_str(&format!("map_Pr {}\n", fname));
        }
        if let Some(tex) = &pbr.metallic {
            let fname = format!("{}_metallic.png", stem);
            std::fs::write(dir.join(&fname), tex.encode_png()?)
                .map_err(|e| format!("Failed to save metallic PNG: {}", e))?;
            mtl.push_str(&format!("map_Pm {}\n", fname));
        }

        std::fs::write(dir.join(&mtl_name), mtl)
            .map_err(|e| format!("Failed to save MTL: {}", e))?;

        writeln!(w, "mtllib {}", mtl_name).map_err(|e| e.to_string())?;
        writeln!(w, "usemtl SmartQuadMat").map_err(|e| e.to_string())?;
    }

    for (i, p) in mesh.positions.iter().enumerate() {
        if let Some(cols) = &mesh.colors {
            let c = cols[i];
            writeln!(
                w,
                "v {:.6} {:.6} {:.6} {:.4} {:.4} {:.4}",
                p.x, p.y, p.z, c[0], c[1], c[2]
            )
            .map_err(|e| e.to_string())?;
        } else {
            writeln!(w, "v {:.6} {:.6} {:.6}", p.x, p.y, p.z).map_err(|e| e.to_string())?;
        }
    }
    if has_uvs {
        for uv in &mesh.uvs {
            writeln!(w, "vt {:.6} {:.6}", uv[0], uv[1]).map_err(|e| e.to_string())?;
        }
    }
    for (fi, f) in mesh.faces.iter().enumerate() {
        write!(w, "f").map_err(|e| e.to_string())?;
        if has_uvs {
            let fuv = &mesh.face_uvs[fi];
            for (k, &vi) in f.iter().enumerate() {
                let uvi = fuv.get(k).copied().unwrap_or(0);
                write!(w, " {}/{}", vi + 1, uvi + 1).map_err(|e| e.to_string())?;
            }
        } else {
            for &vi in f {
                write!(w, " {}", vi + 1).map_err(|e| e.to_string())?;
            }
        }
        writeln!(w).map_err(|e| e.to_string())?;
    }
    w.flush().map_err(|e| e.to_string())
}

fn save_ply(mesh: &PolyMesh, path: &Path) -> Result<(), String> {
    let file = File::create(path).map_err(|e| format!("Failed to create PLY: {}", e))?;
    let mut w = BufWriter::new(file);
    writeln!(w, "ply").map_err(|e| e.to_string())?;
    writeln!(w, "format ascii 1.0").map_err(|e| e.to_string())?;
    writeln!(w, "element vertex {}", mesh.positions.len()).map_err(|e| e.to_string())?;
    writeln!(w, "property float x\nproperty float y\nproperty float z").map_err(|e| e.to_string())?;
    if mesh.colors.is_some() {
        writeln!(w, "property uchar red\nproperty uchar green\nproperty uchar blue")
            .map_err(|e| e.to_string())?;
    }
    writeln!(w, "element face {}", mesh.faces.len()).map_err(|e| e.to_string())?;
    writeln!(w, "property list uchar int vertex_indices").map_err(|e| e.to_string())?;
    writeln!(w, "end_header").map_err(|e| e.to_string())?;

    for (i, p) in mesh.positions.iter().enumerate() {
        if let Some(cols) = &mesh.colors {
            let c = cols[i];
            writeln!(
                w,
                "{:.6} {:.6} {:.6} {} {} {}",
                p.x,
                p.y,
                p.z,
                (c[0].clamp(0.0, 1.0) * 255.0) as u8,
                (c[1].clamp(0.0, 1.0) * 255.0) as u8,
                (c[2].clamp(0.0, 1.0) * 255.0) as u8
            )
            .map_err(|e| e.to_string())?;
        } else {
            writeln!(w, "{:.6} {:.6} {:.6}", p.x, p.y, p.z).map_err(|e| e.to_string())?;
        }
    }
    for f in &mesh.faces {
        write!(w, "{}", f.len()).map_err(|e| e.to_string())?;
        for &vi in f {
            write!(w, " {}", vi).map_err(|e| e.to_string())?;
        }
        writeln!(w).map_err(|e| e.to_string())?;
    }
    w.flush().map_err(|e| e.to_string())
}

fn save_glb(mesh: &PolyMesh, pbr: &PbrTextureSet, path: &Path) -> Result<(), String> {
    let v_normals = mesh.compute_vertex_normals();
    let has_uvs = mesh.has_uvs();

    // Build seam-split glTF vertex arrays (with V-flipped TEXCOORD_0 when UVs exist)
    let mut out_pos: Vec<Vec3> = Vec::with_capacity(mesh.positions.len());
    let mut out_norm: Vec<Vec3> = Vec::with_capacity(mesh.positions.len());
    let mut out_uv: Vec<[f32; 2]> = Vec::new();
    let mut out_idx: Vec<u32> = Vec::with_capacity(mesh.faces.len() * 6);

    if has_uvs {
        out_uv.reserve(mesh.positions.len());
        let mut pair_map: FxHashMap<(u32, u32), u32> =
            FxHashMap::with_capacity_and_hasher(mesh.positions.len(), Default::default());
        let mut get_rv = |vi: u32, uvi: u32| -> u32 {
            if let Some(&id) = pair_map.get(&(vi, uvi)) {
                id
            } else {
                let id = out_pos.len() as u32;
                out_pos.push(mesh.positions[vi as usize]);
                out_norm.push(v_normals[vi as usize]);
                let uv = mesh.uvs.get(uvi as usize).copied().unwrap_or([0.0, 0.0]);
                out_uv.push([uv[0], 1.0 - uv[1]]); // OBJ V-up -> glTF V-down!
                pair_map.insert((vi, uvi), id);
                id
            }
        };
        for (fi, f) in mesh.faces.iter().enumerate() {
            if f.len() < 3 {
                continue;
            }
            let fuv = &mesh.face_uvs[fi];
            let uv_at = |k: usize| fuv.get(k).copied().unwrap_or(0);
            let v0 = get_rv(f[0], uv_at(0));
            for i in 1..(f.len() - 1) {
                out_idx.push(v0);
                out_idx.push(get_rv(f[i], uv_at(i)));
                out_idx.push(get_rv(f[i + 1], uv_at(i + 1)));
            }
        }
    } else {
        out_pos = mesh.positions.clone();
        out_norm = v_normals;
        for f in &mesh.faces {
            if f.len() < 3 {
                continue;
            }
            for i in 1..(f.len() - 1) {
                out_idx.extend_from_slice(&[f[0], f[i], f[i + 1]]);
            }
        }
    }

    let (mn, mx) = mesh.bbox();
    let mut bin: Vec<u8> = Vec::new();

    let pos_offset = 0usize;
    for p in &out_pos {
        bin.extend_from_slice(&p.x.to_le_bytes());
        bin.extend_from_slice(&p.y.to_le_bytes());
        bin.extend_from_slice(&p.z.to_le_bytes());
    }
    let pos_len = bin.len() - pos_offset;

    let norm_offset = bin.len();
    for n in &out_norm {
        bin.extend_from_slice(&n.x.to_le_bytes());
        bin.extend_from_slice(&n.y.to_le_bytes());
        bin.extend_from_slice(&n.z.to_le_bytes());
    }
    let norm_len = bin.len() - norm_offset;

    let idx_offset = bin.len();
    for &idx in &out_idx {
        bin.extend_from_slice(&idx.to_le_bytes());
    }
    let idx_len = bin.len() - idx_offset;

    let mut buffer_views = vec![
        serde_json::json!({ "buffer": 0, "byteOffset": pos_offset, "byteLength": pos_len, "target": 34962 }),
        serde_json::json!({ "buffer": 0, "byteOffset": norm_offset, "byteLength": norm_len, "target": 34962 }),
        serde_json::json!({ "buffer": 0, "byteOffset": idx_offset, "byteLength": idx_len, "target": 34963 }),
    ];
    let mut accessors = vec![
        serde_json::json!({
            "bufferView": 0, "componentType": 5126, "count": out_pos.len(), "type": "VEC3",
            "min": [mn.x, mn.y, mn.z], "max": [mx.x, mx.y, mx.z]
        }),
        serde_json::json!({
            "bufferView": 1, "componentType": 5126, "count": out_norm.len(), "type": "VEC3"
        }),
        serde_json::json!({
            "bufferView": 2, "componentType": 5125, "count": out_idx.len(), "type": "SCALAR"
        }),
    ];
    let mut attributes = serde_json::json!({ "POSITION": 0, "NORMAL": 1 });

    if has_uvs {
        while bin.len() % 4 != 0 {
            bin.push(0);
        }
        let uv_offset = bin.len();
        for uv in &out_uv {
            bin.extend_from_slice(&uv[0].to_le_bytes());
            bin.extend_from_slice(&uv[1].to_le_bytes());
        }
        let uv_len = bin.len() - uv_offset;
        let bv_idx = buffer_views.len();
        let acc_idx = accessors.len();
        buffer_views.push(serde_json::json!({
            "buffer": 0, "byteOffset": uv_offset, "byteLength": uv_len, "target": 34962
        }));
        accessors.push(serde_json::json!({
            "bufferView": bv_idx, "componentType": 5126, "count": out_uv.len(), "type": "VEC2"
        }));
        attributes["TEXCOORD_0"] = serde_json::json!(acc_idx);
    }

    let mut prim_obj = serde_json::json!({
        "attributes": attributes,
        "indices": 2,
        "mode": 4
    });

    let mut root = serde_json::json!({
        "asset": { "version": "2.0", "generator": "SmartQuad Studio" },
        "scene": 0,
        "scenes": [{ "nodes": [0] }],
        "nodes": [{ "mesh": 0, "name": "SmartQuad_Result" }],
    });

    if has_uvs && !pbr.is_empty() {
        let mut images_json: Vec<serde_json::Value> = Vec::new();
        let mut textures_json: Vec<serde_json::Value> = Vec::new();

        let mut push_png_tex = |tex: &TextureImage| -> Result<usize, String> {
            let png_bytes = tex.encode_png()?;
            while bin.len() % 4 != 0 {
                bin.push(0);
            }
            let img_offset = bin.len();
            bin.extend_from_slice(&png_bytes);
            let img_bv_idx = buffer_views.len();
            buffer_views.push(serde_json::json!({
                "buffer": 0, "byteOffset": img_offset, "byteLength": png_bytes.len()
            }));
            let tex_idx = textures_json.len();
            images_json.push(serde_json::json!({
                "bufferView": img_bv_idx,
                "mimeType": "image/png"
            }));
            textures_json.push(serde_json::json!({ "sampler": 0, "source": tex_idx }));
            Ok(tex_idx)
        };

        let mut pbr_mr = serde_json::json!({
            "metallicFactor": if pbr.metallic.is_some() { 1.0 } else { 0.0 },
            "roughnessFactor": if pbr.roughness.is_some() { 1.0 } else { 0.58 }
        });
        let mut mat_obj = serde_json::json!({
            "name": "SmartQuadMat"
        });

        if let Some(alb) = &pbr.albedo {
            let idx = push_png_tex(alb)?;
            pbr_mr["baseColorTexture"] = serde_json::json!({ "index": idx });
        }
        if let Some(nrm) = &pbr.normal {
            let idx = push_png_tex(nrm)?;
            mat_obj["normalTexture"] = serde_json::json!({ "index": idx, "scale": 1.0 });
        }
        if let Some(ao) = &pbr.ao {
            let idx = push_png_tex(ao)?;
            mat_obj["occlusionTexture"] = serde_json::json!({ "index": idx, "strength": 1.0 });
        }
        if pbr.roughness.is_some() || pbr.metallic.is_some() {
            // Pack standard glTF 2.0 metallicRoughnessTexture (G = roughness, B = metallic)
            let base = pbr.roughness.as_ref().or(pbr.metallic.as_ref()).unwrap();
            let (w, h) = (base.width, base.height);
            let mut mr_rgba = vec![255u8; (w as usize) * (h as usize) * 4];
            for y in 0..h {
                for x in 0..w {
                    let u = (x as f32 + 0.5) / (w as f32);
                    let v = 1.0 - (y as f32 + 0.5) / (h as f32);
                    let g = pbr
                        .roughness
                        .as_ref()
                        .map(|r| r.sample_uv(u, v)[0])
                        .unwrap_or(148);
                    let b = pbr
                        .metallic
                        .as_ref()
                        .map(|m| m.sample_uv(u, v)[0])
                        .unwrap_or(0);
                    let o = ((y * w + x) as usize) * 4;
                    mr_rgba[o] = 255;
                    mr_rgba[o + 1] = g;
                    mr_rgba[o + 2] = b;
                    mr_rgba[o + 3] = 255;
                }
            }
            let mr_tex = TextureImage {
                width: w,
                height: h,
                rgba: mr_rgba,
            };
            let idx = push_png_tex(&mr_tex)?;
            pbr_mr["metallicRoughnessTexture"] = serde_json::json!({ "index": idx });
        }

        mat_obj["pbrMetallicRoughness"] = pbr_mr;
        prim_obj["material"] = serde_json::json!(0);
        root["images"] = serde_json::json!(images_json);
        root["samplers"] = serde_json::json!([{
            "magFilter": 9729,
            "minFilter": 9987,
            "wrapS": 10497,
            "wrapT": 10497
        }]);
        root["textures"] = serde_json::json!(textures_json);
        root["materials"] = serde_json::json!([mat_obj]);
    }

    while bin.len() % 4 != 0 {
        bin.push(0);
    }

    root["meshes"] = serde_json::json!([{ "primitives": [prim_obj] }]);
    root["buffers"] = serde_json::json!([{ "byteLength": bin.len() }]);
    root["bufferViews"] = serde_json::json!(buffer_views);
    root["accessors"] = serde_json::json!(accessors);

    let mut json_bytes = serde_json::to_vec(&root).map_err(|e| e.to_string())?;
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(b' ');
    }

    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut file = File::create(path).map_err(|e| format!("Failed to create GLB: {}", e))?;
    file.write_all(b"glTF").map_err(|e| e.to_string())?;
    file.write_all(&2u32.to_le_bytes()).map_err(|e| e.to_string())?;
    file.write_all(&(total_len as u32).to_le_bytes()).map_err(|e| e.to_string())?;
    file.write_all(&(json_bytes.len() as u32).to_le_bytes()).map_err(|e| e.to_string())?;
    file.write_all(b"JSON").map_err(|e| e.to_string())?;
    file.write_all(&json_bytes).map_err(|e| e.to_string())?;
    file.write_all(&(bin.len() as u32).to_le_bytes()).map_err(|e| e.to_string())?;
    file.write_all(b"BIN\0").map_err(|e| e.to_string())?;
    file.write_all(&bin).map_err(|e| e.to_string())
}

/// Built-in procedural test meshes (used only by automated Rust unit tests).
#[cfg(test)]
pub fn generate_demo_mesh(preset: &str) -> PolyMesh {
    match preset {
        "torus_knot" => make_torus_knot(140, 32),
        "hard_surface" => make_beveled_mechanical_block(48),
        _ => make_organic_sculpt(84, 56),
    }
}

#[cfg(test)]
fn make_torus_knot(u_seg: usize, v_seg: usize) -> PolyMesh {
    let p = 2.0f32;
    let q = 3.0f32;
    let tube_r = 0.36f32;
    let mut positions = Vec::with_capacity(u_seg * v_seg);
    let mut faces = Vec::with_capacity(u_seg * v_seg * 2);

    let knot_pt = |t: f32| -> Vec3 {
        let r = 1.0 + 0.42 * (q * t).cos();
        Vec3::new(r * (p * t).cos(), (q * t).sin() * 0.48, r * (p * t).sin())
    };

    for i in 0..u_seg {
        let t = (i as f32 / u_seg as f32) * std::f32::consts::TAU;
        let c = knot_pt(t);
        let c_next = knot_pt(t + 0.002);
        let tang = (c_next - c).normalize();
        let up = if tang.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
        let b = tang.cross(up).normalize();
        let n = b.cross(tang).normalize();

        for j in 0..v_seg {
            let phi = (j as f32 / v_seg as f32) * std::f32::consts::TAU;
            // Subtle organic ridge along tube
            let r_mod = tube_r * (1.0 + 0.14 * (4.0 * phi + 3.0 * t).cos());
            let pt = c + (n * phi.cos() + b * phi.sin()) * r_mod;
            positions.push(pt);
        }
    }

    for i in 0..u_seg {
        let ni = (i + 1) % u_seg;
        for j in 0..v_seg {
            let nj = (j + 1) % v_seg;
            let a = (i * v_seg + j) as u32;
            let b = (ni * v_seg + j) as u32;
            let c = (ni * v_seg + nj) as u32;
            let d = (i * v_seg + nj) as u32;
            faces.push(vec![a, b, c]);
            faces.push(vec![a, c, d]);
        }
    }

    PolyMesh::new(positions, faces)
}

#[cfg(test)]
fn make_organic_sculpt(lon: usize, lat: usize) -> PolyMesh {
    let mut positions = Vec::new();
    let mut faces = Vec::new();

    // Sculpted organic head/creature-like form with sharp brow/cheek ridges and flat forehead
    let eval = |dir: Vec3| -> Vec3 {
        let mut p = dir;
        p.x *= 0.86;
        p.y *= 1.18;
        p.z *= 0.96;
        // Jaw taper
        if p.y < 0.0 {
            let k = (-p.y).clamp(0.0, 1.0);
            p.x *= 1.0 - 0.32 * k * k;
        }
        // Brow ridge + cheekbones + nose bridge
        let brow = (-(p.y - 0.25).powi(2) * 28.0).exp() * p.z.max(0.0).powf(1.5);
        let nose = (-p.x * p.x * 55.0 - (p.y + 0.05).powi(2) * 14.0).exp() * p.z.max(0.0);
        let cheek = (-(p.x.abs() - 0.42).powi(2) * 18.0 - (p.y + 0.08).powi(2) * 20.0).exp()
            * p.z.max(0.0);
        let eye_socket = (-(p.x.abs() - 0.28).powi(2) * 35.0 - (p.y - 0.08).powi(2) * 45.0).exp()
            * p.z.max(0.0);
        let ridge = 0.06 * (p.x * 5.0).sin() * (p.y * 4.0).cos() * (-p.z).max(0.0);
        p + dir * (0.14 * brow + 0.24 * nose + 0.11 * cheek - 0.15 * eye_socket + ridge)
    };

    positions.push(eval(Vec3::Y));
    for iy in 1..lat {
        let theta = (iy as f32 / lat as f32) * std::f32::consts::PI;
        let st = theta.sin();
        let ct = theta.cos();
        for ix in 0..lon {
            let phi = (ix as f32 / lon as f32) * std::f32::consts::TAU;
            let dir = Vec3::new(st * phi.cos(), ct, st * phi.sin());
            positions.push(eval(dir));
        }
    }
    let south = positions.len() as u32;
    positions.push(eval(-Vec3::Y));

    for ix in 0..lon {
        let nx = (ix + 1) % lon;
        faces.push(vec![0, (1 + nx) as u32, (1 + ix) as u32]);
    }
    for iy in 0..(lat - 2) {
        let r0 = 1 + iy * lon;
        let r1 = 1 + (iy + 1) * lon;
        for ix in 0..lon {
            let nx = (ix + 1) % lon;
            let a = (r0 + ix) as u32;
            let b = (r0 + nx) as u32;
            let c = (r1 + nx) as u32;
            let d = (r1 + ix) as u32;
            faces.push(vec![a, b, c]);
            faces.push(vec![a, c, d]);
        }
    }
    let last_row = 1 + (lat - 2) * lon;
    for ix in 0..lon {
        let nx = (ix + 1) % lon;
        faces.push(vec![south, (last_row + ix) as u32, (last_row + nx) as u32]);
    }

    PolyMesh::new(positions, faces)
}

#[cfg(test)]
fn make_beveled_mechanical_block(res: usize) -> PolyMesh {
    // High-res triangulated cube-sphere projected onto a superellipsoid / chamfered housing
    let mut positions = Vec::new();
    let mut faces = Vec::new();
    let mut vert_map: FxHashMap<(i32, i32, i32), u32> = FxHashMap::default();

    let eval_housing = |u: Vec3| -> Vec3 {
        // Superellipsoid (crisp flat planes + tight beveled edges!) + top stepped boss
        let p = 8.0f32;
        let denom = (u.x.abs().powf(p) + u.y.abs().powf(p) + u.z.abs().powf(p)).powf(1.0 / p);
        let mut pt = u / denom.max(1e-5);
        pt.x *= 1.35;
        pt.y *= 0.85;
        pt.z *= 1.05;
        // Raised cylindrical boss on top face
        let r_xz = (pt.x * pt.x + pt.z * pt.z).sqrt();
        if pt.y > 0.6 && r_xz < 0.58 {
            let step = ((0.58 - r_xz) / 0.08).clamp(0.0, 1.0);
            pt.y += 0.32 * step * step * (3.0 - 2.0 * step);
        }
        // Recessed groove along front
        if pt.z > 0.8 && pt.y.abs() < 0.25 && pt.x.abs() < 0.9 {
            let gx = ((0.9 - pt.x.abs()) / 0.08).clamp(0.0, 1.0);
            let gy = ((0.25 - pt.y.abs()) / 0.06).clamp(0.0, 1.0);
            pt.z -= 0.16 * gx * gy;
        }
        pt
    };

    let mut add = |p: Vec3| -> u32 {
        let k = (
            (p.x * 1e4).round() as i32,
            (p.y * 1e4).round() as i32,
            (p.z * 1e4).round() as i32,
        );
        if let Some(&idx) = vert_map.get(&k) {
            idx
        } else {
            let idx = positions.len() as u32;
            positions.push(p);
            vert_map.insert(k, idx);
            idx
        }
    };

    let cube_faces: [(Vec3, Vec3, Vec3); 6] = [
        (Vec3::X, Vec3::Y, Vec3::Z),
        (-Vec3::X, Vec3::Y, -Vec3::Z),
        (Vec3::Y, -Vec3::Z, Vec3::X),
        (-Vec3::Y, Vec3::Z, Vec3::X),
        (Vec3::Z, Vec3::Y, -Vec3::X),
        (-Vec3::Z, Vec3::Y, Vec3::X),
    ];

    for (n, u_axis, v_axis) in cube_faces {
        let mut grid = vec![vec![0u32; res + 1]; res + 1];
        for i in 0..=res {
            let fu = (i as f32 / res as f32) * 2.0 - 1.0;
            for j in 0..=res {
                let fv = (j as f32 / res as f32) * 2.0 - 1.0;
                let dir = (n + u_axis * fu + v_axis * fv).normalize();
                grid[i][j] = add(eval_housing(dir));
            }
        }
        for i in 0..res {
            for j in 0..res {
                let a = grid[i][j];
                let b = grid[i + 1][j];
                let c = grid[i + 1][j + 1];
                let d = grid[i][j + 1];
                faces.push(vec![a, b, c]);
                faces.push(vec![a, c, d]);
            }
        }
    }

    PolyMesh::new(positions, faces)
}
