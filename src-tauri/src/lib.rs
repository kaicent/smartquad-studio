pub mod engine;

use crate::engine::adaptive::{
    adaptive_quad_3to1_refine, project_onto_bvh, relax_and_project_mesh,
    transfer_vertex_colors_from_bvh,
};
use crate::engine::analyze::{
    build_heatmap_preview, compute_curvature_and_pinch_skeleton, compute_normal_cluster_patches,
    extract_edge_chains,
};
use crate::engine::bvh::SurfaceBvh;
use crate::engine::field_quad::{intrinsic_field_quad_remesh, untangle_folded_quads};
use crate::engine::gpu::{self, HardwareInfo};
use crate::engine::heal::{heal_scan_mesh, HealOptions};
use crate::engine::io::{load_mesh_with_pbr, load_texture_image, save_mesh_with_pbr};
use crate::engine::mesh::{PbrTextureSet, PolyMesh};
use crate::engine::minimal::{
    detect_sharp_vertices, minimum_auto_remesh, snap_cage_to_fitted_planes,
};
use crate::engine::pillowing::pillow_unified_feature_loops;
use crate::engine::remesh::{
    field_aligned_quad_remesh, midpoint_pure_quad_subdivide, pole_drift_ribbon_polish,
    smooth_and_project_stroke, snap_and_pin_mesh_to_guides, snap_mesh_to_guides, solid_wrap_remesh,
};
use crate::engine::shapes::{
    analyze_mesh_shapes, analyze_mesh_shapes_with_detail, flatten_small_bumps_universal,
    project_shape_preview_to_full_mesh, MeshStyle, ShapeAnalysis, ShapeSummary,
};
use crate::engine::uv::{
    auto_unwrap_smart_uvs, bake_pbr_maps, transfer_uvs_from_bvh, PbrBakeOptions,
};
use glam::Vec3;
use rustc_hash::FxHashSet;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;
use tauri::ipc::Response;
use tauri::{AppHandle, Emitter, State};

/// Fast ~90k analysis proxy used internally ONLY for instant curvature/patch detection on huge scans.
/// The 3D viewport ALWAYS renders 100% full native detail (never a preview proxy).
const ANALYZE_PROXY_THRESHOLD: usize = 120_000;
const ANALYZE_PROXY_TARGET: usize = 90_000;
const SOURCE_WIRE_LIMIT: usize = 80_000;

/// Background-built BVH slot so mesh import shows full detail immediately while BVH warms up in parallel!
struct LazyBvh {
    slot: Mutex<Option<Arc<SurfaceBvh>>>,
    cvar: Condvar,
}

impl LazyBvh {
    fn new_empty() -> Arc<Self> {
        Arc::new(Self {
            slot: Mutex::new(None),
            cvar: Condvar::new(),
        })
    }

    fn set(&self, bvh: Arc<SurfaceBvh>) {
        let mut guard = self.slot.lock().unwrap();
        *guard = Some(bvh);
        self.cvar.notify_all();
    }

    fn wait(&self) -> Arc<SurfaceBvh> {
        let mut guard = self.slot.lock().unwrap();
        while guard.is_none() {
            guard = self.cvar.wait(guard).unwrap();
        }
        Arc::clone(guard.as_ref().unwrap())
    }
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct TextureStatus {
    has_source_uvs: bool,
    has_source_texture: bool,
    has_source_normal: bool,
    has_source_ao: bool,
    has_source_roughness: bool,
    has_source_metallic: bool,
    source_width: u32,
    source_height: u32,
    has_result_uvs: bool,
    has_result_texture: bool,
    has_result_normal: bool,
    has_result_ao: bool,
    has_result_roughness: bool,
    has_result_metallic: bool,
    result_width: u32,
    result_height: u32,
    result_is_baked: bool,
}

struct SourceAsset {
    name: String,
    mesh: Arc<PolyMesh>,
    is_watertight: bool,
    open_edges: usize,
    non_manifold_edges: usize,
    pbr: Mutex<PbrTextureSet>,
    analyze_mesh: Arc<Mutex<Option<Arc<PolyMesh>>>>,
    shape_summary: Arc<Mutex<Option<ShapeSummary>>>,
    bvh: Arc<LazyBvh>,
}

/// Optional intermediate remeshed cage promoted for multi-pass workflows (e.g. Pass 1: 6.76M -> 1.5M
/// clean quads, Pass 2: 1.5M -> Minimum Auto Zero-Waste) while `AppState::source` stays locked to
/// the original highest-res scan + 8K textures for High-to-Low PBR baking & detail projection!
struct WorkingBase {
    mesh: Arc<PolyMesh>,
    is_watertight: bool,
    open_edges: usize,
    non_manifold_edges: usize,
    analyze_mesh: Arc<Mutex<Option<Arc<PolyMesh>>>>,
    shape_summary: Arc<Mutex<Option<ShapeSummary>>>,
    bvh: Arc<LazyBvh>,
    pass_number: u32,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct WorkingBaseInfo {
    active: bool,
    pass_number: u32,
    base_faces: usize,
    base_is_watertight: bool,
    high_res_name: String,
    high_res_faces: usize,
}

struct AppState {
    source: Mutex<Option<SourceAsset>>,
    working_base: Mutex<Option<WorkingBase>>,
    base_result: Mutex<Option<PolyMesh>>,
    base_guide_pinned: Mutex<Option<Vec<bool>>>,
    result: Mutex<Option<PolyMesh>>,
    result_pbr: Mutex<PbrTextureSet>,
    result_is_baked: Mutex<bool>,
    cancel_flag: Arc<AtomicBool>,
}

impl Default for AppState {
    fn default() -> Self {
        Self {
            source: Mutex::new(None),
            working_base: Mutex::new(None),
            base_result: Mutex::new(None),
            base_guide_pinned: Mutex::new(None),
            result: Mutex::new(None),
            result_pbr: Mutex::new(PbrTextureSet::default()),
            result_is_baked: Mutex::new(false),
            cancel_flag: Arc::new(AtomicBool::new(false)),
        }
    }
}

fn build_texture_status(state: &AppState) -> TextureStatus {
    let src_guard = state.source.lock().unwrap();
    let res_guard = state.result.lock().unwrap();
    let res_pbr = state.result_pbr.lock().unwrap();
    let is_baked = *state.result_is_baked.lock().unwrap();

    let (
        has_source_uvs,
        has_source_texture,
        has_source_normal,
        has_source_ao,
        has_source_roughness,
        has_source_metallic,
        source_width,
        source_height,
    ) = if let Some(src) = src_guard.as_ref() {
        let sp = src.pbr.lock().unwrap();
        let (sw, sh) = sp.any_dimensions();
        (
            src.mesh.has_uvs(),
            sp.albedo.is_some(),
            sp.normal.is_some(),
            sp.ao.is_some(),
            sp.roughness.is_some(),
            sp.metallic.is_some(),
            sw,
            sh,
        )
    } else {
        (false, false, false, false, false, false, 0, 0)
    };

    let has_result_uvs = res_guard.as_ref().map(|m| m.has_uvs()).unwrap_or(false);
    let (result_width, result_height) = res_pbr.any_dimensions();

    TextureStatus {
        has_source_uvs,
        has_source_texture,
        has_source_normal,
        has_source_ao,
        has_source_roughness,
        has_source_metallic,
        source_width,
        source_height,
        has_result_uvs,
        has_result_texture: res_pbr.albedo.is_some(),
        has_result_normal: res_pbr.normal.is_some(),
        has_result_ao: res_pbr.ao.is_some(),
        has_result_roughness: res_pbr.roughness.is_some(),
        has_result_metallic: res_pbr.metallic.is_some(),
        result_width,
        result_height,
        result_is_baked: is_baked,
    }
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct ProgressEvent {
    progress: f32,
    step_num: usize,
    total_steps: usize,
    detail: String,
    elapsed_secs: f32,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct HeatmapParams {
    method: String,
    pinch_angle: f32,
    steep_angle: f32,
    organic_sensitivity: f32,
    ribbon_width: f32,
    patch_angle: f32,
    #[serde(default)]
    detail_threshold: f32,
}

fn default_min_detail() -> f32 {
    0.5
}

fn default_texture_mode() -> String {
    "reuse".to_string()
}

fn default_bake_res() -> u32 {
    2048
}

fn default_true() -> bool {
    true
}

fn default_ao_samples() -> u32 {
    16
}

#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct RemeshParams {
    method: String, // "smart_auto" | "minimum_auto" | "adaptive_3to1" | "ribbon_first" | "normal_patch"
    solver: String, // "auto" | "field_aligned" | "direct_exact" | "solid_wrap"
    target_faces: usize,
    #[serde(default = "default_min_detail")]
    min_detail_level: f32,
    #[serde(default)]
    min_max_faces: Option<usize>,
    #[serde(default)]
    detail_threshold: f32,
    #[serde(default = "default_texture_mode")]
    texture_mode: String, // "reuse" | "bake" | "none"
    #[serde(default = "default_bake_res")]
    bake_resolution: u32,
    #[serde(default = "default_true")]
    bake_normal: bool,
    #[serde(default)]
    bake_ao: bool,
    #[serde(default = "default_ao_samples")]
    ao_samples: u32,
    #[serde(default)]
    multiply_ao_into_albedo: bool,
    draft_mode: bool,
    use_symmetry: bool,
    pinch_angle: f32,
    steep_angle: f32,
    organic_sensitivity: f32,
    adaptive_passes: usize,
    adaptive_density_cap: f32,
    #[allow(dead_code)]
    ribbon_width: f32,
    patch_angle: f32,
    patch_adaptive_refine: bool,
    heal_scan_mesh: bool,
    single_solid_only: bool,
    close_scan_holes: bool,
    lock_sharp_loops: bool,
    preserve_boundary: bool,
    guide_strokes: Vec<Vec<[f32; 3]>>,
    guide_snap_strength: f32,
    relax_iterations: usize,
    relax_factor: f32,
    pin_relax_boundaries: bool,
    detail_projection: bool,
    micro_detail_levels: usize,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct LivePolishParams {
    relax_iterations: usize,
    relax_factor: f32,
    pin_relax_boundaries: bool,
    detail_projection: bool,
    micro_detail_levels: usize,
}

fn emit_progress(
    app: &AppHandle,
    t0: Instant,
    progress: f32,
    step_num: usize,
    total_steps: usize,
    detail: impl Into<String>,
) {
    let _ = app.emit(
        "remesh-progress",
        ProgressEvent {
            progress: progress.clamp(0.0, 1.0),
            step_num,
            total_steps,
            detail: detail.into(),
            elapsed_secs: t0.elapsed().as_secs_f32(),
        },
    );
}

#[tauri::command]
async fn load_mesh_file(
    app: AppHandle,
    path: String,
    state: State<'_, AppState>,
) -> Result<Response, String> {
    let path_buf = PathBuf::from(&path);
    let name = path_buf
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("ScanMesh")
        .to_string();
    let app_handle = app.clone();

    let (asset_name, mesh_arc, is_wt, open_e, nm_e, pbr_set, binary) =
        tauri::async_runtime::spawn_blocking(move || {
            let t0 = Instant::now();
            emit_progress(&app_handle, t0, 0.25, 1, 2, format!("Reading {} (parallel)...", name));
            let (mesh, pbr) = load_mesh_with_pbr(&path_buf)?;

            emit_progress(
                &app_handle,
                t0,
                0.75,
                2,
                2,
                format!("Uploading 100% full detail ({} faces) to viewport...", mesh.faces.len()),
            );
            let (full_health, full_poles) = mesh.analyze_health_and_poles_opts(mesh.faces.len() <= 150_000);
            let is_wt = full_health.is_watertight;
            let open_e = full_health.open_edges;
            let nm_e = full_health.non_manifold_edges;
            let include_wire = mesh.faces.len() <= SOURCE_WIRE_LIMIT;
            let binary = mesh.pack_binary_render_mesh(
                &name,
                Some(full_health),
                Some(full_poles),
                false,
                include_wire,
                None,
            );

            emit_progress(&app_handle, t0, 1.0, 2, 2, "Loaded!");
            Ok::<_, String>((name, Arc::new(mesh), is_wt, open_e, nm_e, pbr, binary))
        })
        .await
        .map_err(|e| format!("Task join error: {}", e))??;

    // Immediately kick off parallel BVH + analysis proxy + automatic shape fitting in the background
    // so the full-detail mesh appears on screen right away (Blender-style)!
    let lazy_bvh = LazyBvh::new_empty();
    let analyze_slot: Arc<Mutex<Option<Arc<PolyMesh>>>> = Arc::new(Mutex::new(None));
    let shape_slot: Arc<Mutex<Option<ShapeSummary>>> = Arc::new(Mutex::new(None));
    {
        let mesh_bg = Arc::clone(&mesh_arc);
        let bvh_bg = Arc::clone(&lazy_bvh);
        let analyze_bg = Arc::clone(&analyze_slot);
        let shape_bg = Arc::clone(&shape_slot);
        let app_bg = app.clone();
        tauri::async_runtime::spawn_blocking(move || {
            let bvh = Arc::new(SurfaceBvh::build(&mesh_bg));
            bvh_bg.set(bvh);
            let target_for_shapes: Arc<PolyMesh> = if mesh_bg.faces.len() > ANALYZE_PROXY_THRESHOLD
            {
                let proxy = Arc::new(mesh_bg.build_display_proxy(ANALYZE_PROXY_TARGET));
                *analyze_bg.lock().unwrap() = Some(Arc::clone(&proxy));
                proxy
            } else {
                Arc::clone(&mesh_bg)
            };
            let analysis = analyze_mesh_shapes(&target_for_shapes, false);
            *shape_bg.lock().unwrap() = Some(analysis.summary.clone());
            let _ = app_bg.emit("shape-analysis-ready", &analysis.summary);
        });
    }

    *state.source.lock().unwrap() = Some(SourceAsset {
        name: asset_name,
        mesh: mesh_arc,
        is_watertight: is_wt,
        open_edges: open_e,
        non_manifold_edges: nm_e,
        pbr: Mutex::new(pbr_set),
        analyze_mesh: analyze_slot,
        shape_summary: shape_slot,
        bvh: lazy_bvh,
    });
    *state.working_base.lock().unwrap() = None;
    *state.base_result.lock().unwrap() = None;
    *state.base_guide_pinned.lock().unwrap() = None;
    *state.result.lock().unwrap() = None;
    *state.result_pbr.lock().unwrap() = PbrTextureSet::default();
    *state.result_is_baked.lock().unwrap() = false;

    Ok(Response::new(binary))
}

#[tauri::command]
async fn promote_result_to_working_base(
    app: AppHandle,
    state: State<'_, AppState>,
) -> Result<WorkingBaseInfo, String> {
    let (res_mesh, high_res_name, high_res_faces, next_pass) = {
        let src_guard = state.source.lock().unwrap();
        let src = src_guard
            .as_ref()
            .ok_or_else(|| "Load a high-res source mesh first.".to_string())?;
        let res_guard = state.result.lock().unwrap();
        let res = res_guard
            .as_ref()
            .ok_or_else(|| "Run a remesh pass first before promoting the result as a working base.".to_string())?;
        let prev_pass = state
            .working_base
            .lock()
            .unwrap()
            .as_ref()
            .map(|w| w.pass_number)
            .unwrap_or(1);
        (
            res.clone(),
            src.name.clone(),
            src.mesh.faces.len(),
            prev_pass + 1,
        )
    };

    let (mesh_arc, is_wt, open_e, nm_e, base_faces) =
        tauri::async_runtime::spawn_blocking(move || {
            let (h, _) = res_mesh.analyze_health_and_poles_opts(false);
            let faces = res_mesh.faces.len();
            (
                Arc::new(res_mesh),
                h.is_watertight,
                h.open_edges,
                h.non_manifold_edges,
                faces,
            )
        })
        .await
        .map_err(|e| format!("Promote working base error: {}", e))?;

    let lazy_bvh = LazyBvh::new_empty();
    let analyze_slot: Arc<Mutex<Option<Arc<PolyMesh>>>> = Arc::new(Mutex::new(None));
    let shape_slot: Arc<Mutex<Option<ShapeSummary>>> = Arc::new(Mutex::new(None));
    {
        let mesh_bg = Arc::clone(&mesh_arc);
        let bvh_bg = Arc::clone(&lazy_bvh);
        let analyze_bg = Arc::clone(&analyze_slot);
        let shape_bg = Arc::clone(&shape_slot);
        let app_bg = app.clone();
        tauri::async_runtime::spawn_blocking(move || {
            let bvh = Arc::new(SurfaceBvh::build(&mesh_bg));
            bvh_bg.set(bvh);
            let target_for_shapes: Arc<PolyMesh> =
                if mesh_bg.faces.len() > ANALYZE_PROXY_THRESHOLD {
                    let proxy = Arc::new(mesh_bg.build_display_proxy(ANALYZE_PROXY_TARGET));
                    *analyze_bg.lock().unwrap() = Some(Arc::clone(&proxy));
                    proxy
                } else {
                    Arc::clone(&mesh_bg)
                };
            let analysis = analyze_mesh_shapes(&target_for_shapes, false);
            *shape_bg.lock().unwrap() = Some(analysis.summary.clone());
            let _ = app_bg.emit("shape-analysis-ready", &analysis.summary);
        });
    }

    *state.working_base.lock().unwrap() = Some(WorkingBase {
        mesh: mesh_arc,
        is_watertight: is_wt,
        open_edges: open_e,
        non_manifold_edges: nm_e,
        analyze_mesh: analyze_slot,
        shape_summary: shape_slot,
        bvh: lazy_bvh,
        pass_number: next_pass,
    });

    Ok(WorkingBaseInfo {
        active: true,
        pass_number: next_pass,
        base_faces,
        base_is_watertight: is_wt,
        high_res_name,
        high_res_faces,
    })
}

#[tauri::command]
fn reset_working_base(app: AppHandle, state: State<'_, AppState>) -> Result<WorkingBaseInfo, String> {
    *state.working_base.lock().unwrap() = None;
    let src_guard = state.source.lock().unwrap();
    let src = src_guard
        .as_ref()
        .ok_or_else(|| "No source mesh loaded.".to_string())?;
    if let Some(summary) = src.shape_summary.lock().unwrap().clone() {
        let _ = app.emit("shape-analysis-ready", &summary);
    }
    Ok(WorkingBaseInfo {
        active: false,
        pass_number: 1,
        base_faces: src.mesh.faces.len(),
        base_is_watertight: src.is_watertight,
        high_res_name: src.name.clone(),
        high_res_faces: src.mesh.faces.len(),
    })
}

#[tauri::command]
async fn compute_heatmap_preview(
    params: HeatmapParams,
    state: State<'_, AppState>,
) -> Result<Response, String> {
    let (mesh, analyze_slot) = {
        let wb_guard = state.working_base.lock().unwrap();
        if let Some(wb) = wb_guard.as_ref() {
            (Arc::clone(&wb.mesh), Arc::clone(&wb.analyze_mesh))
        } else {
            let guard = state.source.lock().unwrap();
            let src = guard
                .as_ref()
                .ok_or_else(|| "Load a mesh first.".to_string())?;
            (Arc::clone(&src.mesh), Arc::clone(&src.analyze_mesh))
        }
    };

    let binary = tauri::async_runtime::spawn_blocking(move || {
        if params.method == "smart_auto"
            || params.method == "minimum_auto"
            || params.method == "intrinsic_flow"
        {
            let proxy: Arc<PolyMesh> = {
                let g = analyze_slot.lock().unwrap();
                g.as_ref()
                    .map(Arc::clone)
                    .unwrap_or_else(|| {
                        if mesh.faces.len() > ANALYZE_PROXY_THRESHOLD {
                            Arc::new(mesh.build_display_proxy(ANALYZE_PROXY_TARGET))
                        } else {
                            Arc::clone(&mesh)
                        }
                    })
            };
            let analysis = analyze_mesh_shapes_with_detail(&proxy, false, params.detail_threshold);
            project_shape_preview_to_full_mesh(&mesh, &proxy, &analysis).to_binary()
        } else {
            build_heatmap_preview(
                &mesh,
                &params.method,
                params.pinch_angle,
                params.steep_angle,
                params.organic_sensitivity,
                params.ribbon_width,
                params.patch_angle,
            )
            .to_binary()
        }
    })
    .await
    .map_err(|e| format!("Heatmap task failed: {}", e))?;

    Ok(Response::new(binary))
}

#[tauri::command]
fn cancel_remesh(state: State<'_, AppState>) {
    state.cancel_flag.store(true, Ordering::Relaxed);
}

#[tauri::command]
async fn run_remesh(
    app: AppHandle,
    params: RemeshParams,
    state: State<'_, AppState>,
) -> Result<Response, String> {
    let (
        src_name,
        src_mesh,
        src_is_wt,
        src_open_e,
        src_nm_e,
        analyze_slot,
        lazy_bvh,
        pass_number,
        high_res_pbr,
        high_res_lazy_bvh,
        high_res_has_colors,
        high_res_faces,
    ) = {
        let src_guard = state.source.lock().unwrap();
        let high_res = src_guard
            .as_ref()
            .ok_or_else(|| "Load a 3D mesh before remeshing.".to_string())?;
        let hr_pbr = high_res.pbr.lock().unwrap().clone();
        let hr_bvh = Arc::clone(&high_res.bvh);
        let hr_has_colors = high_res.mesh.colors.is_some();
        let hr_faces = high_res.mesh.faces.len();

        let wb_guard = state.working_base.lock().unwrap();
        if let Some(wb) = wb_guard.as_ref() {
            // Multi-Pass Mode: Remesh from clean intermediate Working Base,
            // while keeping Original Highest-Res Scan + 8K textures locked for baking!
            (
                high_res.name.clone(),
                Arc::clone(&wb.mesh),
                wb.is_watertight,
                wb.open_edges,
                wb.non_manifold_edges,
                Arc::clone(&wb.analyze_mesh),
                Arc::clone(&wb.bvh),
                wb.pass_number,
                hr_pbr,
                hr_bvh,
                hr_has_colors,
                hr_faces,
            )
        } else {
            (
                high_res.name.clone(),
                Arc::clone(&high_res.mesh),
                high_res.is_watertight,
                high_res.open_edges,
                high_res.non_manifold_edges,
                Arc::clone(&high_res.analyze_mesh),
                Arc::clone(&high_res.bvh),
                1u32,
                hr_pbr,
                hr_bvh,
                hr_has_colors,
                hr_faces,
            )
        }
    };

    state.cancel_flag.store(false, Ordering::Relaxed);
    let cancel = Arc::clone(&state.cancel_flag);
    let app_handle = app.clone();

    let (base_out, pinned_out, live_out, res_tex_out, res_is_baked, response) =
        tauri::async_runtime::spawn_blocking(move || {
        let t0 = Instant::now();
        let total_steps = 5usize;
        // Wait for active working-base BVH (usually 0ms because it built silently in background!)
        let src_bvh = lazy_bvh.wait();
        // Original highest-res BVH (kept permanently in background for 4K PBR baking & micro detail!)
        let bake_bvh = if pass_number > 1 {
            high_res_lazy_bvh.wait()
        } else {
            Arc::clone(&src_bvh)
        };
        let src_pbr = high_res_pbr;
        let analyze_mesh: Arc<PolyMesh> = {
            let guard = analyze_slot.lock().unwrap();
            guard
                .as_ref()
                .map(Arc::clone)
                .unwrap_or_else(|| Arc::clone(&src_mesh))
        };

        let target_faces = ((params.target_faces.clamp(150, 1_500_000) as f32)
            * if params.draft_mode { 0.5 } else { 1.0 })
            .max(120.0) as usize;

        let guides: Vec<Vec<Vec3>> = params
            .guide_strokes
            .iter()
            .map(|s| s.iter().map(|&p| Vec3::from_array(p)).collect())
            .collect();

        let method_label = match params.method.as_str() {
            "smart_auto" => "Smart Auto",
            "intrinsic_flow" => "Intrinsic Flow",
            "minimum_auto" => "Minimum Auto",
            "adaptive_3to1" => "Adaptive 3-to-1",
            "ribbon_first" => "Ribbon-First",
            "normal_patch" => "Normal-Patches",
            _ => "SmartQuad",
        };

        // --- STEP 1: Optional Fast Scan Healer (uses cached watertightness — ZERO 6M re-scan when clean!) ---
        let mut healed_owned: Option<PolyMesh> = None;
        let mut work_open_e = src_open_e;
        let mut work_nm_e = src_nm_e;
        if params.solver != "solid_wrap" && params.heal_scan_mesh && !src_is_wt {
            emit_progress(
                &app_handle,
                t0,
                0.18,
                1,
                total_steps,
                "Healing scan: welding, removing debris & closing holes...",
            );
            let mut cloned = (*src_mesh).clone();
            heal_scan_mesh(
                &mut cloned,
                &HealOptions {
                    single_solid_only: params.single_solid_only,
                    close_holes: params.close_scan_holes,
                },
                &cancel,
            )?;
            let (h_after, _) = cloned.analyze_health_and_poles_opts(false);
            work_open_e = h_after.open_edges;
            work_nm_e = h_after.non_manifold_edges;
            healed_owned = Some(cloned);
        }
        let work_ref: &PolyMesh = healed_owned.as_ref().unwrap_or(src_mesh.as_ref());

        // --- STEP 2: Unified Dual Feature Extraction (Fuses BOTH Fitted Shapes + Sharp Corners!) ---
        emit_progress(
            &app_handle,
            t0,
            0.30,
            2,
            total_steps,
            match params.method.as_str() {
                "smart_auto" => "Auto-fitting shapes, corners & unified quad-loop regions...",
                "normal_patch" => "Fusing normal patches, fitted shapes & sharp corners...",
                "ribbon_first" => "Fusing Pinch-Skeleton ribbons with fitted shapes...",
                _ => "Analyzing fitted shapes, curvature & Pinch-Skeleton corners...",
            },
        );

        let feat_src: &PolyMesh =
            if healed_owned.is_some() && work_ref.faces.len() <= ANALYZE_PROXY_THRESHOLD {
                work_ref
            } else {
                analyze_mesh.as_ref()
            };

        let mut feature_polylines: Vec<Vec<Vec3>> = guides.clone();
        let mut pinch_polylines: Vec<Vec<Vec3>> = Vec::new();

        // ALWAYS run unified Shape + Corner analysis so ALL methods benefit from BOTH
        // fitted primitives (planes/cylinders/Auto-OBB) AND sharp corners/bevel ridges!
        let analysis =
            analyze_mesh_shapes_with_detail(feat_src, params.use_symmetry, params.detail_threshold);
        let mut patch_count = analysis.primitives.len();
        let _ = app_handle.emit("shape-analysis-ready", &analysis.summary);

        // When Detail Filter > 0%, also pre-flatten `feat_src` BEFORE normal-patch / ribbon / pinch
        // extraction so feature curves completely ignore small scan ripples & cast stamps!
        let filtered_feat_owned: Option<PolyMesh> = if params.detail_threshold > 0.01
            && matches!(
                params.method.as_str(),
                "normal_patch" | "ribbon_first" | "adaptive_3to1"
            ) {
            let mut f_clean = feat_src.clone();
            flatten_small_bumps_universal(&mut f_clean, &analysis, params.detail_threshold, None);
            Some(f_clean)
        } else {
            None
        };
        let feat_ref: &PolyMesh = filtered_feat_owned.as_ref().unwrap_or(feat_src);

        if params.lock_sharp_loops {
            feature_polylines.extend(analysis.auto_guides.iter().cloned());
        }

        if params.method == "normal_patch" {
            let (borders, _, p_cnt) = compute_normal_cluster_patches(feat_ref, params.patch_angle);
            patch_count = p_cnt.max(patch_count);
            if params.lock_sharp_loops {
                feature_polylines.extend(extract_edge_chains(feat_ref, &borders));
            }
        } else if params.method == "ribbon_first" {
            let (pinch, _) = compute_curvature_and_pinch_skeleton(
                feat_ref,
                params.pinch_angle,
                params.steep_angle,
                params.organic_sensitivity,
            );
            pinch_polylines = extract_edge_chains(feat_ref, &pinch);
            if params.lock_sharp_loops {
                feature_polylines.extend(pinch_polylines.clone());
            }
        } else if params.method == "adaptive_3to1" && params.lock_sharp_loops {
            let (pinch, _) = compute_curvature_and_pinch_skeleton(
                feat_ref,
                params.pinch_angle,
                params.steep_angle,
                params.organic_sensitivity,
            );
            feature_polylines.extend(extract_edge_chains(feat_ref, &pinch));
        }

        let smart_analysis: Option<ShapeAnalysis> = Some(analysis);

        if cancel.load(Ordering::Relaxed) {
            return Err("Cancelled by user.".into());
        }

        // Compute style-adapted base cage density so output tightly tracks Target Faces!
        let is_hard_surface_smart = params.method == "smart_auto"
            && matches!(
                smart_analysis.as_ref().map(|a| a.style),
                Some(MeshStyle::HardSurface)
            );
        let base_faces = match params.method.as_str() {
            "smart_auto" => {
                let div = match smart_analysis.as_ref().map(|a| a.style) {
                    // Hard-Surface uses clean orthogonal flow + conformal quad-loop pillowing (~+12–18% quads)
                    // instead of patchy 3-to-1 bevel specks!
                    Some(MeshStyle::HardSurface) => {
                        if params.draft_mode { 1.15 } else { 1.18 }
                    }
                    Some(MeshStyle::Hybrid) => {
                        if params.draft_mode { 1.6 } else { 1.95 }
                    }
                    Some(MeshStyle::Organic) => {
                        if params.draft_mode { 1.6 } else { 1.9 }
                    }
                    Some(MeshStyle::OpenShell) | None => 1.9,
                };
                ((target_faces as f32) / div).max(120.0) as usize
            }
            "adaptive_3to1" => {
                let div = if params.adaptive_passes <= 1 || params.draft_mode {
                    2.35
                } else {
                    3.8
                };
                ((target_faces as f32) / div).max(120.0) as usize
            }
            "normal_patch" if params.patch_adaptive_refine && !params.draft_mode => {
                ((target_faces as f32) / 2.15).max(120.0) as usize
            }
            "ribbon_first" | "normal_patch" if !params.draft_mode => {
                ((target_faces as f32) / 1.16).max(120.0) as usize
            }
            _ => target_faces,
        };
        let _ = is_hard_surface_smart;

        // --- STEP 3: Base Pure-Quad Solve (full-res scan + Auto-OBB Principal-Frame Surface Nets) ---
        let align_frame = smart_analysis.as_ref().and_then(|a| a.principal_frame);
        let hard_surface_mode = matches!(
            smart_analysis.as_ref().map(|a| a.style),
            Some(MeshStyle::HardSurface)
        );
        let style_tag = smart_analysis
            .as_ref()
            .map(|a| format!("{} · {}", method_label, a.summary.style_label))
            .unwrap_or_else(|| method_label.to_string());

        emit_progress(
            &app_handle,
            t0,
            0.48,
            3,
            total_steps,
            format!(
                "Solving base pure-quad cage (~{} faces){}...",
                base_faces,
                if align_frame.is_some() {
                    " [Principal-Frame Aligned]"
                } else {
                    ""
                }
            ),
        );

        let ribbon_weight = if params.method == "smart_auto" {
            match smart_analysis.as_ref().map(|a| a.style) {
                Some(MeshStyle::HardSurface) => 0.92,
                Some(MeshStyle::Hybrid) => 0.85,
                _ => 0.72,
            }
        } else if params.method == "ribbon_first" {
            0.95
        } else {
            0.75
        };
        let keep_borders = if matches!(
            smart_analysis.as_ref().map(|a| a.style),
            Some(MeshStyle::OpenShell)
        ) {
            true
        } else {
            params.preserve_boundary && !(params.heal_scan_mesh && params.close_scan_holes)
        };
        let empty_edges: FxHashSet<(u32, u32)> = FxHashSet::default();

        let want_intrinsic_field =
            params.method == "intrinsic_flow" || params.solver == "intrinsic_field";
        let mut used_intrinsic_field = false;

        // PRE-TOPOLOGY DETAIL FILTER FOR ALL NON-INTRINSIC SOLVERS:
        // Flatten small bumps BEFORE generating topology (Minimum Auto, Smart Auto, Adaptive 3-to-1,
        // Ribbon-First, Normal Patches, Solid-Wrap) so quad density, poles & loops ignore small bumps
        // from the start — while `bake_bvh` stays permanently locked to the original untouched high-res
        // scan for 4K Normal/Albedo/AO baking!
        // (Intrinsic Flow performs this directly after Stage 1 QEM in ~60ms for maximum speed.)
        let (filtered_work_owned, filtered_bvh_owned): (Option<PolyMesh>, Option<Arc<SurfaceBvh>>) =
            if params.detail_threshold > 0.01 && !want_intrinsic_field {
                let sa = smart_analysis.as_ref().unwrap();
                emit_progress(
                    &app_handle,
                    t0,
                    0.42,
                    2,
                    total_steps,
                    format!(
                        "Pre-filtering small bumps (< {}%) before building topology...",
                        (params.detail_threshold * 100.0).round() as u32
                    ),
                );
                let mut clean_base = if work_ref.faces.len() > 260_000 && work_nm_e == 0 {
                    // Simplify huge manifold scans to ~220k tris first so bilateral smoothing operates
                    // at true macro bump scale and BVH rebuild stays instant (< 0.2s)!
                    crate::engine::direct_quad::fast_parallel_qem_simplify(
                        work_ref,
                        Some(220_000),
                        0.0025,
                        24.0f32.to_radians(),
                        44.0,
                        &cancel,
                    )
                } else {
                    work_ref.clone()
                };
                let (sh_v, co_v) = detect_sharp_vertices(&clean_base, 34.0f32.to_radians());
                let sharp_pin: Vec<bool> = sh_v
                    .iter()
                    .zip(co_v.iter())
                    .map(|(&s, &c)| s || c)
                    .collect();
                flatten_small_bumps_universal(
                    &mut clean_base,
                    sa,
                    params.detail_threshold,
                    Some(&sharp_pin),
                );
                let fbvh = Arc::new(SurfaceBvh::build(&clean_base));
                (Some(clean_base), Some(fbvh))
            } else {
                (None, None)
            };

        let topo_work_ref: &PolyMesh = filtered_work_owned.as_ref().unwrap_or(work_ref);
        let topo_bvh: &Arc<SurfaceBvh> = filtered_bvh_owned.as_ref().unwrap_or(&src_bvh);

        let (mut quad_mesh, solver_used, mut refined_count) = if params.method == "minimum_auto" {
            let sa = smart_analysis.as_ref().unwrap();
            let eff_detail = if params.draft_mode {
                (params.min_detail_level - 0.25).clamp(0.0, 1.0)
            } else {
                params.min_detail_level.clamp(0.0, 1.0)
            };
            emit_progress(
                &app_handle,
                t0,
                0.52,
                3,
                total_steps,
                "Minimum Auto: topology-exact simplification & flat-region collapse...",
            );
            let rep = minimum_auto_remesh(
                topo_work_ref,
                topo_bvh,
                sa,
                &guides,
                eff_detail,
                Some(target_faces),
                params.min_max_faces,
                params.use_symmetry,
                keep_borders,
                &params.solver,
                Some((work_open_e, work_nm_e)),
                &cancel,
            )?;
            let label = if rep.removed_faces > 0 {
                format!(
                    "Minimum Auto · {} (-{} flat quads)",
                    sa.summary.style_label, rep.removed_faces
                )
            } else {
                format!("Minimum Auto · {}", sa.summary.style_label)
            };
            (rep.mesh, label, rep.refined_quads)
        } else if want_intrinsic_field && params.solver != "solid_wrap" {
            let sa = smart_analysis.as_ref().unwrap();
            emit_progress(
                &app_handle,
                t0,
                0.50,
                3,
                total_steps,
                "Intrinsic Flow: filtering small bumps & solving shape/hole/curve quad lattice...",
            );
            match intrinsic_field_quad_remesh(
                work_ref,
                &src_bvh,
                sa,
                &feature_polylines,
                target_faces,
                params.detail_threshold,
                params.use_symmetry,
                &cancel,
            ) {
                Ok(m) if m.faces.len() >= 24 => {
                    used_intrinsic_field = true;
                    (
                        m,
                        format!("Intrinsic Flow · {}", sa.summary.style_label),
                        0,
                    )
                }
                Ok(_) | Err(_) if !cancel.load(Ordering::Relaxed) => {
                    emit_progress(
                        &app_handle,
                        t0,
                        0.60,
                        3,
                        total_steps,
                        "Non-manifold scan detected: engaging Parallel Surface Nets fallback...",
                    );
                    let m = field_aligned_quad_remesh(
                        topo_work_ref,
                        topo_bvh,
                        base_faces,
                        &empty_edges,
                        &feature_polylines,
                        ribbon_weight,
                        params.use_symmetry,
                        keep_borders,
                        align_frame,
                        hard_surface_mode,
                        "field_aligned",
                        Some(work_open_e == 0),
                        &cancel,
                    )?;
                    (
                        m,
                        format!("{} (Surface Nets Fallback)", style_tag),
                        0,
                    )
                }
                Err(e) => return Err(e),
                Ok(m) => (m, format!("Intrinsic Flow · {}", sa.summary.style_label), 0),
            }
        } else if params.solver == "solid_wrap" {
            let m = solid_wrap_remesh(
                topo_work_ref,
                topo_bvh,
                base_faces,
                params.use_symmetry,
                &cancel,
            )?;
            (m, format!("{} (Solid-Wrap)", style_tag), 0)
        } else {
            match field_aligned_quad_remesh(
                topo_work_ref,
                topo_bvh,
                base_faces,
                &empty_edges,
                &feature_polylines,
                ribbon_weight,
                params.use_symmetry,
                keep_borders,
                align_frame,
                hard_surface_mode,
                &params.solver,
                Some(work_open_e == 0),
                &cancel,
            ) {
                Ok(m) if m.faces.len() >= 24 => (m, style_tag.clone(), 0),
                Ok(_) | Err(_) if params.solver == "auto" && !cancel.load(Ordering::Relaxed) => {
                    emit_progress(
                        &app_handle,
                        t0,
                        0.60,
                        3,
                        total_steps,
                        "Anti-Blob Guardrail: engaging Solid-Wrap rescue...",
                    );
                    let m = solid_wrap_remesh(
                        topo_work_ref,
                        topo_bvh,
                        base_faces,
                        params.use_symmetry,
                        &cancel,
                    )?;
                    (m, format!("{} (Solid-Wrap Rescue)", style_tag), 0)
                }
                Err(e) => return Err(e),
                Ok(m) => (m, style_tag, 0),
            }
        };

        if cancel.load(Ordering::Relaxed) {
            return Err("Cancelled by user.".into());
        }

        // --- STEP 4: Method-Specific Out-of-the-Box Topology Stage + Conformal Pure-Quad Loop Pillowing ---
        let used_direct_exact = params.solver == "direct_exact"
            || (params.solver == "auto"
                && crate::engine::direct_quad::has_sharp_cad_features(work_ref));
        let mut pillow_seam_mask: Option<Vec<bool>> = None;

        if params.method == "minimum_auto" || used_intrinsic_field {
            // Already ran complete error-driven or intrinsic 4-RoSy field quadrangulation in Step 3!
        } else if params.method == "smart_auto" {
            let is_hard_surface = matches!(
                smart_analysis.as_ref().map(|a| a.style),
                Some(MeshStyle::HardSurface)
            );
            if is_hard_surface && !used_direct_exact && !params.draft_mode {
                // Hard-Surface / CAD (bevels, bosses, bowls, planes):
                // Skip patchy 3-to-1 corner specks! Run Conformal Pure-Quad Loop Pillowing across
                // BOTH fitted shapes AND sharp corners for continuous flowing quad loops!
                if let Some(sa) = &smart_analysis {
                    emit_progress(
                        &app_handle,
                        t0,
                        0.74,
                        4,
                        total_steps,
                        "Smart Auto: inserting conformal quad loops around shapes & corners...",
                    );
                    let prep = pillow_unified_feature_loops(
                        &mut quad_mesh,
                        topo_bvh,
                        feat_ref,
                        sa,
                        &feature_polylines,
                        true,
                    );
                    refined_count += prep.pillowed_quads;
                    if prep.seam_verts > 0 {
                        pillow_seam_mask = Some(prep.seam_mask);
                    } else if sa.summary.plane_count > 0 {
                        snap_cage_to_fitted_planes(&mut quad_mesh, topo_bvh, sa, src_mesh.bbox_diag());
                    }
                }
            } else {
                // Hybrid / Organic / OpenShell: adaptive 3-to-1 curve refinement + conformal seam loops!
                let (auto_steep, auto_cap) = match smart_analysis.as_ref().map(|a| a.style) {
                    Some(MeshStyle::HardSurface) => (12.0, 0.45),
                    Some(MeshStyle::Hybrid) => (10.5, 0.48),
                    Some(MeshStyle::Organic) => (9.5, 0.52),
                    Some(MeshStyle::OpenShell) | None => (11.0, 0.46),
                };
                emit_progress(
                    &app_handle,
                    t0,
                    0.74,
                    4,
                    total_steps,
                    "Smart Auto: adaptive 3-to-1 curve refinement & shape seam lock...",
                );
                let (next_m, r_cnt) = adaptive_quad_3to1_refine(
                    &quad_mesh,
                    topo_bvh,
                    auto_steep,
                    auto_cap,
                    Some(target_faces),
                    &cancel,
                )?;
                quad_mesh = next_m;
                refined_count += r_cnt;

                if let Some(sa) = &smart_analysis {
                    if !used_direct_exact
                        && !params.draft_mode
                        && params.lock_sharp_loops
                        && sa.region_count >= 2
                        && matches!(sa.style, MeshStyle::Hybrid | MeshStyle::HardSurface)
                    {
                        let prep = pillow_unified_feature_loops(
                            &mut quad_mesh,
                            topo_bvh,
                            feat_ref,
                            sa,
                            &feature_polylines,
                            false,
                        );
                        refined_count += prep.pillowed_quads;
                        if prep.seam_verts > 0 {
                            pillow_seam_mask = Some(prep.seam_mask);
                        }
                    } else if !sa.auto_guides.is_empty() {
                        let s_str = if sa.style == MeshStyle::HardSurface {
                            0.62
                        } else {
                            0.45
                        };
                        snap_mesh_to_guides(&mut quad_mesh, topo_bvh, &sa.auto_guides, s_str);
                    }
                }
            }
        } else if params.method == "adaptive_3to1" {
            let passes = if params.draft_mode {
                1
            } else {
                params.adaptive_passes.clamp(1, 2)
            };
            for p_idx in 0..passes {
                emit_progress(
                    &app_handle,
                    t0,
                    0.68 + (p_idx as f32) * 0.07,
                    4,
                    total_steps,
                    format!(
                        "Adaptive 3-to-1 Pass {}/{}: refining curved quads (keeping flats coarse)...",
                        p_idx + 1,
                        passes
                    ),
                );
                let ang = if p_idx == 0 {
                    params.steep_angle
                } else {
                    params.steep_angle * 1.45
                };
                let frac = if p_idx == 0 {
                    params.adaptive_density_cap
                } else {
                    params.adaptive_density_cap * 0.45
                };
                let pass_budget = if p_idx + 1 == passes {
                    Some((target_faces as f32 * 0.90) as usize)
                } else {
                    Some((target_faces as f32 * 0.62) as usize)
                };
                let (next_m, r_cnt) = adaptive_quad_3to1_refine(
                    &quad_mesh,
                    topo_bvh,
                    ang,
                    frac,
                    pass_budget,
                    &cancel,
                )?;
                quad_mesh = next_m;
                refined_count += r_cnt;
            }
            // Add conformal quad buffer loops along unified shapes + corners so rims & bevels flow cleanly!
            if let Some(sa) = &smart_analysis {
                if !used_direct_exact
                    && !params.draft_mode
                    && params.lock_sharp_loops
                    && sa.region_count >= 2
                {
                    emit_progress(
                        &app_handle,
                        t0,
                        0.82,
                        4,
                        total_steps,
                        "Adaptive 3-to-1: inserting conformal quad loops along shapes & corners...",
                    );
                    let prep = pillow_unified_feature_loops(
                        &mut quad_mesh,
                        topo_bvh,
                        feat_ref,
                        sa,
                        &feature_polylines,
                        hard_surface_mode,
                    );
                    refined_count += prep.pillowed_quads;
                    if prep.seam_verts > 0 {
                        pillow_seam_mask = Some(prep.seam_mask);
                    }
                }
            }
        } else if params.method == "ribbon_first" {
            if let Some(sa) = &smart_analysis {
                if !used_direct_exact
                    && !params.draft_mode
                    && params.lock_sharp_loops
                    && sa.region_count >= 2
                {
                    emit_progress(
                        &app_handle,
                        t0,
                        0.72,
                        4,
                        total_steps,
                        "Ribbon-First: inserting conformal quad loops along shapes & creases...",
                    );
                    let prep = pillow_unified_feature_loops(
                        &mut quad_mesh,
                        topo_bvh,
                        feat_ref,
                        sa,
                        &feature_polylines,
                        hard_surface_mode,
                    );
                    refined_count += prep.pillowed_quads;
                    if prep.seam_verts > 0 {
                        pillow_seam_mask = Some(prep.seam_mask);
                    }
                }
            }
            emit_progress(
                &app_handle,
                t0,
                0.78,
                4,
                total_steps,
                "Ribbon-First: pinning crease ribbons & drifting poles into flat zones...",
            );
            pole_drift_ribbon_polish(
                &mut quad_mesh,
                topo_bvh,
                &pinch_polylines,
                &guides,
                params.guide_snap_strength,
                params.pin_relax_boundaries,
            );
        } else if params.method == "normal_patch" {
            if params.patch_adaptive_refine && !params.draft_mode {
                emit_progress(
                    &app_handle,
                    t0,
                    0.74,
                    4,
                    total_steps,
                    "Normal-Patches: refining curved patches (keeping flat planes coarse)...",
                );
                let (next_m, r_cnt) = adaptive_quad_3to1_refine(
                    &quad_mesh,
                    topo_bvh,
                    params.steep_angle * 1.15,
                    0.45,
                    Some((target_faces as f32 * 0.90) as usize),
                    &cancel,
                )?;
                quad_mesh = next_m;
                refined_count += r_cnt;
            }
            if let Some(sa) = &smart_analysis {
                if !used_direct_exact
                    && !params.draft_mode
                    && params.lock_sharp_loops
                    && sa.region_count >= 2
                {
                    emit_progress(
                        &app_handle,
                        t0,
                        0.82,
                        4,
                        total_steps,
                        "Normal-Patches: inserting conformal quad border loops...",
                    );
                    let prep = pillow_unified_feature_loops(
                        &mut quad_mesh,
                        topo_bvh,
                        feat_ref,
                        sa,
                        &feature_polylines,
                        hard_surface_mode,
                    );
                    refined_count += prep.pillowed_quads;
                    if prep.seam_verts > 0 {
                        pillow_seam_mask = Some(prep.seam_mask);
                    }
                }
            }
        }

        // Snap & LOCK remeshed edge loops firmly onto user-painted guides AND lock pillowed feature loops
        // + sharp creases/corners so Step 5 relaxation & Live Polish NEVER blur clean loops!
        let mut combined_pinned: Option<Vec<bool>> = pillow_seam_mask;

        if !guides.is_empty() && params.guide_snap_strength > 0.0 {
            let gp = snap_and_pin_mesh_to_guides(
                &mut quad_mesh,
                topo_bvh,
                &guides,
                params.guide_snap_strength,
            );
            let mask = combined_pinned.get_or_insert_with(|| vec![false; quad_mesh.positions.len()]);
            for i in 0..mask.len().min(gp.len()) {
                mask[i] |= gp[i];
            }
        }

        if params.lock_sharp_loops {
            let (sharp_v, corner_v) = detect_sharp_vertices(&quad_mesh, 22.0f32.to_radians());
            if sharp_v.iter().any(|&b| b) || corner_v.iter().any(|&b| b) {
                let mask = combined_pinned.get_or_insert_with(|| vec![false; quad_mesh.positions.len()]);
                for i in 0..mask.len().min(sharp_v.len()) {
                    mask[i] |= sharp_v[i] || corner_v[i];
                }
            }
        }
        let guide_pinned = combined_pinned;

        // Save unrelaxed base result + painted guide pin mask for non-destructive live polish!
        let base_result = quad_mesh.clone();

        // --- STEP 5: Live Surface Relax & Detail Projection (keeps painted guide loops LOCKED!) ---
        // Minimum Auto already preserves razor-sharp corners & optimal flat walls,
        // so skip destructive extra relax unless the user adjusts Live Polish manually!
        emit_progress(
            &app_handle,
            t0,
            0.92,
            5,
            total_steps,
            "Applying live surface relax & detail projection...",
        );
        if params.method != "minimum_auto"
            && !used_intrinsic_field
            && params.relax_iterations > 0
            && params.relax_factor > 0.0
        {
            relax_and_project_mesh(
                &mut quad_mesh,
                topo_bvh,
                params.relax_iterations,
                params.relax_factor,
                params.pin_relax_boundaries,
                guide_pinned.as_deref(),
            );
        }
        // Detail projection snaps final vertices cleanly onto the reference surface.
        // When `detail_threshold > 0`, small bumps were ALREADY ignored & flattened BEFORE
        // topology generation (so we project strictly onto the bump-filtered `topo_bvh` — never
        // re-snapping onto ignored bumps — while Step 6 PBR Baking STILL bakes full micro-detail
        // from the untouched original `bake_bvh` into the 4K Normal map!).
        let detail_bvh = if params.detail_threshold > 0.01 {
            topo_bvh
        } else if params.method == "minimum_auto" {
            &src_bvh
        } else {
            &bake_bvh
        };
        if params.detail_threshold > 0.01 {
            if !used_intrinsic_field {
                project_onto_bvh(&mut quad_mesh, topo_bvh);
                untangle_folded_quads(&mut quad_mesh, topo_bvh, 8);
            }
        } else if params.detail_projection && !used_intrinsic_field {
            project_onto_bvh(&mut quad_mesh, detail_bvh);
        }
        let micro_lvls = params.micro_detail_levels.min(2);
        for _ in 0..micro_lvls {
            quad_mesh = midpoint_pure_quad_subdivide(&quad_mesh);
            if params.detail_projection {
                project_onto_bvh(&mut quad_mesh, detail_bvh);
            }
            if !guides.is_empty() && params.guide_snap_strength > 0.0 {
                let _ = snap_and_pin_mesh_to_guides(
                    &mut quad_mesh,
                    detail_bvh,
                    &guides,
                    params.guide_snap_strength,
                );
            }
        }
        if high_res_has_colors {
            transfer_vertex_colors_from_bvh(&mut quad_mesh, &bake_bvh);
        }

        // --- STEP 6: UV Preservation (Reuse Original PBR) OR Auto-Unwrap + Full High-to-Low PBR Bake ---
        // ALWAYS bakes & transfers directly from `bake_bvh` (Original Highest-Res Scan + 8K Textures)!
        let mut out_pbr = PbrTextureSet::default();
        let mut out_is_baked = false;
        let mut tex_tag = String::new();

        if !params.draft_mode && params.texture_mode == "reuse" && bake_bvh.has_uvs() {
            emit_progress(
                &app_handle,
                t0,
                0.96,
                5,
                total_steps,
                "Transferring seam-safe UVs from original high-res scan...",
            );
            transfer_uvs_from_bvh(&mut quad_mesh, &bake_bvh);
            out_pbr = src_pbr.clone();
            tex_tag = " • UVs Preserved".to_string();
        } else if !params.draft_mode && params.texture_mode == "bake" {
            let bake_res = params.bake_resolution.clamp(512, 4096);
            let mut maps_desc = vec!["Albedo"];
            if params.bake_normal {
                maps_desc.push("Normal");
            }
            if params.bake_ao {
                maps_desc.push("AO");
            }
            emit_progress(
                &app_handle,
                t0,
                0.95,
                5,
                total_steps,
                format!(
                    "Auto-unwrapping UVs & baking {}×{} PBR ({}) from high-res scan...",
                    bake_res,
                    bake_res,
                    maps_desc.join("+")
                ),
            );
            auto_unwrap_smart_uvs(&mut quad_mesh, 48.0);
            out_pbr = bake_pbr_maps(
                &quad_mesh,
                &bake_bvh,
                &src_pbr,
                PbrBakeOptions {
                    resolution: bake_res,
                    bake_normal: params.bake_normal,
                    bake_ao: params.bake_ao,
                    ao_samples: params.ao_samples.clamp(4, 64),
                    multiply_ao_into_albedo: params.multiply_ao_into_albedo,
                    has_source_vertex_colors: high_res_has_colors,
                },
            );
            out_is_baked = true;
            tex_tag = if pass_number > 1 {
                format!(
                    " • Baked {}px ({} from {} High-Res)",
                    bake_res,
                    maps_desc.join("+"),
                    high_res_faces
                )
            } else {
                format!(" • Baked {}px ({})", bake_res, maps_desc.join("+"))
            };
        }

        let result_name = format!("{}_SmartQuad", src_name);
        let elapsed_secs = t0.elapsed().as_secs_f32();
        let pass_prefix = if pass_number > 1 {
            format!("Pass {} • ", pass_number)
        } else {
            String::new()
        };
        let mut solver_label = if bake_bvh.is_gpu_accelerated() {
            format!("{}{} • GPU", pass_prefix, solver_used)
        } else {
            format!("{}{}", pass_prefix, solver_used)
        };
        if !guides.is_empty() && params.guide_snap_strength > 0.0 {
            solver_label.push_str(&format!(
                " • {} Painted Loop{}",
                guides.len(),
                if guides.len() == 1 { "" } else { "s" }
            ));
        }
        solver_label.push_str(&tex_tag);

        let binary = quad_mesh.pack_binary_render_mesh(
            &result_name,
            None,
            None,
            false,
            true,
            Some((elapsed_secs, solver_label, refined_count, patch_count)),
        );

        emit_progress(&app_handle, t0, 1.0, total_steps, total_steps, "Complete!");

        Ok::<_, String>((
            base_result,
            guide_pinned,
            quad_mesh,
            out_pbr,
            out_is_baked,
            binary,
        ))
    })
    .await
    .map_err(|e| format!("Remesh task error: {}", e))??;

    *state.base_result.lock().unwrap() = Some(base_out);
    *state.base_guide_pinned.lock().unwrap() = pinned_out;
    *state.result.lock().unwrap() = Some(live_out);
    *state.result_pbr.lock().unwrap() = res_tex_out;
    *state.result_is_baked.lock().unwrap() = res_is_baked;

    Ok(Response::new(response))
}

#[tauri::command]
async fn apply_live_polish(
    params: LivePolishParams,
    state: State<'_, AppState>,
) -> Result<Response, String> {
    let (base_mesh, guide_pinned, lazy_bvh, src_has_colors, res_is_baked, result_name) = {
        let src_guard = state.source.lock().unwrap();
        let src = src_guard
            .as_ref()
            .ok_or_else(|| "No source mesh loaded.".to_string())?;
        let base_guard = state.base_result.lock().unwrap();
        let base = base_guard
            .as_ref()
            .ok_or_else(|| "Run a remesh first.".to_string())?;
        let pinned = state.base_guide_pinned.lock().unwrap().clone();
        let is_baked = *state.result_is_baked.lock().unwrap();
        (
            base.clone(),
            pinned,
            Arc::clone(&src.bvh),
            src.mesh.colors.is_some(),
            is_baked,
            format!("{}_SmartQuad", src.name),
        )
    };

    let (polished, binary) = tauri::async_runtime::spawn_blocking(move || {
        let src_bvh = lazy_bvh.wait();
        let mut m = base_mesh;
        if params.relax_iterations > 0 && params.relax_factor > 0.0 {
            relax_and_project_mesh(
                &mut m,
                &src_bvh,
                params.relax_iterations,
                params.relax_factor,
                params.pin_relax_boundaries,
                guide_pinned.as_deref(),
            );
        }
        if params.detail_projection {
            project_onto_bvh(&mut m, &src_bvh);
        }
        let micro_lvls = params.micro_detail_levels.min(2);
        for _ in 0..micro_lvls {
            m = midpoint_pure_quad_subdivide(&m);
            if params.detail_projection {
                project_onto_bvh(&mut m, &src_bvh);
            }
        }
        if src_has_colors {
            transfer_vertex_colors_from_bvh(&mut m, &src_bvh);
        }
        if !res_is_baked && src_bvh.has_uvs() {
            transfer_uvs_from_bvh(&mut m, &src_bvh);
        }
        let binary = m.pack_binary_render_mesh(&result_name, None, None, false, true, None);
        (m, binary)
    })
    .await
    .map_err(|e| format!("Live polish error: {}", e))?;

    *state.result.lock().unwrap() = Some(polished);
    Ok(Response::new(binary))
}

#[tauri::command]
fn get_texture_info(state: State<'_, AppState>) -> TextureStatus {
    build_texture_status(&state)
}

#[tauri::command]
async fn get_texture_png(
    target: String,
    map_kind: Option<String>,
    state: State<'_, AppState>,
) -> Result<Response, String> {
    let kind = map_kind.as_deref().unwrap_or("albedo");
    let tex_opt = if target == "result" {
        let r = state.result_pbr.lock().unwrap().get_map(kind);
        if r.is_some() {
            r
        } else if !*state.result_is_baked.lock().unwrap() {
            state
                .source
                .lock()
                .unwrap()
                .as_ref()
                .and_then(|s| s.pbr.lock().unwrap().get_map(kind))
        } else {
            None
        }
    } else {
        state
            .source
            .lock()
            .unwrap()
            .as_ref()
            .and_then(|s| s.pbr.lock().unwrap().get_map(kind))
    };

    let tex = tex_opt.ok_or_else(|| format!("No '{}' texture available.", kind))?;
    let bytes = tauri::async_runtime::spawn_blocking(move || tex.encode_png())
        .await
        .map_err(|e| format!("PNG encode join error: {}", e))??;
    Ok(Response::new(bytes))
}

#[tauri::command]
async fn load_texture_file(
    path: String,
    state: State<'_, AppState>,
) -> Result<TextureStatus, String> {
    let path_buf = PathBuf::from(&path);
    let tex = tauri::async_runtime::spawn_blocking(move || load_texture_image(&path_buf))
        .await
        .map_err(|e| format!("Texture load join error: {}", e))??;
    let tex_arc = Arc::new(tex);

    {
        let src_guard = state.source.lock().unwrap();
        let src = src_guard
            .as_ref()
            .ok_or_else(|| "Load a 3D mesh first before attaching a texture.".to_string())?;
        src.pbr.lock().unwrap().albedo = Some(Arc::clone(&tex_arc));
    }
    if !*state.result_is_baked.lock().unwrap() {
        state.result_pbr.lock().unwrap().albedo = Some(tex_arc);
    }

    Ok(build_texture_status(&state))
}

#[tauri::command]
async fn bake_result_texture(
    resolution: u32,
    bake_normal: Option<bool>,
    bake_ao: Option<bool>,
    ao_samples: Option<u32>,
    multiply_ao_into_albedo: Option<bool>,
    state: State<'_, AppState>,
) -> Result<Response, String> {
    let (res_mesh, lazy_bvh, src_pbr, src_has_colors, result_name) = {
        let src_guard = state.source.lock().unwrap();
        let src = src_guard
            .as_ref()
            .ok_or_else(|| "Load a source mesh first.".to_string())?;
        let res_guard = state.result.lock().unwrap();
        let res = res_guard
            .as_ref()
            .ok_or_else(|| "Run a remesh first before baking.".to_string())?;
        let pbr = src.pbr.lock().unwrap().clone();
        (
            res.clone(),
            Arc::clone(&src.bvh),
            pbr,
            src.mesh.colors.is_some(),
            format!("{}_SmartQuad", src.name),
        )
    };

    let opts = PbrBakeOptions {
        resolution: resolution.clamp(512, 4096),
        bake_normal: bake_normal.unwrap_or(true),
        bake_ao: bake_ao.unwrap_or(false),
        ao_samples: ao_samples.unwrap_or(16).clamp(4, 64),
        multiply_ao_into_albedo: multiply_ao_into_albedo.unwrap_or(false),
        has_source_vertex_colors: src_has_colors,
    };

    let (updated_mesh, baked_pbr, binary) = tauri::async_runtime::spawn_blocking(move || {
        let src_bvh = lazy_bvh.wait();
        let mut m = res_mesh;
        auto_unwrap_smart_uvs(&mut m, 48.0);
        let baked = bake_pbr_maps(&m, &src_bvh, &src_pbr, opts);
        let binary = m.pack_binary_render_mesh(&result_name, None, None, false, true, None);
        (m, baked, binary)
    })
    .await
    .map_err(|e| format!("Bake task error: {}", e))?;

    *state.result.lock().unwrap() = Some(updated_mesh);
    *state.result_pbr.lock().unwrap() = baked_pbr;
    *state.result_is_baked.lock().unwrap() = true;

    Ok(Response::new(binary))
}

#[tauri::command]
async fn save_result_texture(path: String, state: State<'_, AppState>) -> Result<String, String> {
    let pbr = {
        let r = state.result_pbr.lock().unwrap().clone();
        if !r.is_empty() {
            r
        } else {
            state
                .source
                .lock()
                .unwrap()
                .as_ref()
                .map(|s| s.pbr.lock().unwrap().clone())
                .unwrap_or_default()
        }
    };
    if pbr.is_empty() {
        return Err("No PBR textures available to save.".to_string());
    }

    let path_buf = PathBuf::from(&path);
    let saved_names = tauri::async_runtime::spawn_blocking(move || {
        let dir = path_buf.parent().unwrap_or_else(|| std::path::Path::new("."));
        let raw_stem = path_buf
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("SmartQuad");
        // Avoid doubling `_albedo_albedo.png` if the user kept the default `_albedo.png` filename
        let base_stem = raw_stem
            .strip_suffix("_albedo")
            .or_else(|| raw_stem.strip_suffix("_normal"))
            .or_else(|| raw_stem.strip_suffix("_ao"))
            .unwrap_or(raw_stem);

        let mut saved = Vec::new();
        let maps: [(&str, Option<&Arc<crate::engine::mesh::TextureImage>>); 5] = [
            ("albedo", pbr.albedo.as_ref()),
            ("normal", pbr.normal.as_ref()),
            ("ao", pbr.ao.as_ref()),
            ("roughness", pbr.roughness.as_ref()),
            ("metallic", pbr.metallic.as_ref()),
        ];
        for (suffix, tex_opt) in maps {
            if let Some(tex) = tex_opt {
                let out_path = dir.join(format!("{}_{}.png", base_stem, suffix));
                let png = tex.encode_png()?;
                std::fs::write(&out_path, png)
                    .map_err(|e| format!("Failed to write {}: {}", out_path.display(), e))?;
                saved.push(format!("{}_{}.png", base_stem, suffix));
            }
        }
        Ok::<_, String>(saved)
    })
    .await
    .map_err(|e| format!("Save PNG error: {}", e))??;
    Ok(saved_names.join(", "))
}

#[tauri::command]
async fn export_result_mesh(path: String, state: State<'_, AppState>) -> Result<String, String> {
    let (mesh, pbr) = {
        let res_guard = state.result.lock().unwrap();
        if let Some(m) = res_guard.as_ref() {
            let rp = state.result_pbr.lock().unwrap().clone();
            let final_pbr = if !rp.is_empty() {
                rp
            } else {
                state
                    .source
                    .lock()
                    .unwrap()
                    .as_ref()
                    .map(|s| s.pbr.lock().unwrap().clone())
                    .unwrap_or_default()
            };
            (m.clone(), final_pbr)
        } else {
            let src_guard = state.source.lock().unwrap();
            let s = src_guard
                .as_ref()
                .ok_or_else(|| "Nothing to export yet.".to_string())?;
            let sp = s.pbr.lock().unwrap().clone();
            ((*s.mesh).clone(), sp)
        }
    };

    let path_buf = PathBuf::from(&path);
    tauri::async_runtime::spawn_blocking(move || save_mesh_with_pbr(&mesh, &pbr, &path_buf))
        .await
        .map_err(|e| format!("Export task failed: {}", e))??;

    Ok(path)
}

#[tauri::command]
async fn raycast_surface_rays(
    rays: Vec<([f32; 3], [f32; 3])>,
    state: State<'_, AppState>,
) -> Result<Vec<Option<([f32; 3], [f32; 3])>>, String> {
    let lazy_bvh = {
        let guard = state.source.lock().unwrap();
        let src = guard
            .as_ref()
            .ok_or_else(|| "No source mesh loaded.".to_string())?;
        Arc::clone(&src.bvh)
    };

    tauri::async_runtime::spawn_blocking(move || {
        let bvh = lazy_bvh.wait();
        rays.into_iter()
            .map(|(orig, dir)| {
                bvh.raycast(Vec3::from_array(orig), Vec3::from_array(dir))
                    .map(|(pt, n)| (pt.to_array(), n.to_array()))
            })
            .collect()
    })
    .await
    .map_err(|e| format!("Raycast error: {}", e))
}

#[tauri::command]
async fn smooth_guide_stroke(
    points: Vec<[f32; 3]>,
    state: State<'_, AppState>,
) -> Result<Vec<[f32; 3]>, String> {
    let (lazy_bvh, diag) = {
        let guard = state.source.lock().unwrap();
        let src = guard
            .as_ref()
            .ok_or_else(|| "No source mesh loaded.".to_string())?;
        (Arc::clone(&src.bvh), src.mesh.bbox_diag())
    };

    tauri::async_runtime::spawn_blocking(move || {
        let bvh = lazy_bvh.wait();
        let raw: Vec<Vec3> = points.into_iter().map(Vec3::from_array).collect();
        let offset = diag * 0.0009;
        smooth_and_project_stroke(&raw, &bvh, diag)
            .into_iter()
            .map(|(pt, n)| (pt + n * offset).to_array())
            .collect()
    })
    .await
    .map_err(|e| format!("Smooth stroke error: {}", e))
}

#[tauri::command]
fn get_shape_summary(state: State<'_, AppState>) -> Option<ShapeSummary> {
    if let Some(wb) = state.working_base.lock().unwrap().as_ref() {
        if let Some(s) = wb.shape_summary.lock().unwrap().clone() {
            return Some(s);
        }
    }
    let guard = state.source.lock().unwrap();
    guard
        .as_ref()
        .and_then(|s| s.shape_summary.lock().unwrap().clone())
}

#[tauri::command]
fn get_hardware_info() -> HardwareInfo {
    gpu::get_hardware_info()
}

#[tauri::command]
fn set_gpu_acceleration(enabled: bool) -> HardwareInfo {
    gpu::set_gpu_enabled(enabled);
    gpu::get_hardware_info()
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    // Warm up DX12/Vulkan GPU device in the background on startup so first load is instant
    std::thread::spawn(|| {
        let _ = gpu::get_gpu_context();
    });

    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .manage(AppState::default())
        .invoke_handler(tauri::generate_handler![
            get_hardware_info,
            set_gpu_acceleration,
            get_shape_summary,
            get_texture_info,
            get_texture_png,
            load_texture_file,
            bake_result_texture,
            save_result_texture,
            raycast_surface_rays,
            smooth_guide_stroke,
            load_mesh_file,
            promote_result_to_working_base,
            reset_working_base,
            compute_heatmap_preview,
            run_remesh,
            cancel_remesh,
            apply_live_polish,
            export_result_mesh,
        ])
        .run(tauri::generate_context!())
        .expect("error while running SmartQuad Studio");
}
