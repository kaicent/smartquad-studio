use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use serde::Serialize;
use std::borrow::Cow;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use wgpu::util::DeviceExt;

/// Minimum batch size where GPU dispatch beats multi-core CPU Rayon (below this, CPU takes < 0.2ms).
pub const GPU_MIN_BATCH_QUERIES: usize = 1_500;
/// Maximum queries dispatched per single compute pass (262,144 / 64 = 4,096 workgroups << 65,535 limit).
const MAX_QUERIES_PER_DISPATCH: usize = 262_144;

static GPU_ENABLED: AtomicBool = AtomicBool::new(true);
static GPU_CTX: OnceLock<Option<Arc<GpuContext>>> = OnceLock::new();

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct HardwareInfo {
    pub gpu_available: bool,
    pub gpu_enabled: bool,
    pub gpu_name: String,
    pub gpu_backend: String,
    pub gpu_device_type: String,
    pub cpu_threads: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct GpuBvhNode {
    pub min_pad: [f32; 4], // xyz = aabb.min
    pub max_pad: [f32; 4], // xyz = aabb.max
    pub meta: [u32; 4],    // x = left, y = right, z = start, w = count
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct GpuBvhTri {
    pub a: [f32; 4],      // xyz = a, w = color.r
    pub b: [f32; 4],      // xyz = b, w = color.g
    pub c: [f32; 4],      // xyz = c, w = color.b
    pub normal: [f32; 4], // xyz = normal, w = 0
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct GpuQueryParams {
    count: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct GpuNearestOut {
    pt_dist: [f32; 4],      // xyz = closest point, w = dist_sq
    normal_valid: [f32; 4], // xyz = tri normal, w = 1.0 if hit else 0.0
    color_pad: [f32; 4],    // xyz = tri color, w = 0.0
}

struct GpuQueryScratch {
    capacity: usize,
    params_buf: wgpu::Buffer,
    query_buf: wgpu::Buffer,
    result_buf: wgpu::Buffer,
    readback_buf: wgpu::Buffer,
    query_bind_group: wgpu::BindGroup,
}

pub struct GpuContext {
    device: wgpu::Device,
    queue: wgpu::Queue,
    bvh_bgl: wgpu::BindGroupLayout,
    query_bgl: wgpu::BindGroupLayout,
    nearest_pipeline: wgpu::ComputePipeline,
    scratch: Mutex<Option<GpuQueryScratch>>,
    max_storage_binding: u64,
    adapter_name: String,
    backend_name: String,
    device_type_name: String,
}

pub struct GpuBvh {
    ctx: Arc<GpuContext>,
    _nodes_buf: wgpu::Buffer,
    _tris_buf: wgpu::Buffer,
    bvh_bind_group: wgpu::BindGroup,
}

const BVH_NEAREST_WGSL: &str = r#"
struct BvhNode {
    min_pad: vec4<f32>,
    max_pad: vec4<f32>,
    node_info: vec4<u32>, // x = left, y = right, z = start, w = count
};

struct BvhTri {
    a: vec4<f32>,      // xyz = a, w = color.r
    b: vec4<f32>,      // xyz = b, w = color.g
    c: vec4<f32>,      // xyz = c, w = color.b
    normal: vec4<f32>, // xyz = normal
};

struct QueryParams {
    count: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
};

struct NearestOut {
    pt_dist: vec4<f32>,      // xyz = closest point, w = dist_sq
    normal_valid: vec4<f32>, // xyz = tri normal, w = 1.0 if valid
    color_pad: vec4<f32>,    // xyz = tri color
};

@group(0) @binding(0) var<storage, read> nodes: array<BvhNode>;
@group(0) @binding(1) var<storage, read> tris: array<BvhTri>;

@group(1) @binding(0) var<uniform> params: QueryParams;
@group(1) @binding(1) var<storage, read> queries: array<vec4<f32>>;
@group(1) @binding(2) var<storage, read_write> results: array<NearestOut>;

fn aabb_dist_sq(p: vec3<f32>, mn: vec3<f32>, mx: vec3<f32>) -> f32 {
    let clamped = clamp(p, mn, mx);
    let d = p - clamped;
    return dot(d, d);
}

fn closest_point_on_triangle(p: vec3<f32>, a: vec3<f32>, b: vec3<f32>, c: vec3<f32>) -> vec3<f32> {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    if (d1 <= 0.0 && d2 <= 0.0) {
        return a;
    }

    let bp = p - b;
    let d3 = dot(ab, bp);
    let d4 = dot(ac, bp);
    if (d3 >= 0.0 && d4 <= d3) {
        return b;
    }

    let vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
        let v = d1 / (d1 - d3);
        return a + ab * v;
    }

    let cp = p - c;
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    if (d6 >= 0.0 && d5 <= d6) {
        return c;
    }

    let vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
        let w = d2 / (d2 - d6);
        return a + ac * w;
    }

    let va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return b + (c - b) * w;
    }

    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    return a + ab * v + ac * w;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.count) {
        return;
    }

    let query = queries[idx].xyz;
    var best_dist_sq: f32 = 3.4e38;
    var best_pt: vec3<f32> = query;
    var best_n: vec3<f32> = vec3<f32>(0.0, 1.0, 0.0);
    var best_col: vec3<f32> = vec3<f32>(0.8, 0.8, 0.8);
    var found: f32 = 0.0;

    var stack: array<u32, 64>;
    var sp: u32 = 1u;
    stack[0] = 0u;

    while (sp > 0u) {
        sp = sp - 1u;
        let node = nodes[stack[sp]];
        if (aabb_dist_sq(query, node.min_pad.xyz, node.max_pad.xyz) >= best_dist_sq) {
            continue;
        }

        let tri_count = node.node_info.w;
        if (tri_count > 0u) {
            let start = node.node_info.z;
            let end_i = start + tri_count;
            for (var ti: u32 = start; ti < end_i; ti = ti + 1u) {
                let tri = tris[ti];
                let pt = closest_point_on_triangle(query, tri.a.xyz, tri.b.xyz, tri.c.xyz);
                let diff = query - pt;
                let dsq = dot(diff, diff);
                if (dsq < best_dist_sq) {
                    best_dist_sq = dsq;
                    best_pt = pt;
                    best_n = tri.normal.xyz;
                    best_col = vec3<f32>(tri.a.w, tri.b.w, tri.c.w);
                    found = 1.0;
                }
            }
        } else {
            let left_idx = node.node_info.x;
            let right_idx = node.node_info.y;
            let nl = nodes[left_idx];
            let nr = nodes[right_idx];
            let dl = aabb_dist_sq(query, nl.min_pad.xyz, nl.max_pad.xyz);
            let dr = aabb_dist_sq(query, nr.min_pad.xyz, nr.max_pad.xyz);
            if (dl < dr) {
                if (dr < best_dist_sq && sp < 64u) {
                    stack[sp] = right_idx;
                    sp = sp + 1u;
                }
                if (dl < best_dist_sq && sp < 64u) {
                    stack[sp] = left_idx;
                    sp = sp + 1u;
                }
            } else {
                if (dl < best_dist_sq && sp < 64u) {
                    stack[sp] = left_idx;
                    sp = sp + 1u;
                }
                if (dr < best_dist_sq && sp < 64u) {
                    stack[sp] = right_idx;
                    sp = sp + 1u;
                }
            }
        }
    }

    results[idx] = NearestOut(
        vec4<f32>(best_pt, best_dist_sq),
        vec4<f32>(best_n, found),
        vec4<f32>(best_col, 0.0),
    );
}
"#;

pub fn is_gpu_enabled() -> bool {
    GPU_ENABLED.load(Ordering::Relaxed)
}

pub fn set_gpu_enabled(enabled: bool) {
    GPU_ENABLED.store(enabled, Ordering::Relaxed);
}

pub fn get_gpu_context() -> Option<Arc<GpuContext>> {
    GPU_CTX
        .get_or_init(|| {
            std::panic::catch_unwind(init_gpu_context)
                .ok()
                .flatten()
                .map(Arc::new)
        })
        .clone()
}

pub fn get_hardware_info() -> HardwareInfo {
    let cpu_threads = rayon::current_num_threads().max(1);
    if let Some(ctx) = get_gpu_context() {
        HardwareInfo {
            gpu_available: true,
            gpu_enabled: is_gpu_enabled(),
            gpu_name: ctx.adapter_name.clone(),
            gpu_backend: ctx.backend_name.clone(),
            gpu_device_type: ctx.device_type_name.clone(),
            cpu_threads,
        }
    } else {
        HardwareInfo {
            gpu_available: false,
            gpu_enabled: false,
            gpu_name: "No Hardware GPU Detected".to_string(),
            gpu_backend: "CPU Rayon".to_string(),
            gpu_device_type: "Cpu".to_string(),
            cpu_threads,
        }
    }
}

fn init_gpu_context() -> Option<GpuContext> {
    let backends = if cfg!(target_os = "windows") {
        wgpu::Backends::DX12 | wgpu::Backends::VULKAN
    } else if cfg!(target_os = "macos") {
        wgpu::Backends::METAL
    } else {
        wgpu::Backends::VULKAN
    };

    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends,
        ..Default::default()
    });

    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
    }))?;

    let info = adapter.get_info();
    // Skip software-emulated adapters (Microsoft Basic Render Driver / llvmpipe) — Rayon CPU is faster!
    if matches!(
        info.device_type,
        wgpu::DeviceType::Cpu | wgpu::DeviceType::Other
    ) {
        return None;
    }

    let adapter_limits = adapter.limits();
    let max_storage_binding = adapter_limits
        .max_storage_buffer_binding_size
        .min(512 * 1024 * 1024);
    let max_buffer_size = adapter_limits.max_buffer_size.min(512 * 1024 * 1024);

    let mut required_limits = wgpu::Limits::downlevel_defaults();
    required_limits.max_storage_buffer_binding_size = max_storage_binding;
    required_limits.max_buffer_size = max_buffer_size;
    required_limits.max_compute_workgroups_per_dimension =
        adapter_limits.max_compute_workgroups_per_dimension.min(65535);
    required_limits.max_compute_invocations_per_workgroup =
        adapter_limits.max_compute_invocations_per_workgroup.min(256);
    required_limits.max_compute_workgroup_size_x =
        adapter_limits.max_compute_workgroup_size_x.min(256);

    let (device, queue) = pollster::block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            label: Some("SmartQuad GPU Compute Device"),
            required_features: wgpu::Features::empty(),
            required_limits,
            memory_hints: wgpu::MemoryHints::Performance,
        },
        None,
    ))
    .ok()?;

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("SmartQuad BVH Nearest Shader"),
        source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(BVH_NEAREST_WGSL)),
    });

    let bvh_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("BVH BindGroupLayout"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });

    let query_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("Query BindGroupLayout"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });

    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("BVH Nearest Pipeline Layout"),
        bind_group_layouts: &[&bvh_bgl, &query_bgl],
        push_constant_ranges: &[],
    });

    let nearest_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("BVH Nearest Compute Pipeline"),
        layout: Some(&pipeline_layout),
        module: &shader,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });

    let backend_name = match info.backend {
        wgpu::Backend::Dx12 => "DX12",
        wgpu::Backend::Vulkan => "Vulkan",
        wgpu::Backend::Metal => "Metal",
        wgpu::Backend::Gl => "OpenGL",
        _ => "GPU",
    }
    .to_string();

    let device_type_name = match info.device_type {
        wgpu::DeviceType::DiscreteGpu => "Discrete GPU",
        wgpu::DeviceType::IntegratedGpu => "Integrated GPU",
        wgpu::DeviceType::VirtualGpu => "Virtual GPU",
        _ => "GPU",
    }
    .to_string();

    Some(GpuContext {
        device,
        queue,
        bvh_bgl,
        query_bgl,
        nearest_pipeline,
        scratch: Mutex::new(None),
        max_storage_binding: max_storage_binding as u64,
        adapter_name: info.name,
        backend_name,
        device_type_name,
    })
}

impl GpuContext {
    fn create_scratch(&self, capacity: usize) -> GpuQueryScratch {
        let params_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Query Params"),
            size: std::mem::size_of::<GpuQueryParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let query_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Query Input"),
            size: (capacity * std::mem::size_of::<[f32; 4]>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let result_bytes = (capacity * std::mem::size_of::<GpuNearestOut>()) as u64;
        let result_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Query Output"),
            size: result_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let readback_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Query Readback"),
            size: result_bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let query_bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Query BindGroup"),
            layout: &self.query_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: query_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: result_buf.as_entire_binding(),
                },
            ],
        });

        GpuQueryScratch {
            capacity,
            params_buf,
            query_buf,
            result_buf,
            readback_buf,
            query_bind_group,
        }
    }
}

impl GpuBvh {
    pub fn upload(nodes: &[GpuBvhNode], tris: &[GpuBvhTri]) -> Option<Arc<Self>> {
        if nodes.is_empty() || tris.is_empty() {
            return None;
        }
        let ctx = get_gpu_context()?;

        let nodes_bytes = (nodes.len() * std::mem::size_of::<GpuBvhNode>()) as u64;
        let tris_bytes = (tris.len() * std::mem::size_of::<GpuBvhTri>()) as u64;
        if nodes_bytes > ctx.max_storage_binding || tris_bytes > ctx.max_storage_binding {
            return None;
        }

        let nodes_buf = ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("BVH Nodes VRAM"),
                contents: bytemuck::cast_slice(nodes),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let tris_buf = ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("BVH Tris VRAM"),
                contents: bytemuck::cast_slice(tris),
                usage: wgpu::BufferUsages::STORAGE,
            });

        let bvh_bind_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("BVH BindGroup"),
            layout: &ctx.bvh_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: nodes_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: tris_buf.as_entire_binding(),
                },
            ],
        });

        Some(Arc::new(Self {
            ctx,
            _nodes_buf: nodes_buf,
            _tris_buf: tris_buf,
            bvh_bind_group,
        }))
    }

    pub fn nearest_point_batch(
        &self,
        queries: &[Vec3],
    ) -> Option<Vec<Option<(Vec3, Vec3, f32, [f32; 3])>>> {
        if queries.is_empty() {
            return Some(Vec::new());
        }

        let mut scratch_guard = self.ctx.scratch.lock().ok()?;
        let mut all_out = Vec::with_capacity(queries.len());
        let mut packed_chunk: Vec<[f32; 4]> =
            Vec::with_capacity(queries.len().min(MAX_QUERIES_PER_DISPATCH));

        for chunk in queries.chunks(MAX_QUERIES_PER_DISPATCH) {
            let count = chunk.len();
            let need_realloc = scratch_guard
                .as_ref()
                .map(|s| s.capacity < count)
                .unwrap_or(true);
            if need_realloc {
                let new_cap = count.next_power_of_two().clamp(4096, MAX_QUERIES_PER_DISPATCH);
                *scratch_guard = Some(self.ctx.create_scratch(new_cap));
            }
            let scratch = scratch_guard.as_ref()?;

            packed_chunk.clear();
            packed_chunk.extend(chunk.iter().map(|p| [p.x, p.y, p.z, 0.0]));

            let params = GpuQueryParams {
                count: count as u32,
                _p0: 0,
                _p1: 0,
                _p2: 0,
            };
            self.ctx
                .queue
                .write_buffer(&scratch.params_buf, 0, bytemuck::bytes_of(&params));
            self.ctx
                .queue
                .write_buffer(&scratch.query_buf, 0, bytemuck::cast_slice(&packed_chunk));

            let copy_bytes = (count * std::mem::size_of::<GpuNearestOut>()) as u64;
            let mut encoder = self
                .ctx
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("BVH Nearest Dispatch"),
                });
            {
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("BVH Nearest Pass"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(&self.ctx.nearest_pipeline);
                cpass.set_bind_group(0, &self.bvh_bind_group, &[]);
                cpass.set_bind_group(1, &scratch.query_bind_group, &[]);
                let workgroups = ((count as u32) + 63) / 64;
                cpass.dispatch_workgroups(workgroups, 1, 1);
            }
            encoder.copy_buffer_to_buffer(&scratch.result_buf, 0, &scratch.readback_buf, 0, copy_bytes);
            self.ctx.queue.submit(Some(encoder.finish()));

            let slice = scratch.readback_buf.slice(0..copy_bytes);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
            self.ctx.device.poll(wgpu::Maintain::Wait);
            if rx.recv().ok()?.is_err() {
                return None;
            }

            {
                let mapped = slice.get_mapped_range();
                let raw_out: &[GpuNearestOut] = bytemuck::cast_slice(&mapped);
                for item in raw_out {
                    if item.normal_valid[3] > 0.5 && item.pt_dist[3].is_finite() {
                        all_out.push(Some((
                            Vec3::new(item.pt_dist[0], item.pt_dist[1], item.pt_dist[2]),
                            Vec3::new(
                                item.normal_valid[0],
                                item.normal_valid[1],
                                item.normal_valid[2],
                            ),
                            item.pt_dist[3],
                            [item.color_pad[0], item.color_pad[1], item.color_pad[2]],
                        )));
                    } else {
                        all_out.push(None);
                    }
                }
            }
            scratch.readback_buf.unmap();
        }

        Some(all_out)
    }
}
