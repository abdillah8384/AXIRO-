//! AXIRO General GPU Computing Engine (`wgpu` WGSL Compute Shaders)
//!
//! Mendukung akselerasi GPU lintas-platform secara native (tanpa instalasi CUDA SDK manual):
//! - **NVIDIA GPU (RTX/GTX):** Vulkan / DirectX 12
//! - **Apple Silicon (M1/M2/M3/M4):** Metal
//! - **AMD Radeon & Intel Arc:** Vulkan / DirectX 12
//! - **Web Browser:** WebGPU

use crate::bytecode::Value;
use crate::plugin::{AxiroLibrary, LibraryRegistry};
use crate::tensor::Tensor;

#[cfg(feature = "gpu")]
mod backend {
    use super::*;
    use std::borrow::Cow;
    use std::sync::{mpsc, OnceLock};
    use wgpu::util::DeviceExt;

    pub struct GpuContext {
        pub device: wgpu::Device,
        pub queue: wgpu::Queue,
        pub info_str: String,
    }

    static GPU_CTX: OnceLock<Option<GpuContext>> = OnceLock::new();

    pub fn get_gpu() -> Option<&'static GpuContext> {
        GPU_CTX
            .get_or_init(|| {
                let instance = wgpu::Instance::default();
                let adapter = pollster::block_on(instance.request_adapter(
                    &wgpu::RequestAdapterOptions {
                        power_preference: wgpu::PowerPreference::HighPerformance,
                        compatible_surface: None,
                        force_fallback_adapter: false,
                    },
                ))?;

                let info = adapter.get_info();
                let info_str = format!(
                    "{} | Backend: {:?} | Type: {:?} | Driver: {}",
                    info.name, info.backend, info.device_type, info.driver
                );

                let (device, queue) = pollster::block_on(adapter.request_device(
                    &wgpu::DeviceDescriptor {
                        label: Some("AXIRO GPU Compute Device"),
                        ..Default::default()
                    },
                    None,
                ))
                .ok()?;

                Some(GpuContext { device, queue, info_str })
            })
            .as_ref()
    }

    fn readback_f32(ctx: &GpuContext, gpu_buf: &wgpu::Buffer, len: usize) -> Vec<f32> {
        let size = (len * std::mem::size_of::<f32>()) as u64;
        let staging = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("AXIRO Staging Readback"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut encoder = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("AXIRO Readback Encoder"),
        });
        encoder.copy_buffer_to_buffer(gpu_buf, 0, &staging, 0, size);
        ctx.queue.submit(Some(encoder.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| { let _ = tx.send(res); });
        ctx.device.poll(wgpu::Maintain::Wait);
        rx.recv().unwrap().unwrap();

        let mapped = slice.get_mapped_range();
        let out: Vec<f32> = bytemuck::cast_slice(&mapped).to_vec();
        drop(mapped);
        staging.unmap();
        out
    }

    pub fn gpu_matmul(a: &Tensor, b: &Tensor) -> Result<Tensor, String> {
        if a.cols != b.rows { return Err("Shape mismatch untuk gpu_matmul(A, B)".into()); }
        let Some(ctx) = get_gpu() else { return Ok(a.matmul_cpu_parallel(b)); };

        let m = a.rows as u32;
        let k = a.cols as u32;
        let n = b.cols as u32;
        let a_f32: Vec<f32> = a.data.iter().map(|&v| v as f32).collect();
        let b_f32: Vec<f32> = b.data.iter().map(|&v| v as f32).collect();
        let out_len = (m as usize) * (n as usize);
        let dims: [u32; 4] = [m, k, n, 0];

        let shader_src = r#"
struct Dims { m: u32, k: u32, n: u32, _pad: u32 };
@group(0) @binding(0) var<uniform> dims: Dims;
@group(0) @binding(1) var<storage, read> A: array<f32>;
@group(0) @binding(2) var<storage, read> B: array<f32>;
@group(0) @binding(3) var<storage, read_write> C: array<f32>;

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.y;
    let col = gid.x;
    if (row >= dims.m || col >= dims.n) { return; }

    var acc: f32 = 0.0;
    let row_off = row * dims.k;
    for (var i: u32 = 0u; i < dims.k; i = i + 1u) {
        acc = fma(A[row_off + i], B[i * dims.n + col], acc);
    }
    C[row * dims.n + col] = acc;
}
"#;

        let shader = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("AXIRO MatMul Shader"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(shader_src)),
        });
        let pipeline = ctx.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("AXIRO MatMul Pipeline"),
            layout: None,
            module: &shader,
            entry_point: "main",
            compilation_options: Default::default(),
            cache: None,
        });

        let dims_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Dims"), contents: bytemuck::cast_slice(&dims), usage: wgpu::BufferUsages::UNIFORM,
        });
        let a_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("A"), contents: bytemuck::cast_slice(&a_f32), usage: wgpu::BufferUsages::STORAGE,
        });
        let b_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("B"), contents: bytemuck::cast_slice(&b_f32), usage: wgpu::BufferUsages::STORAGE,
        });
        let c_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("C"),
            size: (out_len * std::mem::size_of::<f32>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("MatMul BG"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: dims_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: a_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: b_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: c_buf.as_entire_binding() },
            ],
        });

        let mut encoder = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups((n + 15) / 16, (m + 15) / 16, 1);
        }
        ctx.queue.submit(Some(encoder.finish()));

        let res_f32 = readback_f32(ctx, &c_buf, out_len);
        Ok(Tensor::from_vec(a.rows, b.cols, res_f32.into_iter().map(|v| v as f64).collect()))
    }

    pub fn gpu_saxpy(alpha: f64, x: &Tensor, y: &Tensor) -> Result<Tensor, String> {
        if x.data.len() != y.data.len() { return Err("Ukuran X dan Y harus sama untuk gpu_saxpy".into()); }
        let Some(ctx) = get_gpu() else {
            let data = x.data.iter().zip(&y.data).map(|(a, b)| alpha * a + b).collect();
            return Ok(Tensor::from_vec(x.rows, x.cols, data));
        };

        let len = x.data.len();
        let x_f32: Vec<f32> = x.data.iter().map(|&v| v as f32).collect();
        let y_f32: Vec<f32> = y.data.iter().map(|&v| v as f32).collect();
        let params: [f32; 4] = [alpha as f32, len as f32, 0.0, 0.0];

        let shader_src = r#"
struct Params { alpha: f32, len_f: f32, _p1: f32, _p2: f32 };
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> Y: array<f32>;
@group(0) @binding(3) var<storage, read_write> Out: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= arrayLength(&Out)) { return; }
    Out[i] = fma(params.alpha, X[i], Y[i]);
}
"#;
        let shader = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("AXIRO SAXPY"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(shader_src)),
        });
        let pipeline = ctx.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("SAXPY Pipeline"),
            layout: None,
            module: &shader,
            entry_point: "main",
            compilation_options: Default::default(),
            cache: None,
        });

        let p_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None, contents: bytemuck::cast_slice(&params), usage: wgpu::BufferUsages::UNIFORM,
        });
        let x_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None, contents: bytemuck::cast_slice(&x_f32), usage: wgpu::BufferUsages::STORAGE,
        });
        let y_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None, contents: bytemuck::cast_slice(&y_f32), usage: wgpu::BufferUsages::STORAGE,
        });
        let out_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (len * std::mem::size_of::<f32>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: p_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: x_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: y_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: out_buf.as_entire_binding() },
            ],
        });

        let mut encoder = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(((len as u32) + 255) / 256, 1, 1);
        }
        ctx.queue.submit(Some(encoder.finish()));

        let res_f32 = readback_f32(ctx, &out_buf, len);
        Ok(Tensor::from_vec(x.rows, x.cols, res_f32.into_iter().map(|v| v as f64).collect()))
    }

    pub fn gpu_kernel_1d(expr_wgsl: &str, x: &Tensor) -> Result<Tensor, String> {
        let Some(ctx) = get_gpu() else {
            return Err("GPU tidak terdeteksi untuk kompilasi custom WGSL kernel".into());
        };

        let len = x.data.len();
        let x_f32: Vec<f32> = x.data.iter().map(|&v| v as f32).collect();

        let shader_src = format!(
            r#"
@group(0) @binding(0) var<storage, read> X: array<f32>;
@group(0) @binding(1) var<storage, read_write> Out: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let i = gid.x;
    if (i >= arrayLength(&Out)) {{ return; }}
    let x: f32 = X[i];
    Out[i] = {expr};
}}
"#,
            expr = expr_wgsl
        );

        let shader = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("AXIRO Custom Kernel 1D"),
            source: wgpu::ShaderSource::Wgsl(Cow::Owned(shader_src)),
        });

        let pipeline = ctx.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Custom Kernel Pipeline"),
            layout: None,
            module: &shader,
            entry_point: "main",
            compilation_options: Default::default(),
            cache: None,
        });

        let x_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None, contents: bytemuck::cast_slice(&x_f32), usage: wgpu::BufferUsages::STORAGE,
        });
        let out_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (len * std::mem::size_of::<f32>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: x_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: out_buf.as_entire_binding() },
            ],
        });

        let mut encoder = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(((len as u32) + 255) / 256, 1, 1);
        }
        ctx.queue.submit(Some(encoder.finish()));

        let res_f32 = readback_f32(ctx, &out_buf, len);
        Ok(Tensor::from_vec(x.rows, x.cols, res_f32.into_iter().map(|v| v as f64).collect()))
    }

    pub fn gpu_montecarlo_pi(n_samples: usize) -> f64 {
        let Some(ctx) = get_gpu() else {
            return crate::scientific::par_cpu_montecarlo_pi(n_samples);
        };

        let num_threads: u32 = 65536;
        let samples_per_thread: u32 = ((n_samples as u64 / num_threads as u64).max(1)) as u32;
        let total_actual = (num_threads as u64) * (samples_per_thread as u64);
        let params: [u32; 4] = [samples_per_thread, 0x12345678, num_threads, 0];

        let shader_src = r#"
struct Params { spt: u32, seed: u32, nthreads: u32, _pad: u32 };
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> Hits: array<f32>;

fn pcg_next(state: ptr<function, u32>) -> f32 {
    let old = *state;
    *state = old * 747796405u + 2891336453u;
    let word = ((old >> ((old >> 28u) + 4u)) ^ old) * 277803737u;
    let res = (word >> 22u) ^ word;
    return f32(res) * (1.0 / 4294967296.0);
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tid = gid.x;
    if (tid >= params.nthreads) { return; }
    var rng: u32 = (tid + 1u) * 1664525u ^ params.seed;
    var inside: u32 = 0u;
    for (var i: u32 = 0u; i < params.spt; i = i + 1u) {
        let x = pcg_next(&rng);
        let y = pcg_next(&rng);
        if (x * x + y * y <= 1.0) { inside = inside + 1u; }
    }
    Hits[tid] = f32(inside);
}
"#;

        let shader = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("AXIRO MC Pi"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(shader_src)),
        });
        let pipeline = ctx.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("MC Pi Pipeline"),
            layout: None,
            module: &shader,
            entry_point: "main",
            compilation_options: Default::default(),
            cache: None,
        });

        let p_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None, contents: bytemuck::cast_slice(&params), usage: wgpu::BufferUsages::UNIFORM,
        });
        let hits_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (num_threads as usize * std::mem::size_of::<f32>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: p_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: hits_buf.as_entire_binding() },
            ],
        });

        let mut encoder = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(num_threads / 256, 1, 1);
        }
        ctx.queue.submit(Some(encoder.finish()));

        let hits = readback_f32(ctx, &hits_buf, num_threads as usize);
        let total_hits: f64 = hits.iter().map(|&v| v as f64).sum();
        4.0 * total_hits / (total_actual as f64)
    }

    pub fn gpu_heat2d(grid_n: usize, steps: usize, alpha: f64) -> f64 {
        let Some(ctx) = get_gpu() else {
            return crate::scientific::par_cpu_heat2d(grid_n, steps, alpha);
        };

        let n = grid_n as u32;
        let total = grid_n * grid_n;
        let mut init_grid = vec![0.0f32; total];
        let c0 = grid_n / 2;
        for dy in -2isize..=2 {
            for dx in -2isize..=2 {
                let y = (c0 as isize + dy).clamp(1, (grid_n - 2) as isize) as usize;
                let x = (c0 as isize + dx).clamp(1, (grid_n - 2) as isize) as usize;
                init_grid[y * grid_n + x] = 100.0;
            }
        }

        let params: [f32; 4] = [n as f32, alpha as f32, 0.0, 0.0];
        let shader_src = r#"
struct Params { n_f: f32, alpha: f32, _p1: f32, _p2: f32 };
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> U_in: array<f32>;
@group(0) @binding(2) var<storage, read_write> U_out: array<f32>;

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = u32(params.n_f);
    let x = gid.x;
    let y = gid.y;
    if (x == 0u || y == 0u || x >= n - 1u || y >= n - 1u) {
        if (x < n && y < n) { U_out[y * n + x] = 0.0; }
        return;
    }
    let idx = y * n + x;
    let center = U_in[idx];
    let lap = U_in[idx - 1u] + U_in[idx + 1u] + U_in[idx - n] + U_in[idx + n] - 4.0 * center;
    U_out[idx] = center + params.alpha * lap;
}
"#;

        let shader = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("AXIRO Heat2D"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(shader_src)),
        });
        let pipeline = ctx.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Heat2D Pipeline"),
            layout: None,
            module: &shader,
            entry_point: "main",
            compilation_options: Default::default(),
            cache: None,
        });

        let p_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None, contents: bytemuck::cast_slice(&params), usage: wgpu::BufferUsages::UNIFORM,
        });
        let buf_a = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Grid A"),
            contents: bytemuck::cast_slice(&init_grid),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let buf_b = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Grid B"),
            size: (total * std::mem::size_of::<f32>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let bg_ab = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: p_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: buf_a.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: buf_b.as_entire_binding() },
            ],
        });
        let bg_ba = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: p_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: buf_b.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: buf_a.as_entire_binding() },
            ],
        });

        let mut encoder = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&pipeline);
            let wg = (n + 15) / 16;
            for step in 0..steps {
                pass.set_bind_group(0, if step % 2 == 0 { &bg_ab } else { &bg_ba }, &[]);
                pass.dispatch_workgroups(wg, wg, 1);
            }
        }
        ctx.queue.submit(Some(encoder.finish()));

        let final_buf = if steps % 2 == 0 { &buf_a } else { &buf_b };
        let grid_out = readback_f32(ctx, final_buf, total);
        grid_out[c0 * grid_n + c0] as f64
    }

    pub fn gpu_nbody(n_bodies: usize, steps: usize, dt: f64) -> f64 {
        let Some(ctx) = get_gpu() else {
            return crate::scientific::par_cpu_nbody(n_bodies, steps, dt);
        };

        let mut pos = Vec::with_capacity(n_bodies * 4);
        let vel = vec![0.0f32; n_bodies * 4];
        let mut seed: u64 = 0xCAFE_BABE_1234_5678;
        for _ in 0..n_bodies {
            for _ in 0..3 {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                let v = ((seed >> 33) as f32) / (u32::MAX as f32) - 0.5;
                pos.push(v * 20.0);
            }
            pos.push(1.0f32);
        }

        let params: [f32; 4] = [n_bodies as f32, dt as f32, 0.01, 0.0];
        let shader_src = r#"
struct Params { n_f: f32, dt: f32, eps: f32, _pad: f32 };
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> PosIn: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> PosOut: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> Vel: array<vec4<f32>>;

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = u32(params.n_f);
    let i = gid.x;
    if (i >= n) { return; }

    let pi = PosIn[i];
    var acc = vec3<f32>(0.0, 0.0, 0.0);
    for (var j: u32 = 0u; j < n; j = j + 1u) {
        let pj = PosIn[j];
        let d = pj.xyz - pi.xyz;
        let dist_sq = dot(d, d) + params.eps;
        let inv_dist = inverseSqrt(dist_sq);
        let inv_dist3 = inv_dist * inv_dist * inv_dist;
        acc = acc + d * (pj.w * inv_dist3);
    }

    let v_new = Vel[i].xyz + acc * params.dt;
    Vel[i] = vec4<f32>(v_new, 0.0);
    PosOut[i] = vec4<f32>(pi.xyz + v_new * params.dt, pi.w);
}
"#;

        let shader = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("AXIRO N-Body"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(shader_src)),
        });
        let pipeline = ctx.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("N-Body Pipeline"),
            layout: None,
            module: &shader,
            entry_point: "main",
            compilation_options: Default::default(),
            cache: None,
        });

        let p_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None, contents: bytemuck::cast_slice(&params), usage: wgpu::BufferUsages::UNIFORM,
        });
        let pos_a = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None, contents: bytemuck::cast_slice(&pos),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let pos_b = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: None, size: (pos.len() * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let vel_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None, contents: bytemuck::cast_slice(&vel),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });

        let bg_ab = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: p_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: pos_a.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: pos_b.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: vel_buf.as_entire_binding() },
            ],
        });
        let bg_ba = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: p_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: pos_b.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: pos_a.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: vel_buf.as_entire_binding() },
            ],
        });

        let mut encoder = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&pipeline);
            let wg = ((n_bodies as u32) + 127) / 128;
            for step in 0..steps {
                pass.set_bind_group(0, if step % 2 == 0 { &bg_ab } else { &bg_ba }, &[]);
                pass.dispatch_workgroups(wg, 1, 1);
            }
        }
        ctx.queue.submit(Some(encoder.finish()));

        let v_out = readback_f32(ctx, &vel_buf, vel.len());
        let mut ke = 0.0f64;
        for chunk in v_out.chunks_exact(4) {
            let v2 = (chunk[0] as f64).powi(2) + (chunk[1] as f64).powi(2) + (chunk[2] as f64).powi(2);
            ke += 0.5 * v2;
        }
        ke
    }
}

pub fn gpu_device_info() -> String {
    #[cfg(feature = "gpu")]
    {
        if let Some(ctx) = backend::get_gpu() { return ctx.info_str.clone(); }
        return "GPU tidak terdeteksi (Fallback otomatis ke CPU SIMD/Rayon)".into();
    }
    #[cfg(not(feature = "gpu"))]
    { "Fitur GPU tidak diaktifkan (Build WASM / CPU-Only)".into() }
}

pub fn gpu_matmul(a: &Tensor, b: &Tensor) -> Result<Tensor, String> {
    #[cfg(feature = "gpu")] { return backend::gpu_matmul(a, b); }
    #[cfg(not(feature = "gpu"))] { Ok(a.matmul_cpu_parallel(b)) }
}

pub fn gpu_saxpy(alpha: f64, x: &Tensor, y: &Tensor) -> Result<Tensor, String> {
    #[cfg(feature = "gpu")] { return backend::gpu_saxpy(alpha, x, y); }
    #[cfg(not(feature = "gpu"))]
    {
        let data = x.data.iter().zip(&y.data).map(|(a, b)| alpha * a + b).collect();
        Ok(Tensor::from_vec(x.rows, x.cols, data))
    }
}

pub fn gpu_kernel_1d(expr_wgsl: &str, x: &Tensor) -> Result<Tensor, String> {
    #[cfg(feature = "gpu")] { return backend::gpu_kernel_1d(expr_wgsl, x); }
    #[cfg(not(feature = "gpu"))]
    { let _ = (expr_wgsl, x); Err("Fitur GPU tidak diaktifkan pada build ini".into()) }
}

pub fn gpu_montecarlo_pi(n_samples: usize) -> f64 {
    #[cfg(feature = "gpu")] { return backend::gpu_montecarlo_pi(n_samples); }
    #[cfg(not(feature = "gpu"))] { crate::scientific::par_cpu_montecarlo_pi(n_samples) }
}

pub fn gpu_heat2d(grid_n: usize, steps: usize, alpha: f64) -> f64 {
    #[cfg(feature = "gpu")] { return backend::gpu_heat2d(grid_n, steps, alpha); }
    #[cfg(not(feature = "gpu"))] { crate::scientific::par_cpu_heat2d(grid_n, steps, alpha) }
}

pub fn gpu_nbody(n_bodies: usize, steps: usize, dt: f64) -> f64 {
    #[cfg(feature = "gpu")] { return backend::gpu_nbody(n_bodies, steps, dt); }
    #[cfg(not(feature = "gpu"))] { crate::scientific::par_cpu_nbody(n_bodies, steps, dt) }
}

pub struct GpuLib;

impl AxiroLibrary for GpuLib {
    fn name(&self) -> &'static str { "gpu" }
    fn register(&self, registry: &mut LibraryRegistry) {
        registry.register_fn("gpu_info", |_args| Ok(Value::Str(gpu_device_info())));
        registry.register_fn("gpu_matmul", |args| {
            if args.len() != 2 { return Err("gpu_matmul(A, B) butuh 2 Tensor".into()); }
            match (&args[0], &args[1]) {
                (Value::Tensor(a), Value::Tensor(b)) => Ok(Value::Tensor(gpu_matmul(a, b)?)),
                _ => Err("gpu_matmul(A, B) membutuhkan dua Tensor".into()),
            }
        });
        registry.register_fn("gpu_saxpy", |args| {
            if args.len() != 3 { return Err("gpu_saxpy(alpha, X, Y) butuh 3 argumen".into()); }
            match (&args[0], &args[1], &args[2]) {
                (Value::Scalar(alpha), Value::Tensor(x), Value::Tensor(y)) => {
                    Ok(Value::Tensor(gpu_saxpy(*alpha, x, y)?))
                }
                _ => Err("gpu_saxpy(alpha, X, Y) butuh (Scalar, Tensor, Tensor)".into()),
            }
        });
        registry.register_fn("gpu_kernel_1d", |args| {
            if args.len() != 2 { return Err("gpu_kernel_1d(wgsl_expr, X) butuh 2 argumen".into()); }
            match (&args[0], &args[1]) {
                (Value::Str(expr), Value::Tensor(x)) => Ok(Value::Tensor(gpu_kernel_1d(expr, x)?)),
                _ => Err("gpu_kernel_1d butuh (String WGSL, Tensor)".into()),
            }
        });
        registry.register_fn("gpu_montecarlo_pi", |args| match args.first() {
            Some(Value::Scalar(v)) => Ok(Value::Scalar(gpu_montecarlo_pi(*v as usize))),
            _ => Err("gpu_montecarlo_pi(n_samples) butuh 1 angka".into()),
        });
        registry.register_fn("gpu_heat2d", |args| match (args.get(0), args.get(1), args.get(2)) {
            (Some(Value::Scalar(n)), Some(Value::Scalar(s)), Some(Value::Scalar(a))) => {
                Ok(Value::Scalar(gpu_heat2d(*n as usize, *s as usize, *a)))
            }
            _ => Err("gpu_heat2d(grid_n, steps, alpha) butuh 3 angka".into()),
        });
        registry.register_fn("gpu_nbody", |args| match (args.get(0), args.get(1), args.get(2)) {
            (Some(Value::Scalar(n)), Some(Value::Scalar(s)), Some(Value::Scalar(dt))) => {
                Ok(Value::Scalar(gpu_nbody(*n as usize, *s as usize, *dt)))
            }
            _ => Err("gpu_nbody(n_bodies, steps, dt) butuh 3 angka".into()),
        });
    }
}
