//! AXIRO Scientific Computing, Signal Processing (FFT), Linear Solver (CG), & Hybrid CPU+GPU

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use std::f64::consts::PI;
use std::sync::OnceLock;
use std::time::Instant;

use crate::bytecode::Value;
use crate::gpu;
use crate::metaheuristics::pso_sphere_large_scale;
use crate::plugin::{AxiroLibrary, LibraryRegistry};
use crate::tensor::Tensor;

static START_TIME: OnceLock<Instant> = OnceLock::new();

pub fn clock_ms() -> f64 {
    let t0 = START_TIME.get_or_init(Instant::now);
    t0.elapsed().as_secs_f64() * 1000.0
}

/// 1. 4th-Order Runge-Kutta (RK4) ODE Solver
pub fn cpu_ode_rk4(mut y: f64, mut v: f64, k: f64, c: f64, dt: f64, steps: usize) -> f64 {
    for _ in 0..steps {
        let dy1 = v;
        let dv1 = -k * y - c * v;

        let y2 = y + 0.5 * dt * dy1;
        let v2 = v + 0.5 * dt * dv1;
        let dy2 = v2;
        let dv2 = -k * y2 - c * v2;

        let y3 = y + 0.5 * dt * dy2;
        let v3 = v + 0.5 * dt * dv2;
        let dy3 = v3;
        let dv3 = -k * y3 - c * v3;

        let y4 = y + dt * dy3;
        let v4 = v + dt * dv3;
        let dy4 = v4;
        let dv4 = -k * y4 - c * v4;

        y += (dt / 6.0) * (dy1 + 2.0 * dy2 + 2.0 * dy3 + dy4);
        v += (dt / 6.0) * (dv1 + 2.0 * dv2 + 2.0 * dv3 + dv4);
    }
    y
}

/// 2. Dominant Eigenvalue via Power Iteration
pub fn power_iteration_eigen(a: &Tensor, iters: usize, parallel: bool) -> Result<f64, String> {
    if a.rows != a.cols { return Err("Matriks harus persegi (NxN) untuk power_iteration".into()); }
    let n = a.rows;
    let mut b = Tensor::from_vec(n, 1, vec![1.0 / (n as f64).sqrt(); n]);
    let mut eigenval = 0.0;

    for _ in 0..iters {
        let ab = if parallel { a.matmul_cpu_parallel(&b) } else { a.matmul_cpu_single(&b) };
        let norm = ab.norm_l2().max(1e-12);
        eigenval = ab.data.iter().zip(&b.data).map(|(x, y)| x * y).sum();
        b = Tensor::from_vec(n, 1, ab.data.iter().map(|&x| x / norm).collect());
    }
    Ok(eigenval)
}

/// 3. Conjugate Gradient (CG) Solver untuk Sistem Linear SPD Ax = b (N x N)
/// Membangun matriks tridiagonal SPD (1D Poisson / Power Grid Laplacian) dan menyelesaikan Ax = b.
/// Mengembalikan residual akhir ||b - Ax||_2.
pub fn cg_solve_spd(n: usize, max_iters: usize, parallel: bool) -> f64 {
    let b = vec![1.0f64; n];
    let mut x = vec![0.0f64; n];
    let mut r = b.clone();
    let mut p = r.clone();
    let mut ap = vec![0.0f64; n];

    let mut rs_old: f64 = r.iter().map(|&v| v * v).sum();

    for _ in 0..max_iters {
        // Mat-vec A*p untuk matriks SPD diagonally dominant (2.01 di diagonal, -1 di sub/super-diagonal)
        #[cfg(feature = "parallel")]
        if parallel && n >= 8192 {
            ap.par_iter_mut().enumerate().for_each(|(i, out)| {
                let left = if i > 0 { -p[i - 1] } else { 0.0 };
                let right = if i + 1 < n { -p[i + 1] } else { 0.0 };
                *out = 2.01 * p[i] + left + right;
            });
        } else {
            for i in 0..n {
                let left = if i > 0 { -p[i - 1] } else { 0.0 };
                let right = if i + 1 < n { -p[i + 1] } else { 0.0 };
                ap[i] = 2.01 * p[i] + left + right;
            }
        }
        #[cfg(not(feature = "parallel"))]
        {
            let _ = parallel;
            for i in 0..n {
                let left = if i > 0 { -p[i - 1] } else { 0.0 };
                let right = if i + 1 < n { -p[i + 1] } else { 0.0 };
                ap[i] = 2.01 * p[i] + left + right;
            }
        }

        let p_ap: f64 = p.iter().zip(&ap).map(|(a, b)| a * b).sum();
        if p_ap.abs() < 1e-18 { break; }
        let alpha = rs_old / p_ap;

        for i in 0..n {
            x[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
        }
        let rs_new: f64 = r.iter().map(|&v| v * v).sum();
        if rs_new.sqrt() < 1e-10 { return rs_new.sqrt(); }
        let beta = rs_new / rs_old;
        for i in 0..n {
            p[i] = r[i] + beta * p[i];
        }
        rs_old = rs_new;
    }
    rs_old.sqrt()
}

/// 4. Cooley-Tukey Radix-2 Fast Fourier Transform (FFT) untuk Analisis Sinyal Harmonik
/// Membangkitkan sinyal 50 Hz + harmonik ke-3 (150 Hz) + ke-5 (250 Hz), lalu menghitung spektrum FFT.
/// Mengembalikan Tensor [1 x (n/2)] berisi magnitudo frekuensi.
pub fn fft_harmonic_spectrum(n_raw: usize, fs: f64) -> Tensor {
    let n = n_raw.next_power_of_two().max(16);
    let mut re = vec![0.0f64; n];
    let mut im = vec![0.0f64; n];

    for i in 0..n {
        let t = (i as f64) / fs;
        // Sinyal sistem tenaga 50 Hz + harmonik 150 Hz + 250 Hz
        re[i] = (2.0 * PI * 50.0 * t).sin()
            + 0.35 * (2.0 * PI * 150.0 * t).sin()
            + 0.18 * (2.0 * PI * 250.0 * t).sin();
    }

    // Bit-reversal permutation
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    // Butterfly stages
    let mut len = 2usize;
    while len <= n {
        let ang = -2.0 * PI / (len as f64);
        let wlen_re = ang.cos();
        let wlen_im = ang.sin();
        let half = len / 2;

        for i in (0..n).step_by(len) {
            let (mut w_re, mut w_im) = (1.0f64, 0.0f64);
            for k in 0..half {
                let u_re = re[i + k];
                let u_im = im[i + k];
                let v_re = re[i + k + half] * w_re - im[i + k + half] * w_im;
                let v_im = re[i + k + half] * w_im + im[i + k + half] * w_re;

                re[i + k] = u_re + v_re;
                im[i + k] = u_im + v_im;
                re[i + k + half] = u_re - v_re;
                im[i + k + half] = u_im - v_im;

                let next_w_re = w_re * wlen_re - w_im * wlen_im;
                w_im = w_re * wlen_im + w_im * wlen_re;
                w_re = next_w_re;
            }
        }
        len <<= 1;
    }

    let half_n = n / 2;
    let mags: Vec<f64> = (0..half_n)
        .map(|k| (re[k] * re[k] + im[k] * im[k]).sqrt() * 2.0 / (n as f64))
        .collect();
    Tensor::from_vec(1, half_n, mags)
}

#[inline(always)]
fn xorshift64_f64(state: &mut u64) -> f64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    (x >> 11) as f64 * (1.0 / 9007199254740992.0)
}

pub fn cpu_montecarlo_pi(n_samples: usize) -> f64 {
    let mut rng: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut inside: u64 = 0;
    for _ in 0..n_samples {
        let x = xorshift64_f64(&mut rng);
        let y = xorshift64_f64(&mut rng);
        if x * x + y * y <= 1.0 { inside += 1; }
    }
    4.0 * (inside as f64) / (n_samples.max(1) as f64)
}

pub fn par_cpu_montecarlo_pi(n_samples: usize) -> f64 {
    #[cfg(feature = "parallel")]
    {
        let chunks = rayon::current_num_threads().max(1) * 4;
        let per_chunk = (n_samples / chunks).max(1);
        let total_actual = chunks * per_chunk;
        let inside: u64 = (0..chunks)
            .into_par_iter()
            .map(|cid| {
                let mut rng = 0x517C_C1B7_2722_0A95u64.wrapping_mul((cid as u64) + 1);
                let mut local_in: u64 = 0;
                for _ in 0..per_chunk {
                    let x = xorshift64_f64(&mut rng);
                    let y = xorshift64_f64(&mut rng);
                    if x * x + y * y <= 1.0 { local_in += 1; }
                }
                local_in
            })
            .sum();
        return 4.0 * (inside as f64) / (total_actual as f64);
    }
    #[cfg(not(feature = "parallel"))]
    cpu_montecarlo_pi(n_samples)
}

pub fn cpu_heat2d(grid_n: usize, steps: usize, alpha: f64) -> f64 {
    let mut u = vec![0.0f64; grid_n * grid_n];
    let mut u_next = vec![0.0f64; grid_n * grid_n];
    let c0 = grid_n / 2;
    for dy in -2isize..=2 {
        for dx in -2isize..=2 {
            let y = (c0 as isize + dy).clamp(1, (grid_n - 2) as isize) as usize;
            let x = (c0 as isize + dx).clamp(1, (grid_n - 2) as isize) as usize;
            u[y * grid_n + x] = 100.0;
        }
    }
    for _ in 0..steps {
        for y in 1..(grid_n - 1) {
            let row = y * grid_n;
            for x in 1..(grid_n - 1) {
                let idx = row + x;
                let lap = u[idx - 1] + u[idx + 1] + u[idx - grid_n] + u[idx + grid_n] - 4.0 * u[idx];
                u_next[idx] = u[idx] + alpha * lap;
            }
        }
        std::mem::swap(&mut u, &mut u_next);
    }
    u[c0 * grid_n + c0]
}

pub fn par_cpu_heat2d(grid_n: usize, steps: usize, alpha: f64) -> f64 {
    let mut u = vec![0.0f64; grid_n * grid_n];
    let mut u_next = vec![0.0f64; grid_n * grid_n];
    let c0 = grid_n / 2;
    for dy in -2isize..=2 {
        for dx in -2isize..=2 {
            let y = (c0 as isize + dy).clamp(1, (grid_n - 2) as isize) as usize;
            let x = (c0 as isize + dx).clamp(1, (grid_n - 2) as isize) as usize;
            u[y * grid_n + x] = 100.0;
        }
    }
    #[cfg(feature = "parallel")]
    {
        for _ in 0..steps {
            let u_ref = &u;
            u_next.par_chunks_mut(grid_n).enumerate().for_each(|(y, out_row)| {
                if y == 0 || y == grid_n - 1 { return; }
                let row = y * grid_n;
                for x in 1..(grid_n - 1) {
                    let idx = row + x;
                    let lap = u_ref[idx - 1] + u_ref[idx + 1] + u_ref[idx - grid_n] + u_ref[idx + grid_n] - 4.0 * u_ref[idx];
                    out_row[x] = u_ref[idx] + alpha * lap;
                }
            });
            std::mem::swap(&mut u, &mut u_next);
        }
        return u[c0 * grid_n + c0];
    }
    #[cfg(not(feature = "parallel"))]
    cpu_heat2d(grid_n, steps, alpha)
}

pub fn cpu_nbody(n_bodies: usize, steps: usize, dt: f64) -> f64 {
    let mut pos = vec![[0.0f32; 3]; n_bodies];
    let mut vel = vec![[0.0f32; 3]; n_bodies];
    let mut seed: u64 = 0xCAFE_BABE_1234_5678;
    for p in &mut pos {
        for c in 0..3 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            p[c] = (((seed >> 33) as f32) / (u32::MAX as f32) - 0.5) * 20.0;
        }
    }
    let dt_f = dt as f32;
    let eps = 0.01f32;

    for _ in 0..steps {
        let pos_old = pos.clone();
        for i in 0..n_bodies {
            let pi = pos_old[i];
            let (mut ax, mut ay, mut az) = (0.0f32, 0.0f32, 0.0f32);
            for j in 0..n_bodies {
                let dx = pos_old[j][0] - pi[0];
                let dy = pos_old[j][1] - pi[1];
                let dz = pos_old[j][2] - pi[2];
                let inv_d = (dx * dx + dy * dy + dz * dz + eps).sqrt().recip();
                let inv_d3 = inv_d * inv_d * inv_d;
                ax += dx * inv_d3;
                ay += dy * inv_d3;
                az += dz * inv_d3;
            }
            vel[i][0] += ax * dt_f;
            vel[i][1] += ay * dt_f;
            vel[i][2] += az * dt_f;
            pos[i][0] += vel[i][0] * dt_f;
            pos[i][1] += vel[i][1] * dt_f;
            pos[i][2] += vel[i][2] * dt_f;
        }
    }
    vel.iter().map(|v| 0.5 * ((v[0] as f64).powi(2) + (v[1] as f64).powi(2) + (v[2] as f64).powi(2))).sum()
}

pub fn par_cpu_nbody(n_bodies: usize, steps: usize, dt: f64) -> f64 {
    #[cfg(not(feature = "parallel"))] { return cpu_nbody(n_bodies, steps, dt); }
    #[cfg(feature = "parallel")]
    {
        let mut pos = vec![[0.0f32; 3]; n_bodies];
        let mut vel = vec![[0.0f32; 3]; n_bodies];
        let mut seed: u64 = 0xCAFE_BABE_1234_5678;
        for p in &mut pos {
            for c in 0..3 {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                p[c] = (((seed >> 33) as f32) / (u32::MAX as f32) - 0.5) * 20.0;
            }
        }
        let dt_f = dt as f32;
        let eps = 0.01f32;

        for _ in 0..steps {
            let pos_old = pos.clone();
            pos.par_iter_mut().zip(vel.par_iter_mut()).enumerate().for_each(|(i, (p_out, v_out))| {
                let pi = pos_old[i];
                let (mut ax, mut ay, mut az) = (0.0f32, 0.0f32, 0.0f32);
                for j in 0..n_bodies {
                    let dx = pos_old[j][0] - pi[0];
                    let dy = pos_old[j][1] - pi[1];
                    let dz = pos_old[j][2] - pi[2];
                    let inv_d = (dx * dx + dy * dy + dz * dz + eps).sqrt().recip();
                    let inv_d3 = inv_d * inv_d * inv_d;
                    ax += dx * inv_d3;
                    ay += dy * inv_d3;
                    az += dz * inv_d3;
                }
                v_out[0] += ax * dt_f;
                v_out[1] += ay * dt_f;
                v_out[2] += az * dt_f;
                p_out[0] = pi[0] + v_out[0] * dt_f;
                p_out[1] = pi[1] + v_out[1] * dt_f;
                p_out[2] = pi[2] + v_out[2] * dt_f;
            });
        }
        vel.iter().map(|v| 0.5 * ((v[0] as f64).powi(2) + (v[1] as f64).powi(2) + (v[2] as f64).powi(2))).sum()
    }
}

pub fn hybrid_matmul(a: &Tensor, b: &Tensor, gpu_ratio: f64) -> Result<Tensor, String> {
    if a.cols != b.rows { return Err("Shape mismatch untuk hybrid_matmul".into()); }
    let ratio = gpu_ratio.clamp(0.0, 1.0);
    let gpu_rows = ((a.rows as f64) * ratio).round() as usize;

    if gpu_rows == 0 { return Ok(a.matmul_cpu_parallel(b)); }
    if gpu_rows >= a.rows { return gpu::gpu_matmul(a, b); }

    let split_idx = gpu_rows * a.cols;
    let a_gpu = Tensor::from_vec(gpu_rows, a.cols, a.data[..split_idx].to_vec());
    let a_cpu = Tensor::from_vec(a.rows - gpu_rows, a.cols, a.data[split_idx..].to_vec());

    std::thread::scope(|s| {
        let gpu_handle = s.spawn(|| gpu::gpu_matmul(&a_gpu, b));
        let cpu_res = a_cpu.matmul_cpu_parallel(b);
        let gpu_res = gpu_handle.join().map_err(|_| "GPU thread panic".to_string())??;

        let mut merged = Vec::with_capacity(a.rows * b.cols);
        merged.extend_from_slice(&gpu_res.data);
        merged.extend_from_slice(&cpu_res.data);
        Ok(Tensor::from_vec(a.rows, b.cols, merged))
    })
}

pub fn hybrid_montecarlo_pi(n_samples: usize, gpu_ratio: f64) -> f64 {
    let ratio = gpu_ratio.clamp(0.0, 1.0);
    let n_gpu = ((n_samples as f64) * ratio).round() as usize;
    let n_cpu = n_samples.saturating_sub(n_gpu);

    if n_gpu == 0 { return par_cpu_montecarlo_pi(n_cpu); }
    if n_cpu == 0 { return gpu::gpu_montecarlo_pi(n_gpu); }

    std::thread::scope(|s| {
        let gpu_handle = s.spawn(|| gpu::gpu_montecarlo_pi(n_gpu));
        let pi_cpu = par_cpu_montecarlo_pi(n_cpu);
        let pi_gpu = gpu_handle.join().unwrap_or(pi_cpu);
        (pi_gpu * (n_gpu as f64) + pi_cpu * (n_cpu as f64)) / (n_samples as f64)
    })
}

pub fn hybrid_pso(dim: usize, swarm_size: usize, iters: usize) -> f64 {
    let half = (swarm_size / 2).max(2);
    std::thread::scope(|s| {
        let h1 = s.spawn(|| pso_sphere_large_scale(dim, half, iters));
        let h2 = s.spawn(|| pso_sphere_large_scale(dim, swarm_size.saturating_sub(half).max(2), iters));
        let f1 = h1.join().unwrap_or(f64::INFINITY);
        let f2 = h2.join().unwrap_or(f64::INFINITY);
        f1.min(f2)
    })
}

pub fn benchmark_4_modes_summary(n: usize) -> String {
    let a = Tensor::randn(n, n, 11);
    let b = Tensor::randn(n, n, 22);

    let t0 = Instant::now();
    let _ = a.matmul_cpu_single(&b);
    let ms_cpu = t0.elapsed().as_secs_f64() * 1000.0;

    let t1 = Instant::now();
    let _ = a.matmul_cpu_parallel(&b);
    let ms_par = t1.elapsed().as_secs_f64() * 1000.0;

    let _ = gpu::gpu_matmul(&Tensor::randn(16, 16, 1), &Tensor::randn(16, 16, 2));
    let t2 = Instant::now();
    let _ = gpu::gpu_matmul(&a, &b);
    let ms_gpu = t2.elapsed().as_secs_f64() * 1000.0;

    let t3 = Instant::now();
    let _ = hybrid_matmul(&a, &b, 0.7);
    let ms_hyb = t3.elapsed().as_secs_f64() * 1000.0;

    let mut lines = Vec::new();
    lines.push(format!("=== 4-Mode Scientific MatMul Benchmark ({}x{}) ===", n, n));
    lines.push(format!("GPU Adapter              : {}", gpu::gpu_device_info()));
    lines.push(format!("1. CPU Single-Thread     : {:.2} ms (1.00x)", ms_cpu));
    lines.push(format!("2. Parallel CPU (Rayon)  : {:.2} ms ({:.2}x)", ms_par, ms_cpu / ms_par.max(0.001)));
    lines.push(format!("3. GPU (wgpu Compute)    : {:.2} ms ({:.2}x)", ms_gpu, ms_cpu / ms_gpu.max(0.001)));
    lines.push(format!("4. Hybrid CPU+GPU (70/30): {:.2} ms ({:.2}x)", ms_hyb, ms_cpu / ms_hyb.max(0.001)));
    lines.join("\n")
}

pub struct ScientificLib;

impl AxiroLibrary for ScientificLib {
    fn name(&self) -> &'static str { "scientific" }
    fn register(&self, registry: &mut LibraryRegistry) {
        registry.register_fn("clock_ms", |_| Ok(Value::Scalar(clock_ms())));
        registry.register_fn("cpu_matmul", |args| match (&args[0], &args[1]) {
            (Value::Tensor(a), Value::Tensor(b)) => Ok(Value::Tensor(a.matmul_cpu_single(b))),
            _ => Err("cpu_matmul(A, B) butuh 2 Tensor".into()),
        });
        registry.register_fn("par_cpu_matmul", |args| match (&args[0], &args[1]) {
            (Value::Tensor(a), Value::Tensor(b)) => Ok(Value::Tensor(a.matmul_cpu_parallel(b))),
            _ => Err("par_cpu_matmul(A, B) butuh 2 Tensor".into()),
        });
        registry.register_fn("hybrid_matmul", |args| {
            if args.len() != 3 { return Err("hybrid_matmul(A, B, gpu_ratio) butuh 3 argumen".into()); }
            match (&args[0], &args[1], &args[2]) {
                (Value::Tensor(a), Value::Tensor(b), Value::Scalar(r)) => {
                    Ok(Value::Tensor(hybrid_matmul(a, b, *r)?))
                }
                _ => Err("hybrid_matmul butuh (Tensor, Tensor, Scalar)".into()),
            }
        });
        registry.register_fn("cpu_ode_rk4", |args| {
            if args.len() != 6 { return Err("cpu_ode_rk4(y0, v0, k, c, dt, steps) butuh 6 angka".into()); }
            let nums: Vec<f64> = args.iter().map(|v| match v {
                Value::Scalar(x) => Ok(*x),
                _ => Err("Semua argumen cpu_ode_rk4 harus angka".into()),
            }).collect::<Result<Vec<_>, String>>()?;
            Ok(Value::Scalar(cpu_ode_rk4(nums[0], nums[1], nums[2], nums[3], nums[4], nums[5] as usize)))
        });
        registry.register_fn("cpu_power_eigen", |args| match (args.get(0), args.get(1)) {
            (Some(Value::Tensor(a)), Some(Value::Scalar(it))) => {
                Ok(Value::Scalar(power_iteration_eigen(a, *it as usize, false)?))
            }
            _ => Err("cpu_power_eigen(A, iters) butuh (Tensor, Scalar)".into()),
        });
        registry.register_fn("par_cpu_power_eigen", |args| match (args.get(0), args.get(1)) {
            (Some(Value::Tensor(a)), Some(Value::Scalar(it))) => {
                Ok(Value::Scalar(power_iteration_eigen(a, *it as usize, true)?))
            }
            _ => Err("par_cpu_power_eigen(A, iters) butuh (Tensor, Scalar)".into()),
        });
        registry.register_fn("cpu_cg_solve", |args| match (args.get(0), args.get(1)) {
            (Some(Value::Scalar(n)), Some(Value::Scalar(it))) => {
                Ok(Value::Scalar(cg_solve_spd(*n as usize, *it as usize, false)))
            }
            _ => Err("cpu_cg_solve(n, max_iters) butuh 2 angka".into()),
        });
        registry.register_fn("par_cpu_cg_solve", |args| match (args.get(0), args.get(1)) {
            (Some(Value::Scalar(n)), Some(Value::Scalar(it))) => {
                Ok(Value::Scalar(cg_solve_spd(*n as usize, *it as usize, true)))
            }
            _ => Err("par_cpu_cg_solve(n, max_iters) butuh 2 angka".into()),
        });
        registry.register_fn("fft_spectrum", |args| match (args.get(0), args.get(1)) {
            (Some(Value::Scalar(n)), Some(Value::Scalar(fs))) => {
                Ok(Value::Tensor(fft_harmonic_spectrum(*n as usize, *fs)))
            }
            _ => Err("fft_spectrum(n_samples, fs_hz) butuh 2 angka".into()),
        });
        registry.register_fn("tensor_at", |args| match (args.get(0), args.get(1)) {
            (Some(Value::Tensor(t)), Some(Value::Scalar(idx))) => {
                let i = (*idx as usize).min(t.data.len().saturating_sub(1));
                Ok(Value::Scalar(t.data[i]))
            }
            _ => Err("tensor_at(T, index) butuh (Tensor, Scalar)".into()),
        });
        registry.register_fn("cpu_montecarlo_pi", |args| match args.first() {
            Some(Value::Scalar(n)) => Ok(Value::Scalar(cpu_montecarlo_pi(*n as usize))),
            _ => Err("cpu_montecarlo_pi(n_samples) butuh 1 angka".into()),
        });
        registry.register_fn("par_cpu_montecarlo_pi", |args| match args.first() {
            Some(Value::Scalar(n)) => Ok(Value::Scalar(par_cpu_montecarlo_pi(*n as usize))),
            _ => Err("par_cpu_montecarlo_pi(n_samples) butuh 1 angka".into()),
        });
        registry.register_fn("hybrid_montecarlo_pi", |args| match (args.get(0), args.get(1)) {
            (Some(Value::Scalar(n)), Some(Value::Scalar(r))) => {
                Ok(Value::Scalar(hybrid_montecarlo_pi(*n as usize, *r)))
            }
            _ => Err("hybrid_montecarlo_pi(n_samples, gpu_ratio) butuh 2 angka".into()),
        });
        registry.register_fn("cpu_heat2d", |args| match (args.get(0), args.get(1), args.get(2)) {
            (Some(Value::Scalar(n)), Some(Value::Scalar(s)), Some(Value::Scalar(a))) => {
                Ok(Value::Scalar(cpu_heat2d(*n as usize, *s as usize, *a)))
            }
            _ => Err("cpu_heat2d(grid_n, steps, alpha) butuh 3 angka".into()),
        });
        registry.register_fn("par_cpu_heat2d", |args| match (args.get(0), args.get(1), args.get(2)) {
            (Some(Value::Scalar(n)), Some(Value::Scalar(s)), Some(Value::Scalar(a))) => {
                Ok(Value::Scalar(par_cpu_heat2d(*n as usize, *s as usize, *a)))
            }
            _ => Err("par_cpu_heat2d(grid_n, steps, alpha) butuh 3 angka".into()),
        });
        registry.register_fn("cpu_nbody", |args| match (args.get(0), args.get(1), args.get(2)) {
            (Some(Value::Scalar(n)), Some(Value::Scalar(s)), Some(Value::Scalar(dt))) => {
                Ok(Value::Scalar(cpu_nbody(*n as usize, *s as usize, *dt)))
            }
            _ => Err("cpu_nbody(n_bodies, steps, dt) butuh 3 angka".into()),
        });
        registry.register_fn("par_cpu_nbody", |args| match (args.get(0), args.get(1), args.get(2)) {
            (Some(Value::Scalar(n)), Some(Value::Scalar(s)), Some(Value::Scalar(dt))) => {
                Ok(Value::Scalar(par_cpu_nbody(*n as usize, *s as usize, *dt)))
            }
            _ => Err("par_cpu_nbody(n_bodies, steps, dt) butuh 3 angka".into()),
        });
        registry.register_fn("hybrid_pso", |args| match (args.get(0), args.get(1), args.get(2)) {
            (Some(Value::Scalar(d)), Some(Value::Scalar(sw)), Some(Value::Scalar(it))) => {
                Ok(Value::Scalar(hybrid_pso(*d as usize, *sw as usize, *it as usize)))
            }
            _ => Err("hybrid_pso(dim, swarm, iters) butuh 3 angka".into()),
        });
        registry.register_fn("bench_4_modes", |args| match args.first() {
            Some(Value::Scalar(n)) => Ok(Value::Str(benchmark_4_modes_summary(*n as usize))),
            _ => Err("bench_4_modes(matrix_size) butuh 1 angka".into()),
        });
    }
}
