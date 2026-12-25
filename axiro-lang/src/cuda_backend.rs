//! AXIRO Native NVIDIA CUDA FP64/FP32 Backend (`cudarc` + NVRTC JIT)
//!
//! Aktifkan saat kompilasi pada mesin Windows/Linux yang memiliki NVIDIA CUDA Toolkit:
//!   `cargo run --release --features cuda -- run examples/01_scientific_cpu_gpu/13_cuda_fp64_native.axr`
//!
//! Jika dikompilasi tanpa `--features cuda` (misal di Apple Silicon / AMD / default build),
//! seluruh fungsi `cuda_*` tetap tersedia dan otomatis melakukan fallback aman ke
//! `wgpu` Compute Shader atau CPU FP64 SIMD/Rayon!

use crate::bytecode::Value;
use crate::gpu;
use crate::plugin::{AxiroLibrary, LibraryRegistry};
use crate::tensor::Tensor;

#[cfg(feature = "cuda")]
mod native_cuda {
    use super::*;
    use cudarc::driver::{CudaDevice, LaunchAsync, LaunchConfig};
    use cudarc::nvrtc::compile_ptx;
    use std::sync::Arc;

    pub fn cuda_info() -> String {
        match CudaDevice::new(0) {
            Ok(dev) => format!("NVIDIA CUDA Device #0 Active (Native FP64/FP32 via NVRTC) | Ordinal: {}", dev.ordinal()),
            Err(e) => format!("CUDA Driver tidak tersedia ({:?}) — Fallback otomatis aktif", e),
        }
    }

    /// Native CUDA FP64 Matrix Multiplication (Presisi Ganda 64-bit IEEE-754)
    pub fn cuda_matmul_fp64(a: &Tensor, b: &Tensor) -> Result<Tensor, String> {
        if a.cols != b.rows { return Err("Shape mismatch untuk cuda_matmul_fp64".into()); }
        let dev: Arc<CudaDevice> = match CudaDevice::new(0) {
            Ok(d) => d,
            Err(_) => return Ok(a.matmul_cpu_parallel(b)),
        };

        let kernel_src = r#"
extern "C" __global__ void matmul_fp64(
    const double* __restrict__ A,
    const double* __restrict__ B,
    double* __restrict__ C,
    int M, int K, int N
) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < M && col < N) {
        double acc = 0.0;
        for (int i = 0; i < K; ++i) {
            acc = fma(A[row * K + i], B[i * N + col], acc);
        }
        C[row * N + col] = acc;
    }
}
"#;
        let ptx = compile_ptx(kernel_src).map_err(|e| format!("NVRTC compile error: {:?}", e))?;
        dev.load_ptx(ptx, "axiro_mm", &["matmul_fp64"]).map_err(|e| format!("PTX load error: {:?}", e))?;
        let f = dev.get_func("axiro_mm", "matmul_fp64").ok_or("Kernel matmul_fp64 tidak ditemukan")?;

        let d_a = dev.htod_sync_copy(&a.data).map_err(|e| format!("{:?}", e))?;
        let d_b = dev.htod_sync_copy(&b.data).map_err(|e| format!("{:?}", e))?;
        let mut d_c = dev.alloc_zeros::<f64>(a.rows * b.cols).map_err(|e| format!("{:?}", e))?;

        let cfg = LaunchConfig {
            grid_dim: (((b.cols as u32) + 15) / 16, ((a.rows as u32) + 15) / 16, 1),
            block_dim: (16, 16, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            f.launch(cfg, (&d_a, &d_b, &mut d_c, a.rows as i32, a.cols as i32, b.cols as i32))
                .map_err(|e| format!("CUDA launch error: {:?}", e))?;
        }
        let host_c = dev.dtoh_sync_copy(&d_c).map_err(|e| format!("{:?}", e))?;
        Ok(Tensor::from_vec(a.rows, b.cols, host_c))
    }

    /// Numba-Style Native CUDA FP64 JIT Kernel Compiler (NVRTC)
    pub fn cuda_kernel_fp64(expr_c: &str, x: &Tensor) -> Result<Tensor, String> {
        let dev: Arc<CudaDevice> = match CudaDevice::new(0) {
            Ok(d) => d,
            Err(_) => return gpu::gpu_kernel_1d(expr_c, x),
        };

        let kernel_src = format!(
            r#"
extern "C" __global__ void axiro_user_fp64(const double* X, double* Out, int N) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {{
        double x = X[i];
        Out[i] = {expr};
    }}
}}
"#,
            expr = expr_c
        );

        let ptx = compile_ptx(&kernel_src).map_err(|e| format!("NVRTC error: {:?}", e))?;
        dev.load_ptx(ptx, "axiro_jit", &["axiro_user_fp64"]).map_err(|e| format!("{:?}", e))?;
        let f = dev.get_func("axiro_jit", "axiro_user_fp64").ok_or("Kernel tidak ditemukan")?;

        let n = x.data.len();
        let d_x = dev.htod_sync_copy(&x.data).map_err(|e| format!("{:?}", e))?;
        let mut d_out = dev.alloc_zeros::<f64>(n).map_err(|e| format!("{:?}", e))?;

        let cfg = LaunchConfig::for_num_elems(n as u32);
        unsafe {
            f.launch(cfg, (&d_x, &mut d_out, n as i32)).map_err(|e| format!("{:?}", e))?;
        }
        let host_out = dev.dtoh_sync_copy(&d_out).map_err(|e| format!("{:?}", e))?;
        Ok(Tensor::from_vec(x.rows, x.cols, host_out))
    }
}

pub fn cuda_info() -> String {
    #[cfg(feature = "cuda")] { return native_cuda::cuda_info(); }
    #[cfg(not(feature = "cuda"))]
    {
        format!(
            "CUDA Native feature belum aktif (compile dengan `--features cuda` untuk FP64 NVRTC) | Fallback aktif: {}",
            gpu::gpu_device_info()
        )
    }
}

pub fn cuda_matmul_fp64(a: &Tensor, b: &Tensor) -> Result<Tensor, String> {
    #[cfg(feature = "cuda")] { return native_cuda::cuda_matmul_fp64(a, b); }
    #[cfg(not(feature = "cuda"))] { Ok(a.matmul_cpu_parallel(b)) }
}

pub fn cuda_kernel_fp64(expr_c: &str, x: &Tensor) -> Result<Tensor, String> {
    #[cfg(feature = "cuda")] { return native_cuda::cuda_kernel_fp64(expr_c, x); }
    #[cfg(not(feature = "cuda"))] { gpu::gpu_kernel_1d(expr_c, x) }
}

pub struct CudaLib;

impl AxiroLibrary for CudaLib {
    fn name(&self) -> &'static str { "cuda" }
    fn register(&self, registry: &mut LibraryRegistry) {
        registry.register_fn("cuda_info", |_| Ok(Value::Str(cuda_info())));
        registry.register_fn("cuda_matmul_fp64", |args| {
            if args.len() != 2 { return Err("cuda_matmul_fp64(A, B) butuh 2 Tensor".into()); }
            match (&args[0], &args[1]) {
                (Value::Tensor(a), Value::Tensor(b)) => Ok(Value::Tensor(cuda_matmul_fp64(a, b)?)),
                _ => Err("cuda_matmul_fp64 butuh 2 Tensor".into()),
            }
        });
        registry.register_fn("cuda_kernel_fp64", |args| {
            if args.len() != 2 { return Err("cuda_kernel_fp64(expr, X) butuh 2 argumen".into()); }
            match (&args[0], &args[1]) {
                (Value::Str(expr), Value::Tensor(x)) => Ok(Value::Tensor(cuda_kernel_fp64(expr, x)?)),
                _ => Err("cuda_kernel_fp64 butuh (String CUDA C expr, Tensor)".into()),
            }
        });
    }
}
