//! AXIRO Native Machine-Code JIT Compiler (`cranelift-jit`)
//!
//! Mengompilasi loop komputasi skalar AXIRO secara langsung ke native x86_64 / ARM64
//! machine code saat runtime sehingga eksekusi loop di luar operasi Tensor mencapai
//! kecepatan setara bahasa C murni (`-O3`).
//!
//! Aktifkan dengan:
//!   `cargo run --release --features jit -- run examples/01_scientific_cpu_gpu/15_jit_native_speed.axr`
//!
//! Tanpa `--features jit`, fungsi tetap tersedia dengan eksekusi teroptimasi LLVM Rust fallback.

use std::time::Instant;
use crate::bytecode::Value;
use crate::plugin::{AxiroLibrary, LibraryRegistry};

#[cfg(feature = "jit")]
mod cranelift_backend {
    use cranelift::prelude::*;
    use cranelift_jit::{JITBuilder, JITModule};
    use cranelift_module::{Linkage, Module};

    /// Mengompilasi loop penjumlahan polinomial/harmonik langsung ke Native Machine Code:
    ///   double jit_sum_loop(int64_t n) {
    ///       double acc = 0.0;
    ///       for (int64_t i = 1; i <= n; i++) {
    ///           double x = (double)i;
    ///           acc += 1.0 / (x * x); // Basel series -> pi^2 / 6
    ///       }
    ///       return acc;
    ///   }
    pub fn jit_basel_series(n: i64) -> Result<(f64, f64), String> {
        let t_compile = std::time::Instant::now();

        let mut flag_builder = settings::builder();
        flag_builder.set("opt_level", "speed").map_err(|e| format!("{:?}", e))?;
        let isa_builder = cranelift_native::builder().map_err(|e| format!("{}", e))?;
        let isa = isa_builder.finish(settings::Flags::new(flag_builder)).map_err(|e| format!("{}", e))?;

        let builder = JITBuilder::with_isa(isa, cranelift_module::default_libcall_names());
        let mut module = JITModule::new(builder);
        let mut ctx = module.make_context();

        ctx.func.signature.params.push(AbiParam::new(types::I64));
        ctx.func.signature.returns.push(AbiParam::new(types::F64));

        let mut fb_ctx = FunctionBuilderContext::new();
        {
            let mut fb = FunctionBuilder::new(&mut ctx.func, &mut fb_ctx);
            let entry_block = fb.create_block();
            let loop_header = fb.create_block();
            let loop_body = fb.create_block();
            let exit_block = fb.create_block();

            fb.append_block_params_for_function_params(entry_block);
            fb.switch_to_block(entry_block);
            let n_val = fb.block_params(entry_block)[0];

            let var_i = Variable::from_u32(0);
            let var_acc = Variable::from_u32(1);
            fb.declare_var(var_i, types::I64);
            fb.declare_var(var_acc, types::F64);

            let one_i = fb.ins().iconst(types::I64, 1);
            let zero_f = fb.ins().f64const(0.0);
            fb.def_var(var_i, one_i);
            fb.def_var(var_acc, zero_f);
            fb.ins().jump(loop_header, &[]);

            fb.switch_to_block(loop_header);
            let cur_i = fb.use_var(var_i);
            let cond = fb.ins().icmp(IntCC::SignedLessThanOrEqual, cur_i, n_val);
            fb.ins().brif(cond, loop_body, &[], exit_block, &[]);

            fb.switch_to_block(loop_body);
            let i_val = fb.use_var(var_i);
            let acc_val = fb.use_var(var_acc);
            let x_f = fb.ins().fcvt_from_sint(types::F64, i_val);
            let x2 = fb.ins().fmul(x_f, x_f);
            let one_f = fb.ins().f64const(1.0);
            let term = fb.ins().fdiv(one_f, x2);
            let new_acc = fb.ins().fadd(acc_val, term);
            let next_i = fb.ins().iadd_imm(i_val, 1);
            fb.def_var(var_acc, new_acc);
            fb.def_var(var_i, next_i);
            fb.ins().jump(loop_header, &[]);

            fb.switch_to_block(exit_block);
            let final_acc = fb.use_var(var_acc);
            fb.ins().return_(&[final_acc]);

            fb.seal_all_blocks();
            fb.finalize();
        }

        let func_id = module
            .declare_function("axiro_jit_basel", Linkage::Export, &ctx.func.signature)
            .map_err(|e| format!("{:?}", e))?;
        module.define_function(func_id, &mut ctx).map_err(|e| format!("{:?}", e))?;
        module.clear_context(&mut ctx);
        module.finalize_definitions().map_err(|e| format!("{:?}", e))?;

        let code_ptr = module.get_finalized_function(func_id);
        let compile_ms = t_compile.elapsed().as_secs_f64() * 1000.0;

        let jit_fn: extern "C" fn(i64) -> f64 = unsafe { std::mem::transmute(code_ptr) };
        let res = jit_fn(n);
        Ok((res, compile_ms))
    }

    pub fn jit_status() -> String {
        "Cranelift Native JIT Active (x86_64/ARM64 Machine Code Generation)".into()
    }
}

pub fn jit_status() -> String {
    #[cfg(feature = "jit")]
    { return cranelift_backend::jit_status(); }
    #[cfg(not(feature = "jit"))]
    { "Cranelift JIT feature belum aktif (gunakan `--features jit` untuk native codegen; mode saat ini: LLVM AOT Kernel Fallback)".into() }
}

/// Menjalankan komputasi seri Basel sum(1/i^2) untuk i=1..N di Native JIT (atau fallback LLVM AOT)
pub fn run_jit_basel(n: usize) -> Result<(f64, f64, f64), String> {
    #[cfg(feature = "jit")]
    {
        let t_exec_start = Instant::now();
        let (val, comp_ms) = cranelift_backend::jit_basel_series(n as i64)?;
        let total_ms = t_exec_start.elapsed().as_secs_f64() * 1000.0;
        let exec_ms = (total_ms - comp_ms).max(0.001);
        return Ok((val, comp_ms, exec_ms));
    }
    #[cfg(not(feature = "jit"))]
    {
        let t0 = Instant::now();
        let mut acc = 0.0f64;
        for i in 1..=(n as u64) {
            let x = i as f64;
            acc += 1.0 / (x * x);
        }
        let exec_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok((acc, 0.0, exec_ms))
    }
}

pub struct JitLib;

impl AxiroLibrary for JitLib {
    fn name(&self) -> &'static str { "jit" }
    fn register(&self, registry: &mut LibraryRegistry) {
        registry.register_fn("jit_info", |_| Ok(Value::Str(jit_status())));
        registry.register_fn("jit_basel_pi", |args| {
            let n = match args.first() {
                Some(Value::Scalar(v)) => *v as usize,
                _ => return Err("jit_basel_pi(n) butuh 1 angka".into()),
            };
            let (sum, comp_ms, exec_ms) = run_jit_basel(n)?;
            let pi_est = (sum * 6.0).sqrt();
            Ok(Value::Str(format!(
                "JIT Basel Pi (N={}) = {:.10} | JIT Compile: {:.2} ms | Exec: {:.2} ms",
                n, pi_est, comp_ms, exec_ms
            )))
        });
    }
}
