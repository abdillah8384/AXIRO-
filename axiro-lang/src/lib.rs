pub mod tensor;
pub mod autodiff;
pub mod plugin;
pub mod metaheuristics;
pub mod gpu;
pub mod cuda_backend;
pub mod scientific;
pub mod special;
pub mod symbolic;
pub mod linalg;
pub mod numeric;
pub mod mathlib;
pub mod fastloop;
pub mod lane;
pub mod nd;
pub mod control;
pub mod grid;
pub mod realtime;
pub mod io_lib;
pub mod jit;
pub mod pkg;
pub mod oop;
pub mod aml;
pub mod guard;
pub mod front;
pub mod robot;
mod robot_look;
pub mod sim;
#[cfg(feature = "agent")]
pub mod agent;
pub mod bytecode;

use wasm_bindgen::prelude::*;
use bytecode::{BytecodeCompiler, BytecodeVM};

#[wasm_bindgen]
pub fn run_axiro_web(code: &str) -> String {
    match BytecodeCompiler::compile(code) {
        Ok(prog) => {
            let mut vm = BytecodeVM::new();
            match vm.run(&prog) {
                Ok(_) => vm.output_log.join("\n"),
                Err(e) => format!("Runtime Error: {}", e),
            }
        }
        Err(e) => format!("Compile Error: {}", e),
    }
}
