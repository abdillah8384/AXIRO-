//! AXIRO Package Manager (`axiro pkg`)
//!
//! Memudahkan pengguna dan komunitas mengelola proyek AXIRO (`axiro.toml`)
//! serta memasang modul/paket pihak ketiga di direktori `axiro_packages/`.

use std::fs;
use std::path::Path;

pub fn pkg_init(project_name: &str) -> Result<String, String> {
    let manifest = format!(
        r#"[package]
name = "{name}"
version = "0.1.0"
edition = "axiro-1.0"
author = "Muhammad Abdillah"

[dependencies]
# Contoh paket standar komunitas AXIRO:
# stats = "0.1.0"
# control_systems = "0.1.0"
"#,
        name = project_name
    );

    fs::write("axiro.toml", manifest).map_err(|e| format!("Gagal membuat axiro.toml: {}", e))?;
    fs::create_dir_all("axiro_packages").map_err(|e| format!("Gagal membuat folder axiro_packages: {}", e))?;
    fs::create_dir_all("src").map_err(|e| format!("Gagal membuat folder src: {}", e))?;

    let main_ax = r#"// Proyek AXIRO baru — dibuat dengan `axiro pkg init`
print("=== Selamat datang di proyek AXIRO v1.0! ===")
print(gpu_info())
"#;
    if !Path::new("src/main.axr").exists() {
        fs::write("src/main.axr", main_ax).map_err(|e| format!("Gagal membuat src/main.axr: {}", e))?;
    }

    Ok(format!("Proyek AXIRO '{}' berhasil diinisialisasi (axiro.toml & src/main.axr).", project_name))
}

pub fn pkg_add(pkg_name: &str) -> Result<String, String> {
    fs::create_dir_all("axiro_packages").map_err(|e| format!("Gagal membuat axiro_packages: {}", e))?;

    // Buat modul paket standar lokal siap `import "axiro_packages/<pkg>.axr"`
    let pkg_code = match pkg_name {
        "stats" => r#"// Paket Komunitas AXIRO: stats v0.1.0
func variance_2(a, b)
    let m = (a + b) / 2.0
    let d1 = a - m
    let d2 = b - m
    return (d1 * d1 + d2 * d2) / 2.0
end
"#,
        "power_systems" => r#"// Paket Komunitas AXIRO: power_systems v0.1.0 (Engineering Tools)
func active_power_3ph(v_ll, i_line, pf)
    return 1.7320508 * v_ll * i_line * pf
end

func reactive_power_3ph(v_ll, i_line, sin_phi)
    return 1.7320508 * v_ll * i_line * sin_phi
end
"#,
        _ => r#"// Paket AXIRO Custom Template
func pkg_version()
    return 1.0
end
"#,
    };

    let pkg_file = format!("axiro_packages/{}.axr", pkg_name);
    fs::write(&pkg_file, pkg_code).map_err(|e| format!("Gagal menulis paket '{}': {}", pkg_file, e))?;

    if Path::new("axiro.toml").exists() {
        let mut toml = fs::read_to_string("axiro.toml").unwrap_or_default();
        let entry = format!("{} = \"0.1.0\"", pkg_name);
        if !toml.contains(&entry) {
            toml.push_str(&format!("{}\n", entry));
            let _ = fs::write("axiro.toml", toml);
        }
    }

    Ok(format!(
        "Paket '{}' terpasang di '{}'. Gunakan: import \"{}\"",
        pkg_name, pkg_file, pkg_file
    ))
}

pub fn pkg_list() -> String {
    let mut out = String::from("=== AXIRO Installed Packages ===\n");
    out.push_str("Built-in Native Libraries:\n");
    out.push_str("  - tensor          (SIMD FMA + Rayon Multi-Core)\n");
    out.push_str("  - autodiff        (Zero-GC Reverse-Mode Wengert Tape)\n");
    out.push_str("  - gpu             (Cross-Platform wgpu: NVIDIA Vulkan/DX12, Apple Metal, AMD)\n");
    out.push_str("  - cuda            (Native NVIDIA CUDA FP64 via NVRTC JIT)\n");
    out.push_str("  - jit             (Cranelift Native x86_64/ARM64 Machine Code JIT)\n");
    out.push_str("  - scientific      (RK4 ODE, Power Eigen, CG Solver, Radix-2 FFT, N-Body, Hybrid CPU+GPU)\n");
    out.push_str("  - metaheuristics  (Large-Scale 10^6-D PSO & Differential Evolution)\n");
    out.push_str("  - axiro-engine    (LP/QP/SOCP/MILP/MIQP, bi-level, tri-level: model ... end + solve())\n");
    out.push_str("  - stdio           (CSV File I/O & Standard Math)\n");

    if let Ok(entries) = fs::read_dir("axiro_packages") {
        let mut locals = Vec::new();
        for e in entries.flatten() {
            if let Some(name) = e.file_name().to_str() {
                locals.push(name.to_string());
            }
        }
        if !locals.is_empty() {
            out.push_str("\nLocal Workspace Packages (axiro_packages/):\n");
            for l in locals {
                out.push_str(&format!("  - {}\n", l));
            }
        }
    }
    out
}
