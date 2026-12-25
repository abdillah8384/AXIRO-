use std::{env, fs, time::Instant};
use axiro::bytecode::{BytecodeCompiler, BytecodeVM};
use axiro::{cuda_backend, gpu, jit, pkg};
use axiro::metaheuristics::{de_sphere_large_scale, pso_sphere_large_scale};
use axiro::scientific::benchmark_4_modes_summary;
use axiro::tensor::train_mlp_xor;

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        println!("AXIRO v1.0.1 — ML/DL, Mathematical Optimization (AXIRO Engine), Scientific, Metaheuristics & GPU Language");
        println!("Developed by Assoc. Prof. Dr. Eng. Ir. Muhammad Abdillah, S.T., M.T., IPM, ASEAN Eng.");
        println!("Department of Electrical Engineering, Universitas Pertamina\n");
        println!("Penggunaan:");
        println!("  axiro run <file.axr>        Jalankan program AXIRO");
        println!("  axiro plot <file.axr> [--format svg|pdf|png] [--dpi 600] [--out folder]");
        println!("                             Jalankan lalu simpan semua gambar (bawaan: pdf)");
        println!("  axiro analyze <file.axr>    Jenis masalah, solver yang cocok, dan peringatan model");
        println!("  axiro assist \"tujuan\"      Susun, jalankan, dan periksa program dari kalimat (memakai model bahasa)");
        println!("  axiro sim file.axr --out hasil.gif  Simulasi 3D menjadi GIF, PNG, atau CSV");
        println!("  axiro convert <lama> <baru>  Ubah ejaan program dalam folder ke ejaan AXIRO");
        println!("  axiro disasm <file.axr>     Lihat Bytecode disassembly");
        println!("  axiro gpu-info             Cek GPU (wgpu Vulkan/DX12/Metal), CUDA FP64 & Cranelift JIT");
        println!("  axiro bench                Jalankan Benchmark 4 Mode + MLP + PSO/DE 10^6-D + JIT");
        println!("  axiro pkg init <nama>      Inisialisasi proyek AXIRO baru (axiro.toml)");
        println!("  axiro pkg add <paket>      Pasang paket modul (contoh: stats, power_systems)");
        println!("  axiro pkg list             Tampilkan semua library & paket terpasang");
        return;
    }

    match args[1].as_str() {
        "gpu-info" => {
            println!("AXIRO wgpu Engine : {}", gpu::gpu_device_info());
            println!("AXIRO CUDA Engine : {}", cuda_backend::cuda_info());
            println!("AXIRO JIT Engine  : {}", jit::jit_status());
        }
        "pkg" => {
            let sub = args.get(2).map(|s| s.as_str()).unwrap_or("list");
            match sub {
                "init" => {
                    let name = args.get(3).map(|s| s.as_str()).unwrap_or("my_axiro_app");
                    match pkg::pkg_init(name) {
                        Ok(msg) => println!("{}", msg),
                        Err(e) => eprintln!("Error: {}", e),
                    }
                }
                "add" => {
                    let name = args.get(3).expect("Masukkan nama paket (contoh: axiro pkg add power_systems)");
                    match pkg::pkg_add(name) {
                        Ok(msg) => println!("{}", msg),
                        Err(e) => eprintln!("Error: {}", e),
                    }
                }
                "list" => println!("{}", pkg::pkg_list()),
                _ => println!("Sub-perintah pkg tidak dikenal. Gunakan: init, add, atau list."),
            }
        }
        // Isi gambar dari blok `figure` sebagai larik JSON
        "figures" => {
            let path = args.get(2).expect("Masukkan path file .axr");
            let code = fs::read_to_string(path).expect("Gagal membaca file");
            let mut vm = BytecodeVM::new();
            match BytecodeCompiler::compile(&code).and_then(|p| vm.run(&p)) {
                Ok(()) => println!("[{}]", vm.figures.join(",")),
                Err(e) => { eprintln!("Error: {}", e); std::process::exit(1) }
            }
        }
        // Jalankan simulasi 3D tanpa layar lalu simpan hasilnya
        "sim" => {
            let Some(path) = args.get(2) else { eprintln!("Pemakaian: axiro sim <file.axr> [--out hasil.gif|hasil.png|hasil.csv] [--at 5] [--limit 10] [--width 720] [--fps 15] [--speed 1] [--dark]"); std::process::exit(2) };
            axiro::robot::script(path);
            let opt = |n: &str| args.iter().position(|a| a == n).and_then(|i| args.get(i + 1)).cloned();
            let go = || -> Result<(), String> {
                let n = |k: &str, d: f64| opt(k).map_or(Ok(d), |v| v.parse::<f64>().ok().filter(|v| v.is_finite() && *v >= 0.0).ok_or(format!("{k} harus angka")));
                let (w, fps, sp) = ((n("--width", 720.0)? as usize).clamp(200, 3840), n("--fps", 15.0)?.clamp(1.0, 50.0), n("--speed", 1.0)?.clamp(0.01, 100.0));
                axiro::sim::set_limit(n("--limit", 10.0)?.max(0.01));
                let code = fs::read_to_string(path).map_err(|e| format!("Gagal membaca '{}': {}", path, e))?;
                let mut vm = BytecodeVM::new();
                let r = BytecodeCompiler::compile(&code).and_then(|p| vm.run(&p));
                println!("{}", vm.output_log.join("\n")); r?;
                let s = axiro::sim::close().ok_or("skrip ini tidak memuat blok 'scene'")?;
                let (dark, cam, pan) = (args.iter().any(|a| a == "--dark"), (0.0, 0.0, 1.0), (0.0, 0.0));
                let out = opt("--out").unwrap_or_else(|| format!("{}.gif", std::path::Path::new(path).file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or("simulasi".into())));
                let b = match std::path::Path::new(&out).extension().and_then(|e| e.to_str()) { Some("gif") => s.gif(cam, pan, dark, w, fps, sp, |_| {})?, Some("png") => s.png(opt("--at").and_then(|v| v.parse().ok()), cam, pan, dark, w)?, Some("csv") => s.csv().into_bytes(), _ => return Err("--out harus berakhiran .gif, .png, atau .csv".into()) };
                fs::write(&out, b).map_err(|e| format!("Gagal menyimpan '{out}': {e}"))?; println!("{out}"); Ok(())
            };
            if let Err(e) = go() { eprintln!("Error: {e}"); std::process::exit(1) }
        }
        "plot" => {
            let Some(path) = args.get(2) else { eprintln!("Pemakaian: axiro plot <file.axr> [--format svg|pdf|png] [--dpi 600] [--out folder]"); std::process::exit(2) };
            let opt = |n: &str, d: &str| args.iter().position(|a| a == n).and_then(|i| args.get(i + 1)).cloned().unwrap_or(d.into());
            let (ext, out) = (opt("--format", "pdf"), opt("--out", "."));
            let go = || -> Result<usize, String> {
                let dpi: f64 = opt("--dpi", "600").parse().map_err(|_| "dpi harus angka".to_string())?;
                let code = fs::read_to_string(path).map_err(|e| format!("Gagal membaca '{}': {}", path, e))?;
                let mut vm = BytecodeVM::new();
                BytecodeCompiler::compile(&code).and_then(|p| vm.run(&p))?;
                if let Some(s) = axiro::sim::close() { vm.figures.extend(s.figures()); }
                fs::create_dir_all(&out).map_err(|e| e.to_string())?;
                let stem = std::path::Path::new(path).file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or("gambar".into());
                for (i, raw) in vm.figures.iter().enumerate() {
                    let f = axiro_plot::build(raw).map_err(|e| format!("gambar {}: {}", i + 1, e))?;
                    let to = std::path::Path::new(&out).join(format!("{}_{:02}.{}", stem, i + 1, ext));
                    fs::write(&to, axiro_plot::export(&f, &ext, dpi)?).map_err(|e| e.to_string())?;
                    println!("{}", to.display());
                }
                Ok(vm.figures.len())
            };
            match go() { Ok(0) => println!("Skrip ini tidak memuat blok 'figure'."), Ok(_) => {} Err(e) => { eprintln!("Error: {}", e); std::process::exit(1) } }
        }
        "solver" => {
            let (what, id) = (args.get(2).map(String::as_str).unwrap_or(""), args.get(3).map(String::as_str).unwrap_or(""));
            let r = match what {
                "install" if !id.is_empty() => args[3..].iter().try_fold(String::new(), |t, id| { println!("Mengunduh dan memasang {id}..."); axiro_bridge::install::install(id).map(|m| format!("{t}{id}: {m}\n")) }).map(|t| t.trim_end().to_string()),
                "list" => { for f in axiro_bridge::scan().iter().filter(|f| f.callable && (f.path.is_some() || f.install_mb.is_some())) { println!("{:<9} {:<10} {}", f.entry.id, f.entry.name, f.path.as_deref().map(|p| format!("terpasang: {p}")).unwrap_or(format!("belum terpasang (axiro solver install {})", f.entry.id))); } return; }
                "remove" => axiro_bridge::install::remove(id).map(|_| format!("{id} dihapus")),
                "test" => axiro_bridge::self_test(id),
                _ => Err("gunakan: axiro solver list | install <nama...> | test <nama> | remove <nama>".into()),
            };
            match r { Ok(m) => println!("{m}"), Err(e) => { eprintln!("Error: {e}"); std::process::exit(1) } }
        }
        #[cfg(feature = "agent")]
        "assist" => {
            use axiro::agent as ag;
            let die = |e: String| -> ! { eprintln!("Error: {e}"); std::process::exit(1) };
            let (mut goal, mut o, mut out, mut c, mut save) = (Vec::new(), ag::Options::default(), None, ag::load_config(), false);
            let mut it = args[2..].iter();
            while let Some(a) = it.next() {
                let mut v = || it.next().cloned().unwrap_or_else(|| die(format!("{a} memerlukan nilai")));
                match a.as_str() {
                    "--data" => o.data.push(v().into()),
                    "--steps" => o.steps = v().parse().unwrap_or_else(|_| die("--steps harus angka 1 sampai 20".into())),
                    "--out" => out = Some(v()),
                    "--model" => { c.model = v(); save = true }
                    "--url" => { c.url = v(); if c.url.contains("/v1") { c.kind = "openai".into(); } else { c.kind = "ollama".into(); } save = true }
                    "--models" => { match ag::llm::models(&c) { Ok(m) => println!("{}", m.join("\n")), Err(e) => die(e) } return }
                    x if x.starts_with("--") => die(format!("pilihan {x} tidak dikenal")),
                    x => goal.push(x.to_string()),
                }
            }
            if save { match ag::save_config(&c) { Ok(p) => println!("Pengaturan disimpan: {}", p.display()), Err(e) => die(e) } }
            if goal.is_empty() { if save { return } println!("Pemakaian: axiro assist \"tujuan\" [--data data.csv] [--steps 6] [--out hasil.axr] [--model qwen2.5-coder] [--url alamat]"); std::process::exit(2) }
            if let Some(p) = &out { if std::path::Path::new(p).exists() { die(format!("'{p}' sudah ada dan tidak akan ditimpa; pilih nama lain")) } }
            let r = ag::run(&goal.join(" "), c, &o).unwrap_or_else(|e| die(e));
            for l in &r.log { println!("[assist] {l}"); }
            println!("\n{}", r.trial.output);
            if let Some(e) = &r.trial.error { println!("Error: {e}"); }
            if let (Some(p), "done") = (&out, r.status) { fs::copy(r.folder.join("program.axr"), p).unwrap_or_else(|e| die(e.to_string())); println!("\nDisalin ke {p}"); }
            if r.status != "done" { std::process::exit(1) }
        }
        // Ubah ejaan lama ke ejaan AXIRO; hanya disimpan bila programnya tetap sama persis
        "convert" => {
            let die = |e: String| -> ! { eprintln!("Error: {e}"); std::process::exit(1) };
            let (Some(from), Some(to)) = (args.get(2), args.get(3)) else { println!("Pemakaian: axiro convert <folder lama> <folder baru>"); std::process::exit(2) };
            let (from, to) = (std::path::PathBuf::from(from), std::path::absolute(to).unwrap_or_else(|e| die(e.to_string())));
            let from = std::path::absolute(&from).ok().filter(|f| f.is_dir()).unwrap_or_else(|| die(format!("'{}' bukan folder", from.display())));
            if to.exists() { die(format!("'{}' sudah ada dan tidak akan ditimpa", to.display())); }
            fn walk(d: &std::path::Path, o: &mut Vec<std::path::PathBuf>) { if let Ok(r) = fs::read_dir(d) { for e in r.flatten() { let p = e.path(); if p.is_dir() { walk(&p, o) } else { o.push(p) } } } }
            let mut v = vec![]; walk(&from, &mut v); v.sort();
            if to.starts_with(&from) { die("folder baru tidak boleh berada di dalam folder lama".into()); }
            let (mut n, mut keep) = (0, 0);
            for p in v {
                let q = to.join(p.strip_prefix(&from).unwrap());
                fs::create_dir_all(q.parent().unwrap()).unwrap_or_else(|e| die(e.to_string()));
                let old = if p.extension().is_some_and(|e| e == "axr" || e == "ax") { fs::read_to_string(&p).ok() } else { None };
                let Some(old) = old else { fs::copy(&p, &q).unwrap_or_else(|e| die(e.to_string())); continue };
                let new = axiro::front::modern(&old);
                let _ = std::env::set_current_dir(p.parent().unwrap());
                let sig = |c: &str| BytecodeCompiler::compile(c).map(|p| format!("{:?}{:?}{}", p.instructions, p.constants, p.num_locals));
                let same = match (sig(&old), sig(&new)) { (Ok(a), Ok(b)) => a == b, (Err(a), Err(b)) => a == b, _ => false };
                if !same { keep += 1; println!("tidak diubah: {}", p.display()); }
                fs::write(&q, if same { n += 1; &new } else { &old }).unwrap_or_else(|e| die(e.to_string()));
            }
            println!("{n} program memakai ejaan AXIRO, {keep} dibiarkan. Hasil: {}", to.display());
        }
        "analyze" => {
            let path = args.get(2).expect("Masukkan path file .axr");
            let code = fs::read_to_string(path).expect("Gagal membaca file");
            let mut vm = BytecodeVM::new();
            let r = BytecodeCompiler::compile(&code).and_then(|p| vm.run(&p));
            for a in &vm.advice { println!("model {}\n{}\n", a.name, axiro::aml::show(&axiro::bytecode::Value::Record(std::sync::Arc::new(a.record())))); }
            if vm.advice.is_empty() { println!("Tidak ada blok 'model' yang dijalankan."); }
            if let Err(e) = r { eprintln!("Error: {}", e); std::process::exit(1); }
        }
        "run" => {
            let path = args.get(2).expect("Masukkan path file .axr");
            axiro::robot::script(path);
            let code = fs::read_to_string(path).expect("Gagal membaca file");
            let t_comp = Instant::now();
            let prog = BytecodeCompiler::compile(&code).unwrap_or_else(|e| { eprintln!("Compile Error: {}", e); std::process::exit(1) });
            let dt_comp = t_comp.elapsed();

            let mut vm = BytecodeVM::new();
            let t_run = Instant::now();
            let res = vm.run(&prog);
            let dt_run = t_run.elapsed();

            for line in &vm.output_log { println!("{}", line); }
            if let Err(e) = res {
                eprintln!("Runtime Error: {}", e);
                std::process::exit(1);
            }
            if axiro::sim::close().is_some() { println!("\n[Simulasi 3D: buka di AXIRO Studio, atau simpan dengan: axiro sim {} --out gerak.gif]", path); }
            if !vm.figures.is_empty() {
                println!("\n[{} gambar: buka di AXIRO Studio, atau simpan dengan: axiro plot {}]", vm.figures.len(), path);
            }
            if !vm.plot_data.is_empty() {
                println!("\n[Telemetry Recorded: {} series]", vm.plot_data.len());
                for (name, pts) in &vm.plot_data {
                    println!("  - '{}': {} titik data", name, pts.len());
                }
            }
            println!("\n[Compile: {:?} | Execute: {:?}]", dt_comp, dt_run);
        }
        "disasm" => {
            let path = args.get(2).expect("Masukkan path file .axr");
            let code = fs::read_to_string(path).expect("Gagal membaca file");
            let prog = BytecodeCompiler::compile(&code).unwrap_or_else(|e| { eprintln!("Compile Error: {}", e); std::process::exit(1) });
            println!("{}", prog.disassemble());
        }
        "bench" => {
            println!("{}", benchmark_4_modes_summary(512));
            println!();
            let t_mlp = Instant::now();
            let (loss, _) = train_mlp_xor(10_000, 0.5);
            println!("Train MLP (10k epochs)           : {:?} (Final Loss: {:.6})", t_mlp.elapsed(), loss);
            let t_pso = Instant::now();
            let best_pso = pso_sphere_large_scale(1_000_000, 16, 10);
            println!("Metaheuristic PSO (D=10^6, 16x10): {:?} (Best Fitness: {:.2})", t_pso.elapsed(), best_pso);
            let t_de = Instant::now();
            let best_de = de_sphere_large_scale(1_000_000, 12, 8);
            println!("Metaheuristic DE  (D=10^6, 12x8) : {:?} (Best Fitness: {:.2})", t_de.elapsed(), best_de);
            if let Ok((sum, comp_ms, exec_ms)) = jit::run_jit_basel(20_000_000) {
                println!("Cranelift/Native Loop (20M iters): {:.2} ms (compile {:.2} ms) | Pi = {:.8}", exec_ms, comp_ms, (sum * 6.0).sqrt());
            }
        }
        _ => println!("Perintah tidak dikenal."),
    }
}
