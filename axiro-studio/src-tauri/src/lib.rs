mod figures;
mod simulation;
mod workspace;

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::Instant;
use serde::Serialize;
use axiro::bytecode::{BytecodeCompiler, BytecodeVM};
use axiro::{cuda_backend, gpu, jit, pkg};
use axiro::metaheuristics::{de_sphere_large_scale, pso_sphere_with_history};
use axiro::scientific::benchmark_4_modes_summary;
use axiro::tensor::train_mlp_xor;

#[derive(Serialize)]
struct RunResult {
    output: String,
    disassembly: String,
    plot_data: HashMap<String, Vec<(f64, f64)>>,
    /// Gambar dari blok `figure ... end`, masing-masing teks JSON
    figures: Vec<String>,
    advice: Vec<Advice>,
    solves: Vec<Solve>,
    /// galat saat berjalan; keluaran dan gambar sebelum galat tetap dikirim
    error: Option<String>,
    compile_ms: f64,
    exec_ms: f64,
    instructions: usize,
    constants: usize,
    locals: usize,
}

#[derive(Serialize)]
struct BenchResult {
    summary_4_modes: String,
    mlp_10k_ms: f64,
    mlp_loss: f64,
    pso_1m_ms: f64,
    pso_fitness: f64,
    pso_history: Vec<f64>,
    de_1m_ms: f64,
    de_fitness: f64,
}

#[derive(Serialize)]
struct HardwareInfo {
    wgpu: String,
    cuda: String,
    jit: String,
    cpu_threads: usize,
}

#[derive(Serialize)]
struct SaveResult {
    path: String,
    name: String,
}

/// Folder kerja saat Studio dibuka; dipakai untuk tab yang belum disimpan.
static STARTUP_DIR: OnceLock<PathBuf> = OnceLock::new();
/// Folder kerja berlaku untuk seluruh proses, jadi hanya satu skrip boleh memakainya.
static WORKDIR_LOCK: Mutex<()> = Mutex::new(());

fn startup_dir() -> &'static Path {
    STARTUP_DIR.get_or_init(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")))
}

/// Menjadikan folder skrip sebagai folder kerja selama nilai ini hidup, sehingga
/// `import`, `load_csv`, dan `save_csv` beralamat relatif mengikuti lokasi skrip.
/// Folder kerja semula dipulihkan ketika nilai ini dilepas.
struct ScriptDir {
    _lock: MutexGuard<'static, ()>,
}

impl ScriptDir {
    fn enter(script_path: Option<&str>) -> Result<Self, String> {
        let lock = WORKDIR_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let startup = startup_dir();
        let dir = script_path
            .and_then(|p| Path::new(p).parent())
            .filter(|d| !d.as_os_str().is_empty())
            .unwrap_or(startup);
        std::env::set_current_dir(dir)
            .map_err(|e| format!("Gagal membuka folder skrip '{}': {}", dir.display(), e))?;
        Ok(ScriptDir { _lock: lock })
    }
}

impl Drop for ScriptDir {
    fn drop(&mut self) {
        let _ = std::env::set_current_dir(startup_dir());
    }
}

#[tauri::command]
fn get_hardware_info() -> HardwareInfo {
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    HardwareInfo {
        wgpu: gpu::gpu_device_info(),
        cuda: cuda_backend::cuda_info(),
        jit: jit::jit_status(),
        cpu_threads: threads,
    }
}

#[tauri::command]
fn list_axiro_packages() -> String {
    pkg::pkg_list()
}

#[tauri::command]
fn add_axiro_package(name: String, script_path: Option<String>) -> Result<String, String> {
    let _dir = ScriptDir::enter(script_path.as_deref())?;
    pkg::pkg_add(&name)
}

#[tauri::command]
fn save_file_direct(path: String, content: String) -> Result<SaveResult, String> {
    fs::write(&path, content).map_err(|e| format!("Failed to save '{}': {}", path, e))?;
    let name = Path::new(&path)
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| "script.axr".to_string());
    Ok(SaveResult { path, name })
}

#[tauri::command]
async fn save_file_as_dialog(suggested_name: String, content: String) -> Result<Option<SaveResult>, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let default_name = if suggested_name.ends_with(".axr") {
            suggested_name
        } else {
            format!("{}.axr", suggested_name.strip_suffix(".ax").unwrap_or(&suggested_name))
        };
        let picked = rfd::FileDialog::new()
            .set_title("Save AXIRO Script As")
            .set_file_name(&default_name)
            .add_filter("AXIRO Script", &["axr"])
            .add_filter("All Files", &["*"])
            .save_file();

        if let Some(mut path) = picked {
            if path.extension().is_none() {
                path.set_extension("axr");
            }
            fs::write(&path, content)
                .map_err(|e| format!("Failed to save '{}': {}", path.display(), e))?;
            let name = path
                .file_name()
                .map(|n| n.to_string_lossy().to_string())
                .unwrap_or_else(|| "script.axr".to_string());
            Ok(Some(SaveResult {
                path: path.display().to_string(),
                name,
            }))
        } else {
            Ok(None)
        }
    })
    .await
    .map_err(|e| format!("Save As dialog error: {}", e))?
}

/// Keterangan solver untuk tiap blok model yang dijalankan.
#[derive(Serialize)]
struct Advice { name: String, class: &'static str, levels: usize, vars: usize, integers: usize, cons: usize, nnz: usize, sparsity: f64, engine: &'static str, reason: String, warnings: Vec<String> }
impl From<&axiro::aml::advisor::Advice> for Advice {
    fn from(a: &axiro::aml::advisor::Advice) -> Self {
        let s = &a.sig;
        Advice { name: a.name.clone(), class: s.class(), levels: s.levels, vars: s.n, integers: s.n_int, cons: s.m, nnz: s.nnz, sparsity: s.sparsity(), engine: a.engine, reason: a.reason.clone(), warnings: a.warnings.clone() }
    }
}

/// Ringkasan satu `solve` untuk jalur solver: hasil, pemeriksaan ulang, dan kendala yang bertentangan.
#[derive(Serialize)]
struct Solve { name: String, status: String, engine: String, obj: Option<f64>, bound: Option<f64>, gap: Option<f64>, viol: Option<f64>, lower_gap: Option<f64>, nodes: Option<f64>, time_ms: Option<f64>, conflict: Vec<String> }
impl Solve {
    fn new(name: &str, r: &axiro::aml::Record) -> Self {
        use axiro::bytecode::Value as V;
        let n = |k: &str| match r.get(k) { Ok(V::Scalar(x)) if x.is_finite() => Some(x), _ => None };
        let s = |k: &str| match r.get(k) { Ok(V::Str(x)) => x, _ => String::new() };
        let conflict = match r.get("conflict") { Ok(V::List(l)) => l.iter().map(axiro::aml::show).collect(), _ => vec![] };
        Solve { name: name.into(), status: s("status"), engine: s("engine"), obj: n("obj"), bound: n("bound"), gap: n("gap"), viol: n("viol"), lower_gap: n("lower_gap"), nodes: n("nodes"), time_ms: n("time_ms"), conflict }
    }
}

type Llm = axiro_agent::llm::Config;
#[tauri::command]
async fn agent_models(config: Llm) -> Result<Vec<String>, String> {
    tauri::async_runtime::spawn_blocking(move || axiro_agent::llm::models(&config)).await.map_err(|e| e.to_string())?
}
#[tauri::command]
async fn agent_diagnose(code: String, error: String, config: Option<Llm>) -> Result<axiro_agent::Proposal, String> {
    tauri::async_runtime::spawn_blocking(move || axiro_agent::diagnose(&code, &error, config.as_ref())).await.map_err(|e| e.to_string())?
}
#[tauri::command]
async fn agent_ask(question: String, code: String, context: String, config: Llm) -> Result<String, String> {
    tauri::async_runtime::spawn_blocking(move || axiro_agent::ask(&question, &code, &context, &config)).await.map_err(|e| e.to_string())?
}
/// Percakapan beberapa giliran; naskah hanya dikirim bila pengguna mencentangnya.
#[tauri::command]
async fn agent_chat(messages: Vec<axiro::agent::llm::Message>, code: String, context: String, config: Llm) -> Result<String, String> {
    tauri::async_runtime::spawn_blocking(move || axiro_agent::chat(&messages, &code, &context, &config)).await.map_err(|e| e.to_string())?
}
#[tauri::command]
async fn solver_scan() -> Result<Vec<axiro_bridge::Found>, String> { tauri::async_runtime::spawn_blocking(axiro_bridge::scan).await.map_err(|e| e.to_string()) }
#[tauri::command]
async fn solver_test(id: String) -> Result<String, String> { tauri::async_runtime::spawn_blocking(move || axiro_bridge::self_test(&id)).await.map_err(|e| e.to_string())? }
/// Unduh dan pasang solver open-source dari conda-forge; hanya atas permintaan pengguna.
#[tauri::command]
async fn solver_install(id: String) -> Result<String, String> { tauri::async_runtime::spawn_blocking(move || axiro_bridge::install::install(&id)).await.map_err(|e| e.to_string())? }
#[tauri::command]
async fn solver_remove(id: String) -> Result<(), String> { tauri::async_runtime::spawn_blocking(move || axiro_bridge::install::remove(&id)).await.map_err(|e| e.to_string())? }
/// Pengguna menunjukkan letak program solver miliknya.
#[tauri::command]
async fn solver_locate(id: String) -> Result<bool, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let e = axiro_bridge::catalog::find(&id).ok_or("solver tidak dikenal")?;
        let mut d = rfd::FileDialog::new().set_title(format!("Pilih program {} ({})", e.name, e.exe[0].0));
        if cfg!(windows) { d = d.add_filter("Program", &["exe", "bat", "cmd"]); }
        let Some(p) = d.pick_file() else { return Ok(false) };
        let mut c = axiro_bridge::Config::load();
        c.paths.insert(e.id.into(), p.display().to_string());
        c.save().map(|_| true)
    }).await.map_err(|e| e.to_string())?
}
/// Buka situs resmi sebuah solver. Hanya alamat dari katalog, tidak pernah alamat bebas.
#[tauri::command]
fn solver_site(id: String) -> Result<(), String> {
    let u = axiro_bridge::catalog::find(&id).ok_or("solver tidak dikenal")?.url;
    let r = if cfg!(windows) { std::process::Command::new("rundll32").args(["url.dll,FileProtocolHandler", u]).spawn() } else if cfg!(target_os = "macos") { std::process::Command::new("open").arg(u).spawn() } else { std::process::Command::new("xdg-open").arg(u).spawn() };
    r.map(|_| ()).map_err(|e| format!("tidak dapat membuka {}: {}", u, e))
}
/// Periksa skrip dengan kompilator saja, tanpa menjalankannya.
#[tauri::command(async)]
fn check_axiro_code(code: String, script_path: Option<String>) -> Result<(), String> {
    if simulation::busy() { return Err("Program masih berjalan. Tekan Stop dulu, lalu periksa.".into()); }
    let _dir = ScriptDir::enter(script_path.as_deref())?;
    BytecodeCompiler::compile(&code).map(|_| ())
}

#[tauri::command]
async fn run_axiro_code(code: String, script_path: Option<String>) -> Result<RunResult, String> {
    let run = simulation::Run::start()?;
    tauri::async_runtime::spawn_blocking(move || {
        let run = run;
        let _dir = ScriptDir::enter(script_path.as_deref())?;
        let t_comp = Instant::now();
        let prog = BytecodeCompiler::compile(&code)?;
        let compile_ms = t_comp.elapsed().as_secs_f64() * 1000.0;

        let disassembly = prog.disassemble();
        let instructions = prog.instructions.len();
        let constants = prog.constants.len();
        let locals = prog.num_locals;

        let mut vm = BytecodeVM::new();
        vm.stop = Some(run.0.clone());
        let t_run = Instant::now();
        let error = vm.run(&prog).err();
        let exec_ms = t_run.elapsed().as_secs_f64() * 1000.0;
        // Grafik simulasi 3D juga menjadi gambar biasa yang dapat disunting dan diekspor
        if let Some(s) = axiro::sim::close() { vm.figures.extend(s.figures()); }

        Ok(RunResult {
            output: vm.output_log.join("\n"),
            disassembly,
            plot_data: vm.plot_data,
            advice: vm.advice.iter().map(Advice::from).collect(),
            solves: vm.solves.iter().map(|(n, r)| Solve::new(n, r)).collect(),
            figures: vm.figures,
            error,
            compile_ms,
            exec_ms,
            instructions,
            constants,
            locals,
        })
    })
    .await
    .map_err(|e| format!("Task execution error: {}", e))?
}

#[tauri::command(async)]
fn disasm_axiro_code(code: String, script_path: Option<String>) -> Result<String, String> {
    if simulation::busy() { return Err("Program masih berjalan. Tekan Stop dulu.".into()); }
    let _dir = ScriptDir::enter(script_path.as_deref())?;
    let prog = BytecodeCompiler::compile(&code)?;
    Ok(prog.disassemble())
}

#[tauri::command]
async fn run_axiro_benchmark() -> Result<BenchResult, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let summary_4_modes = benchmark_4_modes_summary(512);

        let t2 = Instant::now();
        let (mlp_loss, _) = train_mlp_xor(10_000, 0.5);
        let mlp_10k_ms = t2.elapsed().as_secs_f64() * 1000.0;

        let t3 = Instant::now();
        let (pso_fitness, pso_history) = pso_sphere_with_history(1_000_000, 16, 10);
        let pso_1m_ms = t3.elapsed().as_secs_f64() * 1000.0;

        let t4 = Instant::now();
        let de_fitness = de_sphere_large_scale(1_000_000, 12, 8);
        let de_1m_ms = t4.elapsed().as_secs_f64() * 1000.0;

        BenchResult {
            summary_4_modes,
            mlp_10k_ms,
            mlp_loss,
            pso_1m_ms,
            pso_fitness,
            pso_history,
            de_1m_ms,
            de_fitness,
        }
    })
    .await
    .map_err(|e| format!("Benchmark task error: {}", e))
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    startup_dir();
    tauri::Builder::default()
        .invoke_handler(tauri::generate_handler![
            get_hardware_info,
            list_axiro_packages,
            add_axiro_package,
            workspace::list_examples,
            workspace::list_sim_folder,
            agent_chat,
            workspace::read_tree,
            workspace::read_text_file,
            workspace::open_files_dialog,
            workspace::open_folder_dialog,
            save_file_direct,
            save_file_as_dialog,
            figures::fig_build,
            figures::fig_from_series,
            figures::fig_render,
            figures::fig_export,
            figures::fig_export_all,
            figures::fig_options,
            figures::detach_figure,
            figures::detached_figure,
            agent_models,
            agent_diagnose,
            agent_ask,
            check_axiro_code,
            solver_scan,
            solver_test,
            solver_install,
            solver_remove,
            solver_locate,
            solver_site,
            simulation::sim_frame,
            simulation::sim_control,
            simulation::sim_progress,
            simulation::sim_export,
            run_axiro_code,
            disasm_axiro_code,
            run_axiro_benchmark
        ])
        .run(tauri::generate_context!())
        .expect("Failed to launch AXIRO Studio");
}
