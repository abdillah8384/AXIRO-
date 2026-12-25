//! Simulasi 3D langsung: gambar dibuat mesin AXIRO sendiri (`axiro-scene`), UI hanya menampilkannya.
use axiro::sim;
use serde::Deserialize;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex};

static RUNNING: AtomicBool = AtomicBool::new(false);
static ABORT: Mutex<Option<Arc<AtomicBool>>> = Mutex::new(None);
/// Kemajuan ekspor GIF, 0 sampai 1
static EXPORT: AtomicU64 = AtomicU64::new(0);

/// Menandai satu program sedang berjalan; terlepas sendiri walau program gagal.
pub struct Run(pub Arc<AtomicBool>);
impl Run {
    pub fn start() -> Result<Run, String> {
        if RUNNING.swap(true, Relaxed) { return Err("Program sebelumnya masih berjalan. Tekan Stop dulu.".into()); }
        let f = Arc::new(AtomicBool::new(false));
        *ABORT.lock().unwrap_or_else(|e| e.into_inner()) = Some(f.clone());
        sim::LIVE.store(true, Relaxed); sim::clear();
        Ok(Run(f))
    }
}
impl Drop for Run { fn drop(&mut self) { RUNNING.store(false, Relaxed); } }
pub fn busy() -> bool { RUNNING.load(Relaxed) }

#[derive(Deserialize, Clone)]
pub struct View { w: usize, h: usize, turn: (f32, f32, f32), pan: (f32, f32), dark: bool, at: Option<f64>, #[serde(default)] since: Vec<usize>, #[serde(default)] gen: u64, #[serde(default)] have: String }

/// Balasan biner: panjang JSON (u32 LE), JSON, lalu piksel RGBA bila gambarnya berubah.
#[tauri::command]
pub async fn sim_frame(view: View) -> Result<tauri::ipc::Response, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let Some(s) = sim::shown() else { return tauri::ipc::Response::new(vec![]) };
        let (w, h) = (view.w.clamp(64, 3840), view.h.clamp(64, 2160));
        let mut j = s.info(view.at, &view.since, view.gen, w, h);
        let key = format!("{}:{}", j["id"], j["frame"]);
        let px = if key == view.have { vec![] } else { s.image(view.at, view.turn, view.pan, view.dark, w, h) };
        j["key"] = key.into(); j["w"] = w.into(); j["h"] = h.into(); j["busy"] = busy().into();
        let t = j.to_string();
        let mut o = Vec::with_capacity(4 + t.len() + px.len());
        o.extend((t.len() as u32).to_le_bytes()); o.extend(t.as_bytes()); o.extend(px);
        tauri::ipc::Response::new(o)
    }).await.map_err(|e| e.to_string())
}

/// `stop` pertama mengakhiri simulasi dengan rapi; yang kedua menghentikan programnya.
#[tauri::command]
pub fn sim_control(action: String, name: Option<String>, value: Option<f64>) {
    let s = sim::shown();
    match (action.as_str(), &s) {
        ("stop", Some(s)) if !s.done() && !s.ctl.stop.swap(true, Relaxed) => {}
        ("stop", _) => { if busy() { if let Some(f) = &*ABORT.lock().unwrap_or_else(|e| e.into_inner()) { f.store(true, Relaxed); } } }
        ("pause", Some(s)) => s.ctl.pause.store(value == Some(1.0), Relaxed),
        ("speed", Some(s)) => s.ctl.set_speed(value.unwrap_or(1.0)),
        ("run", Some(s)) => s.ctl.set_run(value.unwrap_or(f64::INFINITY)),
        ("knob", Some(s)) => if let (Some(n), Some(v)) = (name, value) { s.set_knob(&n, v) },
        _ => {}
    }
}

#[tauri::command]
pub fn sim_progress() -> f64 { f64::from_bits(EXPORT.load(Relaxed)) }

fn file_name(t: &str) -> String { let s: String = t.chars().map(|c| if c.is_alphanumeric() || " _-".contains(c) { c } else { ' ' }).collect(); let s = s.split_whitespace().collect::<Vec<_>>().join("_"); if s.is_empty() { "simulasi".into() } else { s.chars().take(60).collect() } }

#[tauri::command]
pub async fn sim_export(kind: String, view: View, speed: f64) -> Result<Option<String>, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let s = sim::shown().ok_or("Belum ada simulasi")?;
        let (ext, label) = match kind.as_str() { "gif" => ("gif", "GIF animation"), "csv" => ("csv", "CSV data"), _ => ("png", "PNG image") };
        let Some(mut p) = rfd::FileDialog::new().set_title("Save Simulation").set_file_name(format!("{}.{ext}", file_name(&s.spec.title))).add_filter(label, &[ext]).save_file() else { return Ok(None) };
        if p.extension().is_none() { p.set_extension(ext); }
        let data = match ext {
            "csv" => s.csv().into_bytes(),
            "gif" => {
                // paling banyak 600 bingkai: simulasi panjang diputar lebih cepat
                let (a, b) = s.times(); let fps = 12.5; let sp = speed.max((b - a) * fps / 600.0);
                EXPORT.store(0f64.to_bits(), Relaxed);
                s.gif(view.turn, view.pan, view.dark, 720, fps, sp, |v| EXPORT.store(v.to_bits(), Relaxed))?
            }
            _ => s.png(view.at, view.turn, view.pan, view.dark, 2160)?,
        };
        std::fs::write(&p, data).map_err(|e| format!("Tidak dapat menyimpan {}: {e}", p.display()))?;
        Ok(Some(p.display().to_string()))
    }).await.map_err(|e| e.to_string())?
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn one_run_at_a_time_and_stop_ends_any_program() {
        let r = Run::start().unwrap(); assert!(Run::start().is_err());
        let p = axiro::bytecode::BytecodeCompiler::compile("i = 0\nwhile true\ni = i + 1\nend").unwrap();
        let mut vm = axiro::bytecode::BytecodeVM::new(); vm.stop = Some(r.0.clone());
        std::thread::spawn(|| { std::thread::sleep(std::time::Duration::from_millis(80)); sim_control("stop".into(), None, None); });
        assert!(vm.run(&p).unwrap_err().contains("dihentikan"));
        drop(r); assert!(!busy()); assert_eq!(file_name("Meja: a/b"), "Meja_a_b");
    }
}
