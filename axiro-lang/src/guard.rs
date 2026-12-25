//! Pagar saat agen menguji program buatannya sendiri. Di luar pengujian agen, semua pemeriksaan ini tidak aktif.
//! Program hanya boleh membaca dan menulis di folder kerjanya, tidak boleh memakai jaringan, alat, atau program luar.
use crate::bytecode::Value;
use std::cell::RefCell;
use std::path::PathBuf;

thread_local! { static DIR: RefCell<Option<PathBuf>> = const { RefCell::new(None) }; }

pub struct Guard(());
impl Guard { pub fn new(dir: PathBuf) -> Guard { DIR.with(|d| *d.borrow_mut() = Some(dir)); Guard(()) } }
impl Drop for Guard { fn drop(&mut self) { DIR.with(|d| *d.borrow_mut() = None); } }

pub fn on() -> bool { DIR.with(|d| d.borrow().is_some()) }
/// Nama berkas biasa di folder kerja; selain itu ditolak.
pub fn path(p: &str) -> Result<PathBuf, String> {
    DIR.with(|d| match &*d.borrow() {
        None => Ok(PathBuf::from(p)),
        Some(_) if p.is_empty() || p.starts_with('.') || p.contains(['/', '\\', ':', '\0']) => Err(format!("assist hanya boleh memakai nama berkas biasa tanpa folder, bukan '{p}'")),
        Some(d) => Ok(d.join(p)),
    })
}
/// `Some` = argumen pengganti.
pub fn check(name: &str, a: &[Value]) -> Result<Option<Vec<Value>>, String> {
    if !on() { return Ok(None); }
    let no = |w: &str| Err(format!("{name}: assist tidak boleh memakai {w}"));
    match name {
        "assist" => no("assist lain di dalam programnya"),
        n if n.starts_with("modbus_") => no("jaringan atau perangkat"),
        n if n.starts_with("rt_") => no("fungsi waktu nyata"),
        "solve" => match a.get(1) { Some(Value::Str(e)) if !["auto", "simplex", "ipm", "pdhg", "bnc", "exact"].contains(&e.as_str()) => no("solver luar; pakai solve(M) saja"), _ => Ok(None) },
        "save_csv" | "load_csv" | "save_array" | "load_array" => match a.first() {
            Some(Value::Str(p)) => { let mut b = a.to_vec(); b[0] = Value::Str(path(p)?.to_string_lossy().into_owned()); Ok(Some(b)) }
            _ => Ok(None),
        },
        _ => Ok(None),
    }
}
