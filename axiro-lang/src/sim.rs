//! Fungsi simulasi 3D: `running`, `move`, `turn`, `link`, `paint`, `show`, `trace`, `knob`.
//! Program tetap perulangan biasa; blok `scene ... end` hanya menerangkan bendanya.
use crate::bytecode::Value;
use crate::plugin::{AxiroLibrary, LibraryRegistry};
pub use axiro_scene::{Session, Spec, WORDS};
use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Arc, Mutex};

/// Studio menyalakan ini: simulasi mengikuti waktu nyata dan bisa berjalan sampai ditekan Stop.
pub static LIVE: AtomicBool = AtomicBool::new(false);
static SHOWN: Mutex<Option<Arc<Session>>> = Mutex::new(None);
thread_local! { static MINE: RefCell<Option<Arc<Session>>> = const { RefCell::new(None) }; static LIMIT: RefCell<f64> = const { RefCell::new(10.0) }; }

/// Simulasi terakhir yang dibuka, untuk ditampilkan Studio.
pub fn shown() -> Option<Arc<Session>> { SHOWN.lock().unwrap_or_else(|e| e.into_inner()).clone() }
pub fn clear() { *SHOWN.lock().unwrap_or_else(|e| e.into_inner()) = None; }
/// Tanpa layar, simulasi tak berbatas dihentikan setelah sekian detik simulasi.
pub fn set_limit(v: f64) { LIMIT.with(|l| *l.borrow_mut() = v); }
pub fn open(raw: &str) -> Result<Arc<Session>, String> {
    let live = LIVE.load(Relaxed) && !crate::guard::on();
    let full = crate::robot::expand(raw)?;
    let s = Arc::new(Session::new(Spec::parse(full.as_deref().unwrap_or(raw))?, live));
    crate::robot::draw_all(&s)?;
    if !live && s.ctl.run().is_infinite() { s.ctl.set_run(LIMIT.with(|l| *l.borrow())); }
    MINE.with(|m| *m.borrow_mut() = Some(s.clone()));
    if live { *SHOWN.lock().unwrap_or_else(|e| e.into_inner()) = Some(s.clone()); }
    Ok(s)
}
/// Diambil di akhir program: tutup simulasi dan serahkan grafiknya sebagai gambar biasa.
pub fn close() -> Option<Arc<Session>> { let s = MINE.with(|m| m.borrow_mut().take())?; s.finish(); Some(s) }
fn cur(f: &str) -> Result<Arc<Session>, String> { MINE.with(|m| m.borrow().clone()).ok_or_else(|| format!("{f}: belum ada blok scene ... end sebelum baris ini")) }

pub(crate) fn nums(v: &Value) -> Option<Vec<f64>> {
    match v { Value::Tensor(t) => Some(t.data.to_vec()), Value::Nd(t) => Some(t.data.to_vec()), Value::Scalar(x) => Some(vec![*x]), Value::List(l) => { let mut o = vec![]; for x in l.iter() { o.extend(nums(x)?); } Some(o) } _ => None }
}
pub struct SimLib;
impl AxiroLibrary for SimLib {
    fn name(&self) -> &'static str { "scene" }
    fn register(&self, r: &mut LibraryRegistry) {
        r.register_fn("running", |a| { let [Value::Scalar(t)] = a else { return Err("running(t): t = waktu simulasi dalam detik".into()) }; Ok(Value::Scalar(cur("running")?.running(*t)? as u8 as f64)) });
        macro_rules! vec3 { ($n:literal, $f:expr) => { r.register_fn($n, |a| {
            let u = || format!("{}(\"nama\", [x, y, z])", $n);
            let Some(Value::Str(k)) = a.first() else { return Err(u()) };
            let mut v = vec![]; for x in &a[1..] { v.extend(nums(x).ok_or_else(u)?); }
            let f: fn(&Session, &str, &[f64]) -> Result<(), String> = $f;
            f(&*cur($n)?, k, &v).map_err(|e| format!("{}: {e}", $n))?; Ok(Value::Scalar(0.0))
        }) } }
        vec3!("move", |s, k, v| s.place(k, v));
        vec3!("turn", |s, k, v| s.turn(k, v));
        vec3!("resize", |s, k, v| s.resize(k, v));
        r.register_fn("robot_draw", |a| { if a.is_empty() { crate::robot::draw_all(&*cur("robot_draw")?)?; } for x in a { let Value::Str(n) = x else { return Err("robot_draw(\"nama\")".into()) }; crate::robot::draw(&*cur("robot_draw")?, n).map_err(|e| format!("robot_draw: {e}"))?; } Ok(Value::Scalar(0.0)) });
        vec3!("link", |s, k, v| if v.len() == 6 { s.link(k, &v[..3], &v[3..]) } else { Err("tulis link(\"nama\", [x1, y1, z1], [x2, y2, z2])".into()) });
        r.register_fn("paint", |a| { let [Value::Str(k), Value::Str(c)] = a else { return Err("paint(\"nama\", \"warna\")".into()) }; cur("paint")?.color(k, c).map_err(|e| format!("paint: {e}"))?; Ok(Value::Scalar(0.0)) });
        r.register_fn("show", |a| {
            let u = "show(\"nama\", nilai [, \"satuan\"])";
            let (Some(Value::Str(k)), Some(v)) = (a.first(), a.get(1)) else { return Err(u.into()) };
            let unit = match a.get(2) { Some(Value::Str(s)) => s.as_str(), None => "", _ => return Err(u.into()) };
            match v { Value::Str(t) => cur("show")?.show(k, None, t, unit), v => match nums(v).as_deref() { Some([x]) => cur("show")?.show(k, Some(*x), "", unit), _ => return Err(u.into()) } }
            Ok(Value::Scalar(0.0))
        });
        r.register_fn("trace", |a| {
            let u = "trace(\"grafik/garis\", nilai [, t])";
            let (Some(Value::Str(k)), Some([v])) = (a.first(), a.get(1).and_then(nums).as_deref().map(|v| <[f64; 1]>::try_from(v).unwrap_or([f64::NAN]))) else { return Err(u.into()) };
            let t = match a.get(2) { None => None, Some(Value::Scalar(t)) => Some(*t), _ => return Err(u.into()) };
            cur("trace")?.trace(k, v, t).map_err(|e| format!("trace: {e}"))?; Ok(Value::Scalar(0.0))
        });
        r.register_fn("knob", |a| { let [Value::Str(k), Value::Scalar(v), Value::Scalar(lo), Value::Scalar(hi)] = a else { return Err("knob(\"nama\", nilai awal, paling kecil, paling besar)".into()) }; Ok(Value::Scalar(cur("knob")?.knob(k, *v, *lo, *hi)?)) });
    }
}
