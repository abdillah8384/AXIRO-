//! Robot dan benda tegar lewat MuJoCo: `robot_load`, `robot_step`, `robot_linear`, dan kawan-kawan.
//! Di blok scene cukup ditulis `robot "nama"`; bentuknya diambil dari model.
use crate::bytecode::Value;
use crate::plugin::{AxiroLibrary, LibraryRegistry};
use crate::sim::nums;
use axiro_physics::{Robot, ACTUATOR, BODY};
use serde_json::{json, Value as J};
use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::Arc;

type M = crate::tensor::Tensor;
type R = Result<Value, String>;
/// Robot dan ukuran geom saat blok scene dibuat (acuan untuk perubahan ukuran).
struct Slot { r: Robot, base: Vec<[f64; 3]>, /** badan yang memakai tampilan `look` */ look: Vec<usize> }
thread_local! { static ALL: RefCell<HashMap<String, Slot>> = RefCell::new(HashMap::new()); }

/// Folder skrip yang dijalankan dari baris perintah; berkas robot juga dicari di sana.
static SCRIPT: std::sync::OnceLock<std::path::PathBuf> = std::sync::OnceLock::new();
pub fn script(path: &str) { if let Some(d) = std::path::Path::new(path).parent() { let _ = SCRIPT.set(d.into()); } }
pub fn clear() { ALL.with(|a| a.borrow_mut().clear()); }
fn with<T>(f: &str, a: &[Value], g: impl FnOnce(&mut Robot) -> Result<T, String>) -> Result<T, String> {
    let Some(Value::Str(n)) = a.first() else { return Err(format!("{f}: argumen pertama adalah nama robot dalam tanda kutip")) };
    ALL.with(|m| { let mut m = m.borrow_mut(); let s = m.get_mut(n).ok_or_else(|| format!("{f}: robot '{n}' belum dimuat; tulis robot_load(\"{n}\", \"berkas.xml\")"))?; g(&mut s.r).map_err(|e| format!("{f}: {e}")) })
}
fn vec(a: &[Value], i: usize, w: &str) -> Result<Vec<f64>, String> { a.get(i).and_then(nums).ok_or_else(|| format!("argumen {} ({w}) harus angka atau vektor", i + 1)) }
fn txt<'a>(a: &'a [Value], i: usize, w: &str) -> Result<&'a str, String> { match a.get(i) { Some(Value::Str(s)) => Ok(s), _ => Err(format!("argumen {} ({w}) harus teks", i + 1)) } }
fn mat(r: usize, c: usize, v: Vec<f64>) -> Value { Value::Tensor(M::from_vec(r, c, v)) }
fn col(v: &[f64]) -> Value { mat(v.len(), 1, v.to_vec()) }
fn rec(f: Vec<(&str, Value)>) -> R { Ok(Value::Record(Arc::new(crate::aml::Record { fields: f.into_iter().map(|(k, v)| (k.to_string(), v)).collect(), world: None }))) }
fn list(v: Vec<String>) -> Value { Value::List(v.into_iter().map(Value::Str).collect()) }
fn ok() -> R { Ok(Value::Scalar(0.0)) }

/// Ukuran penuh sepanjang sumbu benda untuk tiap jenis geom; None = tidak digambar.
fn dims(g: &axiro_physics::Geom) -> Option<[f64; 3]> { let s = g.size; if g.group > 2 || g.rgba[3] == 0.0 { return None; } match g.kind { 2 => Some([s[0]; 3]), 3 => Some([s[0], s[0], s[1] + s[0]]), 4 | 6 => Some(s), 5 => Some([s[0], s[0], s[1]]), 0 => Some([1.0; 3]), _ => None } }

/// Ganti baris `robot "nama"` di blok scene dengan bola, kapsul, tabung, dan balok modelnya.
pub fn expand(raw: &str) -> Result<Option<String>, String> {
    if !raw.contains("\"k\":\"robot\"") { return Ok(None); }
    let mut j: J = serde_json::from_str(raw).map_err(|e| e.to_string())?; let mut out = vec![];
    for i in j["items"].as_array().cloned().unwrap_or_default() {
        if i["k"] != "robot" { out.push(i); continue; }
        let n = i["a"][0].as_str().ok_or("robot memerlukan nama")?;
        if let Some(b) = i["o"].as_object().and_then(|m| m.keys().find(|k| !["color", "shine", "metal", "look"].contains(&k.as_str()))) { return Err(format!("robot: pilihan '{b}' tidak dikenal; yang ada: color, shine, metal, look")); }
        ALL.with(|m| -> Result<(), String> {
            let mut m = m.borrow_mut(); let s = m.get_mut(n).ok_or_else(|| format!("robot '{n}' belum dimuat; tulis robot_load(\"{n}\", \"berkas.xml\") sebelum blok scene"))?;
            if let Some(l) = i["o"]["look"].as_str() {
                if l != "axiro" { return Err(format!("robot \"{n}\": look=\"{l}\" tidak dikenal; yang ada: \"axiro\"")); }
                let floor = s.r.geoms().iter().any(|g| g.kind == 0); s.look = crate::robot_look::BODIES.iter().map(|b| s.r.id(BODY, b)).collect::<Result<_, _>>().map_err(|e| format!("look=\"axiro\" hanya untuk model axiro_humanoid.xml: {e}"))?;
                out.extend(crate::robot_look::parts(n, i["o"]["color"].as_str().unwrap_or("#0284c7"), floor)); return Ok(());
            }
            let g = s.r.geoms(); s.base = g.iter().map(|g| dims(g).unwrap_or([1.0; 3])).collect(); let mut any = false;
            for (k, g) in g.iter().enumerate() {
                let Some(d) = dims(g) else { continue }; any = true;
                let mut o = json!({ "color": i["o"]["color"].as_str().map(String::from).unwrap_or_else(|| format!("#{:02x}{:02x}{:02x}", (g.rgba[0] * 255.0) as u8, (g.rgba[1] * 255.0) as u8, (g.rgba[2] * 255.0) as u8)) });
                for q in ["shine", "metal"] { if !i["o"][q].is_null() { o[q] = i["o"][q].clone(); } }
                let kind = match g.kind {
                    0 => { let z = if g.size[0] > 0.0 { 2.0 * g.size[0].max(g.size[1]) } else { 20.0 }; o = json!({ "size": z, "grid": (z / 20.0).min(0.5) }); "ground" }
                    2 | 4 => { o["r"] = json!(if g.kind == 2 { d[0] } else { 1.0 }); if g.kind == 4 { s.base[k] = [1.0; 3]; } "ball" }
                    3 => { o["r"] = json!(g.size[0]); o["h"] = json!(2.0 * g.size[1]); "capsule" }
                    5 => { o["r"] = json!(g.size[0]); o["h"] = json!(2.0 * g.size[1]); "tube" }
                    _ => { o["size"] = json!([2.0 * d[0], 2.0 * d[1], 2.0 * d[2]]); "box" }
                };
                out.push(json!({ "k": kind, "a": [format!("{n}.{k}")], "o": o }));
            }
            if any { Ok(()) } else { Err(format!("robot '{n}' tidak punya bentuk yang dapat digambar (bentuk mesh belum didukung)")) }
        })?;
    }
    j["items"] = J::Array(out); Ok(Some(j.to_string()))
}
/// Samakan gambar dengan keadaan robot; ukuran ikut berubah bila model dimuat ulang.
pub fn draw(s: &axiro_scene::Session, n: &str) -> Result<(), String> {
    ALL.with(|m| {
        let m = m.borrow(); let l = m.get(n).ok_or_else(|| format!("robot '{n}' belum dimuat"))?; if !l.look.is_empty() {
            for (b, w) in l.look.iter().zip(crate::robot_look::BODIES) { let (p, r) = l.r.frame(*b); s.pose(&format!("{n}.{w}"), p, r)?; }
            return Ok(());
        }
        if l.base.is_empty() { return Err(format!("tidak ada baris robot \"{n}\" di blok scene")); }
        let (g, (p, r)) = (l.r.geoms(), l.r.poses()); if g.len() != l.base.len() { return Err(format!("jumlah bagian robot '{n}' berubah sejak blok scene dibuat")); }
        for (k, g) in g.iter().enumerate() {
            let Some(d) = dims(g) else { continue }; let nm = format!("{n}.{k}"); let b = l.base[k];
            s.pose(&nm, &p[3 * k..3 * k + 3], &r[9 * k..9 * k + 9])?; s.resize(&nm, &[d[0] / b[0], d[1] / b[1], d[2] / b[2]])?;
        }
        Ok(())
    })
}
pub fn draw_all(s: &axiro_scene::Session) -> Result<(), String> { let n: Vec<String> = ALL.with(|m| m.borrow().iter().filter(|x| !x.1.base.is_empty() || !x.1.look.is_empty()).map(|x| x.0.clone()).collect()); for n in n { draw(s, &n)?; } Ok(()) }

pub struct RobotLib;
impl AxiroLibrary for RobotLib {
    fn name(&self) -> &'static str { "robot" }
    fn register(&self, r: &mut LibraryRegistry) {
        r.register_fn("robot_load", |a| {
            let (Ok(n), Ok(f)) = (txt(a, 0, ""), txt(a, 1, "")) else { return Err("robot_load(\"nama\", \"berkas.xml\" atau teks MJCF)".into()) };
            if n.contains(['/', '.']) || n.is_empty() { return Err("robot_load: nama tanpa '/' dan '.'".into()); }
            let f = if f.trim_start().starts_with('<') { f.to_string() } else { { let p = crate::guard::path(f)?; let q = SCRIPT.get().map(|d| d.join(f)).filter(|q| !crate::guard::on() && !p.is_file() && q.is_file()); q.unwrap_or(p).to_string_lossy().into_owned() } };
            let r = Robot::load(&f).map_err(|e| format!("robot_load: {e}"))?;
            ALL.with(|m| { let mut m = m.borrow_mut(); let (base, look) = m.remove(n).map(|s| (s.base, s.look)).unwrap_or_default(); m.insert(n.into(), Slot { r, base, look }); }); info(&[Value::Str(n.into())])
        });
        r.register_fn("robot_info", info);
        r.register_fn("robot_reset", |a| with("robot_reset", a, |r| { let k = match a.get(1) { None => None, Some(Value::Scalar(k)) if *k >= 0.0 => Some(*k as usize), _ => return Err("nomor pose mulai dari 0".into()) }; r.reset(k)?; ok() }));
        r.register_fn("robot_state", |a| with("robot_state", a, |r| rec(vec![("t", Value::Scalar(r.time())), ("q", col(r.q())), ("v", col(r.v())), ("u", col(r.u())), ("f", col(r.force())), ("tau", col(r.qfrc_actuator())), ("contacts", Value::Scalar(r.contacts() as f64))])));
        r.register_fn("robot_set", |a| with("robot_set", a, |r| { let q = vec(a, 1, "q")?; let v = if a.len() > 2 { Some(vec(a, 2, "v")?) } else { None }; r.set(&q, v.as_deref())?; ok() }));
        r.register_fn("robot_control", |a| with("robot_control", a, |r| { r.control(&vec(a, 1, "u")?)?; r.forward(); ok() }));
        r.register_fn("robot_step", |a| with("robot_step", a, |r| { if a.len() > 1 { r.control(&vec(a, 1, "u")?)?; } let n = if a.len() > 2 { vec(a, 2, "jumlah langkah")?[0].max(1.0) as usize } else { 1 }; r.step(n)?; Ok(Value::Scalar(r.time())) }));
        r.register_fn("robot_push", |a| with("robot_push", a, |r| { r.push(txt(a, 1, "badan")?, &vec(a, 2, "gaya")?)?; ok() }));
        r.register_fn("robot_hold", |a| with("robot_hold", a, |r| Ok(col(&r.hold(&vec(a, 1, "q")?)?))));
        r.register_fn("robot_moment", |a| with("robot_moment", a, |r| Ok(mat(r.nu, r.nv, r.moment()))));
        r.register_fn("robot_linear", |a| with("robot_linear", a, |r| { let (n, x, y) = r.linear(); rec(vec![("A", mat(n, n, x)), ("B", mat(n, r.nu, y))]) }));
        r.register_fn("robot_diff", |a| with("robot_diff", a, |r| Ok(col(&r.diff(&vec(a, 1, "q1")?, &vec(a, 2, "q2")?)?))));
        r.register_fn("robot_add", |a| with("robot_add", a, |r| Ok(col(&r.add(&vec(a, 1, "q")?, &vec(a, 2, "dq")?)?))));
        r.register_fn("robot_jac", |a| with("robot_jac", a, |r| { let v = r.jac(txt(a, 1, "badan")?, if a.len() > 2 { txt(a, 2, "com atau turn")? } else { "" })?; Ok(mat(3, r.nv, v)) }));
        r.register_fn("robot_body", |a| with("robot_body", a, |r| Ok(col(&r.body(txt(a, 1, "badan")?)?))));
        r.register_fn("robot_com", |a| with("robot_com", a, |r| Ok(col(&r.com(txt(a, 1, "badan")?)?))));
    }
}
fn info(a: &[Value]) -> R {
    with("robot_info", a, |r| { let l = r.limits(); rec(vec![("nq", Value::Scalar(r.nq as f64)), ("nv", Value::Scalar(r.nv as f64)), ("nu", Value::Scalar(r.nu as f64)), ("dt", Value::Scalar(r.dt)), ("mass", Value::Scalar(r.mass())), ("poses", Value::Scalar(r.nkey as f64)), ("bodies", list(r.names(BODY))), ("dofs", list(r.dofs())), ("actuators", list(r.names(ACTUATOR))), ("umin", col(&l.iter().map(|x| x[0]).collect::<Vec<_>>())), ("umax", col(&l.iter().map(|x| x[1]).collect::<Vec<_>>()))]) })
}
