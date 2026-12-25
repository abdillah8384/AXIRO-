//! Simulasi 3D AXIRO: blok `scene ... end`, benda yang digerakkan program, angka, grafik berjalan, dan ekspor GIF.
//! Program pengguna menghitung geraknya; paket ini menggambar, mengatur kecepatan, serta menyimpan riwayat.
pub mod math;
pub mod mesh;
pub mod render;

use math::*;
use render::{Camera, Item, Paint, Stroke};
use serde_json::{json, Value as J};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub const WORDS: &[&str] = &["view", "box", "ball", "capsule", "tube", "cone", "ring", "path", "ground", "robot", "camera", "chart", "run"];
const PAL: [&str; 8] = ["#0072b2", "#d55e00", "#009e73", "#cc79a7", "#e69f00", "#56b4e9", "#8c6bb1", "#666666"];

struct Obj { view: usize, name: String, on: Option<usize>, mesh: Arc<mesh::Mesh>, line: Option<(Arc<Vec<V3>>, f32)>, paint: Paint, shadow: bool, color: [u8; 3], pose: Pose, trail: f32, mat: (f32, f32) }
struct Chart { name: String, unit: String, min: Option<f64>, max: Option<f64>, window: Option<f64>, series: Vec<String> }
pub struct Spec { pub title: String, views: Vec<String>, objs: Vec<Obj>, charts: Vec<Chart>, cam: Camera, names: HashMap<String, Vec<usize>>, run: f64, speed: f64, /** kamera mengikuti benda ini mendatar: nama, letak awal tiap view */ follow: Option<String>, home: Vec<V3> }

fn num(j: &J, w: &str) -> Result<f64, String> { j.as_f64().filter(|v| v.is_finite()).ok_or_else(|| format!("{w} harus angka")) }
fn flat(j: &J, o: &mut Vec<f64>) { match j { J::Array(a) => a.iter().for_each(|x| flat(x, o)), J::Object(m) => flat(m.get("d").unwrap_or(&J::Null), o), x => o.push(x.as_f64().unwrap_or(f64::NAN)) } }
fn v3(j: &J, w: &str) -> Result<V3, String> { let mut o = vec![]; flat(j, &mut o); if o.len() != 3 || o.iter().any(|v| !v.is_finite()) { return Err(format!("{w} harus tiga angka, misalnya [0, 0, 1]")); } Ok([o[0] as f32, o[1] as f32, o[2] as f32]) }
fn color(s: &str) -> Result<[u8; 3], String> { axiro_plot::color::hex(s).ok_or_else(|| format!("warna '{s}' tidak dikenal; pakai nama seperti \"red\" atau kode seperti \"#0072b2\"")) }

impl Spec {
    pub fn parse(raw: &str) -> Result<Spec, String> {
        let j: J = serde_json::from_str(raw).map_err(|e| e.to_string())?;
        let mut s = Spec { title: j["title"].as_str().unwrap_or("").into(), views: vec![], objs: vec![], charts: vec![], cam: Camera { az: -55.0, el: 26.0, dist: 0.0, look: [f32::NAN; 3] }, names: HashMap::new(), run: f64::INFINITY, speed: 1.0, follow: None, home: vec![] };
        let items = j["items"].as_array().cloned().unwrap_or_default();
        for i in items.iter().filter(|i| i["k"] == "view") { let n = i["a"][0].as_str().ok_or("view memerlukan nama")?; if n.contains('/') || s.views.iter().any(|v| v == n) { return Err(format!("view '{n}': nama harus berbeda dan tanpa '/'")); } s.views.push(n.into()); }
        if s.views.len() > 9 { return Err("paling banyak 9 view".into()); }
        let shared = s.views.is_empty();
        if shared { s.views.push(String::new()); }
        // Benda sebelum `view` pertama ada di semua view
        let mut cur: Option<usize> = None;
        for i in &items {
            let k = i["k"].as_str().unwrap_or(""); let o = &i["o"]; let a = &i["a"];
            let has = |n: &str| !o[n].is_null();
            let allow = |l: &[&str]| -> Result<(), String> { match o.as_object().and_then(|m| m.keys().find(|k| !l.contains(&k.as_str()))) { Some(b) => Err(format!("{k}: pilihan '{b}' tidak dikenal; yang ada: {}", l.join(", "))), None => Ok(()) } };
            match k {
                "view" => { allow(&[])?; cur = s.views.iter().position(|v| Some(v.as_str()) == a[0].as_str()); }
                "run" => { allow(&["speed"])?; if let Some(v) = a.get(0) { let v = v.as_f64().unwrap_or(f64::INFINITY); if v > 0.0 { s.run = v; } } if has("speed") { s.speed = num(&o["speed"], "run: speed")?.clamp(0.01, 100.0); } }
                "camera" => { allow(&["look", "follow"])?; s.follow = o["follow"].as_str().map(String::from); let c = v3(a, "camera: arah, tinggi, jarak")?; if !(c[2] > 0.0) { return Err("camera: jarak harus lebih dari 0".into()); } s.cam = Camera { az: c[0], el: c[1], dist: c[2], look: if has("look") { v3(&o["look"], "camera: look")? } else { s.cam.look } }; }
                "chart" => {
                    allow(&["series", "y", "min", "max", "window"])?;
                    let n = a[0].as_str().ok_or("chart memerlukan nama")?;
                    let opt = |k: &str| if has(k) { num(&o[k], k).map(Some) } else { Ok(None) };
                    s.charts.push(Chart { name: n.into(), unit: o["y"].as_str().unwrap_or("").into(), min: opt("min")?, max: opt("max")?, window: opt("window")?, series: o["series"].as_array().map(|v| v.iter().filter_map(|x| x.as_str().map(String::from)).collect()).unwrap_or_default() });
                }
                _ => {
                    let name = a[0].as_str().or((k == "ground").then_some("lantai")).ok_or_else(|| format!("{k} memerlukan nama, misalnya {k} \"benda\""))?.to_string();
                    let f = |n: &str, d: f64| if has(n) { num(&o[n], &format!("{k} \"{name}\": {n}")).and_then(|v| if v > 0.0 { Ok(v as f32) } else { Err(format!("{k} \"{name}\": {n} harus lebih dari 0")) }) } else { Ok(d as f32) };
                    let base = ["at", "turn", "on", "color", "trail", "shine", "metal"];
                    let al = |x: &[&str]| allow(&[&base[..], x].concat());
                    let (mut paint, mut shadow, mut line) = (Paint::Lit, true, None);
                    let m = match k {
                        "box" => { al(&["size", "round"])?; mesh::rounded(if has("size") { v3(&o["size"], "box: size")? } else { [1.0; 3] }, if has("round") { f("round", 0.0)? } else { 0.0 }) }
                        "ball" => { al(&["r"])?; mesh::sphere(f("r", 0.5)?) }
                        "capsule" => { al(&["r", "top", "h", "flat"])?; let r = f("r", 0.1)?; mesh::capsule(r, f("top", r as f64)?, f("h", 0.5)?, f("flat", 1.0)?) }
                        "tube" => { al(&["r", "h"])?; let r = f("r", 0.1)?; mesh::cylinder(r, r, f("h", 1.0)?) }
                        "cone" => { al(&["r", "h", "top"])?; let r = f("r", 0.2)?; mesh::cylinder(r, if has("top") { f("top", 0.0)? } else { 0.0 }, f("h", 0.5)?) }
                        "ring" => { al(&["r", "w"])?; let r = f("r", 0.5)?; mesh::torus(r, f("w", r as f64 * 0.06)?) }
                        "ground" => { al(&["size", "grid"])?; let z = f("size", 10.0)?; paint = Paint::Grid(f("grid", z as f64 / 20.0)?); shadow = false; mesh::plane(z) }
                        "path" => {
                            al(&["w", "closed"])?;
                            let mut c: Vec<Vec<f64>> = vec![]; for v in a.as_array().unwrap().iter().skip(1) { let mut o = vec![]; flat(v, &mut o); c.push(o); }
                            let p: Vec<V3> = match &c[..] { [x, y, z] if x.len() == y.len() && y.len() == z.len() => x.iter().zip(y).zip(z).map(|((a, b), c)| [*a as f32, *b as f32, *c as f32]).collect(), [q] if q.len() % 3 == 0 => q.chunks(3).map(|q| [q[0] as f32, q[1] as f32, q[2] as f32]).collect(), _ => return Err(format!("path \"{name}\": tulis path \"nama\", x, y, z dengan panjang yang sama")) };
                            if p.len() < 2 || p.iter().flatten().any(|v| !v.is_finite()) { return Err(format!("path \"{name}\": perlu sedikitnya dua titik berupa angka")); }
                            let mut p = p; if has("closed") && o["closed"].as_f64() != Some(0.0) { p.push(p[0]); }
                            line = Some((Arc::new(p), f("w", 2.0)?)); paint = Paint::Flat; shadow = false; mesh::Mesh::default()
                        }
                        _ => return Err(format!("perintah '{k}' tidak dikenal di blok scene")),
                    };
                    if name.contains('/') { return Err(format!("nama benda '{name}' tidak boleh memuat '/'")); }
                    let col = if has("color") { color(o["color"].as_str().unwrap_or(""))? } else if k == "ground" { [214, 219, 226] } else { color(PAL[s.objs.len() % PAL.len()])? };
                    let pose = Pose { p: if has("at") { v3(&o["at"], &format!("{k} \"{name}\": at"))? } else { [0.0; 3] }, r: if has("turn") { euler(v3(&o["turn"], &format!("{k} \"{name}\": turn"))?) } else { EYE }, s: 1.0, k: [1.0; 2] };
                    let part = |n: &str, d: f64| -> Result<f32, String> { let v = if has(n) { num(&o[n], n)? } else { d }; if (0.0..=1.0).contains(&v) { Ok(v as f32) } else { Err(format!("{k} \"{name}\": {n} harus di antara 0 dan 1")) } };
                    let metal = part("metal", 0.0)?; let mat = (part("shine", if metal > 0.0 { 0.6 } else { 0.0 })?, metal);
                    let mesh = Arc::new(m);
                    let to: Vec<usize> = match cur { Some(v) => vec![v], None => (0..s.views.len()).collect() };
                    for v in to {
                        if s.objs.iter().any(|q| q.view == v && q.name == name) { return Err(format!("nama benda '{name}' dipakai dua kali")); }
                        let on = match o["on"].as_str() { Some(p) => Some(s.objs.iter().position(|q| q.view == v && q.name == p).ok_or_else(|| format!("{k} \"{name}\": on=\"{p}\" harus nama benda yang sudah ditulis di atasnya"))?), None => None };
                        s.objs.push(Obj { view: v, name: name.clone(), on, mesh: mesh.clone(), line: line.clone(), paint, shadow, color: col, pose, trail: if has("trail") { num(&o["trail"], "trail")? as f32 } else { 0.0 }, mat });
                    }
                }
            }
        }
        if s.objs.is_empty() { return Err("blok scene belum berisi benda; tambahkan misalnya: ball \"bola\", r=0.1".into()); }
        for (i, o) in s.objs.iter().enumerate() { s.names.entry(o.name.clone()).or_default().push(i); if !shared { s.names.insert(format!("{}/{}", s.views[o.view], o.name), vec![i]); } }
        if let Some(n) = &s.follow {
            let w = s.world(&s.objs.iter().map(|o| o.pose).collect::<Vec<_>>());
            for v in 0..s.views.len() { let i = s.objs.iter().position(|o| o.view == v && o.name == *n).ok_or_else(|| format!("camera: follow=\"{n}\" harus nama benda yang ada di scene"))?; s.home.push(w[i].p); }
        }
        // Kamera bawaan: seluruh benda selain lantai terlihat
        let w = s.world(&s.objs.iter().map(|o| o.pose).collect::<Vec<_>>());
        let (mut lo, mut hi) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
        for (o, p) in s.objs.iter().zip(&w).filter(|(o, _)| !matches!(o.paint, Paint::Grid(_))) { for v in o.mesh.v.iter().chain(o.line.iter().flat_map(|l| l.0.iter())) { let q = p.at(*v); for k in 0..3 { lo[k] = lo[k].min(q[k]); hi[k] = hi[k].max(q[k]); } } }
        if !(lo[0] <= hi[0]) { (lo, hi) = ([-1.0; 3], [1.0; 3]); }
        // ... beserta titik lantai di bawahnya, supaya benda yang jatuh tidak keluar dari pandangan
        for (_, p) in s.objs.iter().zip(&w).filter(|(o, _)| matches!(o.paint, Paint::Grid(_))) { lo[2] = lo[2].min(p.p[2]); hi[2] = hi[2].max(p.p[2]); }
        if s.cam.look[0].is_nan() { s.cam.look = mul(add(lo, hi), 0.5); }
        if s.cam.dist == 0.0 { s.cam.dist = (len(sub(hi, lo)) * 1.95).max(0.01); }
        Ok(s)
    }
    fn world(&self, p: &[Pose]) -> Vec<Pose> { let mut w: Vec<Pose> = Vec::with_capacity(p.len()); for (o, q) in self.objs.iter().zip(p) { let v = match o.on { Some(k) => w[k].then(q), None => *q }; w.push(v); } w }
}

#[derive(Clone)]
enum Val { Num(f64), Txt(Arc<str>) }
struct Snap { t: f64, pose: Arc<Vec<Pose>>, color: Arc<Vec<[u8; 3]>>, vals: Vec<Val> }
struct Ser { chart: usize, name: String, d: Vec<(f64, f64)>, gap: f64 }
struct Live { pose: Vec<Pose>, color: Arc<Vec<[u8; 3]>>, shows: Vec<(String, Option<usize>, String, String)>, vals: Vec<Val>, charts: Vec<(String, String)>, ser: Vec<Ser>, gen: u64, snaps: Vec<Snap>, every: f64, t: f64, done: bool, rate: f64, knobs: Vec<(String, f64, f64, f64)> }

/// Kendali dari luar program: Jeda, Stop, kecepatan, dan waktu selesai.
pub struct Ctl { pub stop: AtomicBool, pub pause: AtomicBool, speed: AtomicU64, run: AtomicU64 }
impl Ctl {
    pub fn speed(&self) -> f64 { f64::from_bits(self.speed.load(Relaxed)) }
    pub fn set_speed(&self, v: f64) { if v.is_finite() { self.speed.store(v.clamp(0.01, 100.0).to_bits(), Relaxed); } }
    pub fn run(&self) -> f64 { f64::from_bits(self.run.load(Relaxed)) }
    /// Waktu selesai; tak hingga berarti sampai ditekan Stop.
    pub fn set_run(&self, v: f64) { if v > 0.0 { self.run.store(v.to_bits(), Relaxed); } }
}
struct Pace { wall: Instant, t0: f64, speed: f64, last: Instant, lt: f64 }
static NEXT: AtomicU64 = AtomicU64::new(1);
pub struct Session { id: u64, pub spec: Spec, pub ctl: Ctl, live: Mutex<Live>, pace: Mutex<Option<Pace>>, /** ikuti waktu nyata */ real: bool }

fn grab<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> { m.lock().unwrap_or_else(|e| e.into_inner()) }
fn cut(v: f64) -> String { let a = v.abs(); if !v.is_finite() { "-".into() } else if a != 0.0 && !(1e-3..1e6).contains(&a) { format!("{v:.2e}") } else { let d = if a >= 1000.0 { 0 } else if a >= 100.0 { 1 } else if a >= 1.0 { 2 } else { 3 }; let s = format!("{v:.d$}"); if s.trim_start_matches(['-', '0', '.']).is_empty() { s.trim_start_matches('-').into() } else { s } } }

impl Session {
    pub fn new(spec: Spec, real: bool) -> Session {
        let pose: Vec<Pose> = spec.objs.iter().map(|o| o.pose).collect();
        let color = Arc::new(spec.objs.iter().map(|o| o.color).collect());
        let ser = spec.charts.iter().enumerate().flat_map(|(i, c)| c.series.iter().map(move |n| Ser { chart: i, name: n.clone(), d: vec![], gap: 0.0 })).collect();
        let charts = spec.charts.iter().map(|c| (c.name.clone(), c.unit.clone())).collect();
        let ctl = Ctl { stop: AtomicBool::new(false), pause: AtomicBool::new(false), speed: AtomicU64::new(spec.speed.to_bits()), run: AtomicU64::new(spec.run.to_bits()) };
        Session { id: NEXT.fetch_add(1, Relaxed), ctl, live: Mutex::new(Live { pose, color, shows: vec![], vals: vec![], charts, ser, gen: 0, snaps: vec![], every: 1.0 / 60.0, t: 0.0, done: false, rate: 0.0, knobs: vec![] }), pace: Mutex::new(None), spec, real }
    }
    fn find(&self, n: &str) -> Result<&Vec<usize>, String> { self.spec.names.get(n).ok_or_else(|| { let mut k: Vec<&str> = self.spec.objs.iter().map(|o| o.name.as_str()).collect(); k.sort(); k.dedup(); format!("benda '{n}' tidak ada di scene; yang ada: {}{}", k.join(", "), if self.spec.views[0].is_empty() { "" } else { " (atau \"nama view/nama benda\")" }) }) }
    fn finite(&self, n: &str, v: &[f64]) -> Result<V3, String> { if v.len() != 3 { return Err(format!("'{n}': perlu tiga angka [x, y, z]")); } if v.iter().any(|x| !x.is_finite() || x.abs() > 1e12) { return Err(format!("'{n}': letaknya bukan angka lagi pada t = {:.4} s. Perhitungan menyimpang (diverge); perkecil langkah waktu dt atau periksa persamaannya", grab(&self.live).t)); } Ok([v[0] as f32, v[1] as f32, v[2] as f32]) }
    pub fn place(&self, n: &str, v: &[f64]) -> Result<(), String> { let k = self.find(n)?; let p = self.finite(n, v)?; let mut l = grab(&self.live); for i in k { l.pose[*i].p = p; } Ok(()) }
    pub fn turn(&self, n: &str, v: &[f64]) -> Result<(), String> { let k = self.find(n)?; let r = euler(self.finite(n, v)?); let mut l = grab(&self.live); for i in k { l.pose[*i].r = r; } Ok(()) }
    /// Ubah ukuran benda: pengali terhadap ukuran yang tertulis di blok scene, per sumbu benda.
    pub fn resize(&self, n: &str, v: &[f64]) -> Result<(), String> {
        let k = self.find(n)?; let v = self.finite(n, v)?;
        if v.iter().any(|x| !(*x > 0.0)) { return Err(format!("'{n}': pengali ukuran harus lebih dari 0")); }
        let mut l = grab(&self.live); for i in k { l.pose[*i].k = [v[0], v[1]]; l.pose[*i].s = v[2]; } Ok(())
    }
    /// Letak dan putaran sekaligus (matriks 3x3 baris demi baris), untuk benda yang digerakkan mesin fisika.
    pub fn pose(&self, n: &str, p: &[f64], r: &[f64]) -> Result<(), String> {
        let k = self.find(n)?; let p = self.finite(n, p)?; if r.len() != 9 { return Err("putaran harus 9 angka".into()); }
        let r = [[r[0] as f32, r[1] as f32, r[2] as f32], [r[3] as f32, r[4] as f32, r[5] as f32], [r[6] as f32, r[7] as f32, r[8] as f32]];
        let mut l = grab(&self.live); for i in k { l.pose[*i].p = p; l.pose[*i].r = r; } Ok(())
    }
    /// Rentangkan `tube` dari titik a ke titik b.
    pub fn link(&self, n: &str, a: &[f64], b: &[f64]) -> Result<(), String> {
        let k = self.find(n)?; let (a, b) = (self.finite(n, a)?, self.finite(n, b)?); let d = sub(b, a); let mut l = grab(&self.live);
        for i in k { let m = &self.spec.objs[*i].mesh; let h = if m.h > 0.0 { m.h } else { m.v.iter().fold(0f32, |m, v| m.max(v[2])) * 2.0 }; if h <= 0.0 { return Err(format!("link: '{n}' harus berupa tube, cone, atau box")); } l.pose[*i] = Pose { p: mul(add(a, b), 0.5), r: toward(d), s: len(d).max(1e-6) / h, k: l.pose[*i].k }; }
        Ok(())
    }
    pub fn color(&self, n: &str, c: &str) -> Result<(), String> { let k = self.find(n)?; let c = color(c)?; let mut l = grab(&self.live); if k.iter().any(|i| l.color[*i] != c) { let mut v = (*l.color).clone(); for i in k { v[*i] = c; } l.color = Arc::new(v); } Ok(()) }
    pub fn show(&self, key: &str, num: Option<f64>, txt: &str, unit: &str) {
        let v = match num { Some(v) => Val::Num(v), None => Val::Txt(txt.into()) };
        let mut l = grab(&self.live);
        if let Some(i) = l.shows.iter().position(|s| s.0 == key) { l.vals[i] = v; return; }
        let (view, lab) = match key.split_once('/') { Some((a, b)) if self.spec.views.iter().any(|q| q == a) => (self.spec.views.iter().position(|q| q == a), b), _ => (None, key) };
        l.shows.push((key.into(), view, lab.into(), unit.into())); l.vals.push(v);
    }
    pub fn trace(&self, key: &str, v: f64, t: Option<f64>) -> Result<(), String> {
        let mut l = grab(&self.live);
        let (c, n) = key.split_once('/').unwrap_or((key, key));
        let ci = match l.charts.iter().position(|q| q.0 == c) { Some(i) => i, None => { if l.charts.len() >= 12 { return Err("paling banyak 12 grafik".into()); } l.charts.push((c.into(), String::new())); l.charts.len() - 1 } };
        let k = match l.ser.iter().position(|q| q.chart == ci && q.name == n) { Some(k) => k, None => { l.ser.push(Ser { chart: ci, name: n.into(), d: vec![], gap: 0.0 }); l.ser.len() - 1 } };
        let t = t.unwrap_or(l.t); let s = &mut l.ser[k];
        if s.d.last().is_some_and(|q| t - q.0 < s.gap * 0.999) { return Ok(()); }
        s.d.push((t, v));
        // Simulasi panjang: jarangkan titik, rentang waktunya tetap utuh
        if s.d.len() > 24_000 { let mut i = 0; s.d.retain(|_| { i += 1; i % 2 == 1 }); let n = s.d.len(); s.gap = (s.d[n - 1].0 - s.d[0].0) / (n - 1) as f64; l.gen += 1; }
        Ok(())
    }
    pub fn knob(&self, n: &str, v: f64, lo: f64, hi: f64) -> Result<f64, String> {
        if !(lo < hi && v >= lo && v <= hi) { return Err(format!("knob '{n}': nilai awal harus berada di antara batas bawah dan batas atas")); }
        let mut l = grab(&self.live);
        if let Some(k) = l.knobs.iter().find(|k| k.0 == n) { return Ok(k.1); }
        l.knobs.push((n.into(), v, lo, hi)); Ok(v)
    }
    pub fn set_knob(&self, n: &str, v: f64) { if let Some(k) = grab(&self.live).knobs.iter_mut().find(|k| k.0 == n) { k.1 = v.clamp(k.2, k.3); } }
    fn snap(&self, l: &mut Live) {
        let s = Snap { t: l.t, pose: Arc::new(l.pose.clone()), color: l.color.clone(), vals: l.vals.clone() };
        if l.snaps.last().is_some_and(|q| q.t >= s.t) { l.snaps.pop(); }
        l.snaps.push(s);
        // Riwayat dibatasi; bila penuh, jarak antarbingkai digandakan
        if l.snaps.len() > 18_000 { let mut i = 0; l.snaps.retain(|_| { i += 1; i % 2 == 1 }); l.every *= 2.0; }
    }
    /// Dipanggil tiap langkah: simpan keadaan, ikuti waktu nyata, dan jawab apakah simulasi masih berjalan.
    pub fn running(&self, t: f64) -> Result<bool, String> {
        if !t.is_finite() { return Err("running(t): t harus angka".into()); }
        let end = self.ctl.stop.load(Relaxed) || t >= self.ctl.run() - 1e-9;
        { let mut l = grab(&self.live); l.t = t; let due = l.snaps.last().map_or(true, |s| t - s.t >= l.every.min(self.ctl.speed() / 60.0).max(l.every * 0.1) * 0.999 || t < s.t); if due || end { self.snap(&mut l); } if end { l.done = true; } }
        if end { return Ok(false); }
        if !self.real { return Ok(true); }
        let mut g = grab(&self.pace); let now = Instant::now(); let v = self.ctl.speed();
        let p = g.get_or_insert(Pace { wall: now, t0: t, speed: v, last: now, lt: t });
        if p.speed != v || t < p.t0 { *p = Pace { wall: now, t0: t, speed: v, last: p.last, lt: p.lt.min(t) }; }
        if self.ctl.pause.load(Relaxed) {
            { let mut l = grab(&self.live); self.snap(&mut l); }
            while self.ctl.pause.load(Relaxed) && !self.ctl.stop.load(Relaxed) { std::thread::sleep(Duration::from_millis(12)); }
            let n = Instant::now(); *p = Pace { wall: n, t0: t, speed: v, last: n, lt: t };
        }
        loop {
            let ahead = (t - p.t0) / v - p.wall.elapsed().as_secs_f64();
            if ahead < -0.25 { p.wall = Instant::now(); p.t0 = t; break; } // komputer tidak sanggup mengejar: jangan menumpuk utang waktu
            if ahead < 0.002 || self.ctl.stop.load(Relaxed) || self.ctl.pause.load(Relaxed) || self.ctl.speed() != v { break; }
            std::thread::sleep(Duration::from_secs_f64(ahead.min(0.02)));
        }
        let e = p.last.elapsed().as_secs_f64();
        if e > 0.5 { grab(&self.live).rate = (t - p.lt) / e; p.last = Instant::now(); p.lt = t; }
        Ok(true)
    }
    pub fn finish(&self) { let mut l = grab(&self.live); if !l.done { self.snap(&mut l); l.done = true; } }
    pub fn time(&self) -> f64 { grab(&self.live).t }
    pub fn done(&self) -> bool { grab(&self.live).done }
    pub fn times(&self) -> (f64, f64) { let l = grab(&self.live); (l.snaps.first().map_or(0.0, |s| s.t), l.snaps.last().map_or(0.0, |s| s.t)) }

    /// Kotak tiap view dalam gambar w x h.
    pub fn cells(&self, w: usize, h: usize) -> Vec<(usize, usize, usize, usize)> {
        let n = self.spec.views.len();
        let c = (1..=n).max_by_key(|c| { let r = n.div_ceil(*c); let (a, b) = (w as f64 / *c as f64, h as f64 / r as f64); ((a.min(b * 1.35)).powi(2) / 1.35) as i64 }).unwrap_or(1);
        let r = n.div_ceil(c); let g = if n > 1 { 3 } else { 0 };
        (0..n).map(|i| { let (x, y) = (i % c, i / c); let (x0, x1) = (x * (w + g) / c, (x + 1) * (w + g) / c - g); let (y0, y1) = (y * (h + g) / r, (y + 1) * (h + g) / r - g); (x0, y0, x1 - x0, y1 - y0) }).collect()
    }
    fn at(&self, l: &Live, t: Option<f64>) -> usize { match t { None => l.snaps.len().saturating_sub(1), Some(t) => l.snaps.partition_point(|s| s.t <= t + 1e-9).saturating_sub(1) } }
    /// Gambar keadaan pada waktu `t` (kosong = terbaru). `turn` = putaran kamera tambahan (arah, tinggi) dan perbesaran.
    pub fn image(&self, t: Option<f64>, turn: (f32, f32, f32), pan: (f32, f32), dark: bool, w: usize, h: usize) -> Vec<u8> {
        let mut out = vec![if dark { 30 } else { 200 }; w * h * 4];
        let (pose, col, trails) = {
            let l = grab(&self.live); let k = self.at(&l, t);
            let (pose, col, now) = match l.snaps.get(k) { Some(s) => (s.pose.clone(), s.color.clone(), s.t), None => (Arc::new(l.pose.clone()), l.color.clone(), l.t) };
            // Jejak dihitung dalam kerangka induknya, jadi ikut miring bersama meja
            let tr: Vec<(usize, Vec<V3>)> = self.spec.objs.iter().enumerate().filter(|(_, o)| o.trail > 0.0).map(|(i, o)| {
                let a = l.snaps.partition_point(|s| s.t < now - o.trail as f64); let step = ((k.saturating_sub(a)) / 160).max(1);
                (i, l.snaps.get(a..=k).unwrap_or(&[]).iter().step_by(step).map(|s| s.pose[i].p).chain([pose[i].p]).collect())
            }).collect();
            (pose, col, tr)
        };
        let world = self.spec.world(&pose);
        let mut cam = self.spec.cam; cam.az += turn.0; cam.el = (cam.el + turn.1).clamp(-85.0, 89.0); cam.dist *= turn.2.clamp(0.05, 20.0);
        { let (s, c) = cam.az.to_radians().sin_cos(); cam.look = add(cam.look, [-s * pan.0 * cam.dist, c * pan.0 * cam.dist, pan.1 * cam.dist]); }
        for (v, (x0, y0, cw, ch)) in self.cells(w, h).into_iter().enumerate() {
            if cw == 0 || ch == 0 { continue; }
            let mut items = vec![]; let mut strokes = vec![]; let mut cam = cam;
            if let Some(i) = self.spec.follow.as_ref().and_then(|n| self.spec.objs.iter().position(|o| o.view == v && o.name == *n)) { let d = sub(world[i].p, self.spec.home[v]); cam.look[0] += d[0]; cam.look[1] += d[1]; }
            for (i, o) in self.spec.objs.iter().enumerate().filter(|(_, o)| o.view == v) {
                let p = &world[i];
                if let Some((q, width)) = &o.line { strokes.push(Stroke { p: q.iter().map(|v| p.at(*v)).collect(), c: col[i], w: *width }); continue; }
                items.push(Item { v: o.mesh.v.iter().map(|v| p.at([v[0] * p.k[0], v[1] * p.k[1], v[2] * p.s])).collect(), n: o.mesh.n.iter().map(|n| mv(&p.r, if p.k == [1.0; 2] { *n } else { unit([n[0] / p.k[0], n[1] / p.k[1], n[2] / p.s]) })).collect(), t: &o.mesh.t, c: col[i], paint: o.paint, shadow: o.shadow, mat: o.mat });
            }
            for (i, p) in trails.iter().filter(|(i, _)| self.spec.objs[*i].view == v) { let base = self.spec.objs[*i].on.map_or(Pose::ZERO, |k| world[k]); let c = col[*i]; strokes.push(Stroke { p: p.iter().map(|q| base.at(*q)).collect(), c: axiro_plot::color::mix(c, if axiro_plot::color::luma(c) > 0.75 { [90, 96, 110] } else { c }, 0.75), w: 2.2 }); }
            let mut b = vec![0u8; cw * ch * 4];
            render::render(&items, &strokes, &cam, dark, cw, ch, &mut b);
            for (r, row) in b.chunks_exact(cw * 4).enumerate() { let at = ((y0 + r) * w + x0) * 4; out[at..at + cw * 4].copy_from_slice(row); }
        }
        out
    }
    /// Keterangan untuk layar: waktu, angka, dan titik grafik sejak `since`.
    pub fn info(&self, t: Option<f64>, since: &[usize], gen: u64, w: usize, h: usize) -> J {
        let l = grab(&self.live); let k = self.at(&l, t); let s = l.snaps.get(k);
        let vals = s.map_or(&l.vals, |s| &s.vals);
        let run = self.ctl.run();
        let fresh = gen != l.gen;
        json!({
            "id": self.id, "title": self.spec.title, "views": self.spec.views, "cells": self.cells(w, h).iter().map(|c| [c.0, c.1, c.2, c.3]).collect::<Vec<_>>(),
            "t": s.map_or(l.t, |s| s.t), "end": l.snaps.last().map_or(0.0, |s| s.t), "run": if run.is_finite() { Some(run) } else { None }, "speed": self.ctl.speed(), "rate": l.rate, "done": l.done, "pause": self.ctl.pause.load(Relaxed), "frame": k + l.snaps.len(), "gen": l.gen,
            "shows": l.shows.iter().zip(vals).map(|(s, v)| json!([s.1, s.2, match v { Val::Num(x) => cut(*x), Val::Txt(x) => x.to_string() }, if matches!(v, Val::Num(_)) { s.3.as_str() } else { "" }, matches!(v, Val::Num(_))])).collect::<Vec<_>>(),
            "knobs": l.knobs, "charts": l.charts.iter().enumerate().map(|(i, c)| { let q = self.spec.charts.get(i); json!({ "name": c.0, "unit": c.1, "min": q.and_then(|q| q.min), "max": q.and_then(|q| q.max), "window": q.and_then(|q| q.window) }) }).collect::<Vec<_>>(),
            "series": l.ser.iter().enumerate().map(|(i, s)| { let a = if fresh { 0 } else { since.get(i).copied().unwrap_or(0).min(s.d.len()) }; json!({ "chart": s.chart, "name": s.name, "from": a, "d": s.d[a..].iter().map(|p| [Some(p.0), Some(p.1).filter(|v| v.is_finite())]).collect::<Vec<_>>() }) }).collect::<Vec<_>>(),
        })
    }
    fn chart_json(&self, l: &Live, c: usize, now: Option<f64>, size: Option<(f64, f64)>, look: Option<&str>) -> String {
        let q = self.spec.charts.get(c); let mut it = vec![];
        if let Some(k) = look { it.push(json!({ "k": "look", "a": [k], "o": {} })); }
        if let Some((w, h)) = size { it.push(json!({ "k": "size", "a": [w, h], "o": {} })); it.push(json!({ "k": "font", "a": [], "o": { "size": 8 } })); }
        let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
        for s in l.ser.iter().filter(|s| s.chart == c) {
            let end = now.map_or(s.d.len(), |t| s.d.partition_point(|p| p.0 <= t + 1e-9)); let a = match (q.and_then(|q| q.window), now) { (Some(w), Some(t)) => s.d.partition_point(|p| p.0 < t - w), _ => 0 };
            let d = &s.d[a.min(end)..end]; if d.is_empty() { continue; }
            let k = if size.is_some() { (d.len() / 700).max(1) } else { 1 };
            let (mut x, mut y) = (vec![], vec![]); for p in d.iter().step_by(k).chain(d.last()) { x.push(p.0); y.push(Some(p.1).filter(|v| v.is_finite())); }
            lo = lo.min(x[0]); hi = hi.max(*x.last().unwrap());
            it.push(json!({ "k": "line", "a": [x, y], "o": { "label": s.name } }));
        }
        let run = self.ctl.run(); let win = q.and_then(|q| q.window);
        let (x0, x1) = match (win, now) { (Some(w), Some(t)) => ((t - w).max(0.0), t.max(w)), (None, Some(_)) if run.is_finite() => (0.0, run), _ => (lo, hi) };
        let mut xa = json!({}); if x1 > x0 { xa = json!({ "min": x0, "max": x1 }); }
        it.push(json!({ "k": "xaxis", "a": ["Time, $t$ (s)"], "o": xa }));
        let mut ya = serde_json::Map::new(); if let Some(q) = q { if let Some(v) = q.min { ya.insert("min".into(), json!(v)); } if let Some(v) = q.max { ya.insert("max".into(), json!(v)); } }
        let u = &l.charts[c].1; it.push(json!({ "k": "yaxis", "a": [if u.is_empty() { l.charts[c].0.clone() } else { format!("{} ({u})", l.charts[c].0) }], "o": ya }));
        json!({ "title": l.charts[c].0, "items": it }).to_string()
    }
    /// Grafik akhir sebagai gambar jurnal biasa (dapat disunting dan diekspor ke PDF).
    pub fn figures(&self) -> Vec<String> { let l = grab(&self.live); (0..l.charts.len()).filter(|c| l.ser.iter().any(|s| s.chart == *c && s.d.len() > 1)).map(|c| self.chart_json(&l, c, None, None, None)).collect() }
    pub fn csv(&self) -> String {
        let l = grab(&self.live); let q = |s: &str| if s.contains([',', '"']) { format!("\"{}\"", s.replace('"', "\"\"")) } else { s.into() };
        let mut o = String::from("chart,series,t,value\n");
        for s in &l.ser { for p in &s.d { o += &format!("{},{},{},{}\n", q(&l.charts[s.chart].0), q(&s.name), p.0, p.1); } }
        o
    }
    /// Satu bingkai lengkap: 3D, nama view, angka, dan grafik pada waktu `t`.
    pub fn poster(&self, t: Option<f64>, turn: (f32, f32, f32), pan: (f32, f32), dark: bool, w: usize) -> Result<(usize, usize, Vec<u8>), String> {
        use axiro_plot::scene::{rect, Anchor, Prim, Scene};
        let (n, nc) = { let l = grab(&self.live); (self.spec.views.len(), l.charts.len()) };
        let k = w as f64 / 720.0; let top = 34.0; let vh = if n == 1 { 400.0 } else if n == 3 { 330.0 } else { 260.0 * n.div_ceil(if n > 4 { 3 } else { 2 }) as f64 };
        let cc = nc.min(2).max(1); let ch = if nc == 0 { 0.0 } else { 150.0 * nc.div_ceil(cc) as f64 + 6.0 };
        let (pw, ph) = (w, (vh * k) as usize);
        let px = self.image(t, turn, pan, dark, pw, ph);
        let (fg, bg, dim) = if dark { ([226, 232, 240], [15, 23, 42], [148, 163, 184]) } else { ([15, 23, 42], [255, 255, 255], [71, 85, 105]) };
        let mut s = Scene { w: 720.0, h: top + vh + ch, p: vec![], font: "Arial".into() };
        s.p.push(Prim::Path { d: rect(0.0, 0.0, 720.0, s.h), fill: Some(bg), stroke: None, alpha: 1.0, id: String::new() });
        s.p.push(Prim::Image { x: 0.0, y: top, w: 720.0, h: vh, nx: pw, ny: ph, px: px.chunks_exact(4).map(|p| [p[0], p[1], p[2]]).collect(), id: String::new() });
        let text = |x: f64, y: f64, t: String, z: f64, c: [u8; 3], a: Anchor, b: bool| Prim::Text { x, y, s: t, size: z, c, a, rot: 0.0, bold: b, id: String::new() };
        let l = grab(&self.live); let i = self.at(&l, t); let now = l.snaps.get(i).map_or(l.t, |s| s.t); let empty = vec![]; let vals = l.snaps.get(i).map_or(&empty, |s| &s.vals);
        s.p.push(text(12.0, 22.0, self.spec.title.clone(), 14.0, fg, Anchor::Start, true));
        s.p.push(text(708.0, 22.0, format!("t = {now:.2} s"), 13.0, fg, Anchor::End, true));
        let panel = |s: &mut Scene, x: f64, y: f64, rows: Vec<String>| { if rows.is_empty() { return; } let wd = rows.iter().map(|r| r.chars().count()).max().unwrap_or(0) as f64 * 4.7 + 14.0; let h = rows.len() as f64 * 12.0 + 7.0; s.p.push(Prim::Path { d: rect(x, y - h, wd, h), fill: Some(bg), stroke: None, alpha: 0.82, id: String::new() }); for (i, r) in rows.into_iter().enumerate() { s.p.push(text(x + 7.0, y - h + 13.0 + 12.0 * i as f64, r, 8.6, fg, Anchor::Start, false)); } };
        let row = |j: usize| { let q = &l.shows[j]; match &vals[j] { Val::Num(x) => format!("{}: {}{}{}", q.2, cut(*x), if q.3.is_empty() { "" } else { " " }, q.3), Val::Txt(x) => format!("{}: {x}", q.2) } };
        for (v, c) in self.cells(pw, ph).iter().enumerate() {
            let (x, y, h) = (c.0 as f64 / k, top + c.1 as f64 / k, c.3 as f64 / k);
            if !self.spec.views[v].is_empty() { s.p.push(text(x + 10.0, y + 18.0, self.spec.views[v].clone(), 12.0, fg, Anchor::Start, true)); }
            panel(&mut s, x + 8.0, y + h - 8.0, (0..vals.len()).filter(|j| l.shows[*j].1 == Some(v) || (n == 1 && l.shows[*j].1.is_none())).map(row).collect());
        }
        if n > 1 { let g: Vec<String> = (0..vals.len()).filter(|j| l.shows[*j].1.is_none()).map(row).collect(); if !g.is_empty() { s.p.push(text(360.0, 22.0, g.join("   "), 9.0, dim, Anchor::Middle, false)); } }
        for c in 0..nc {
            if !l.ser.iter().any(|s| s.chart == c && s.d.first().is_some_and(|p| p.0 <= now)) { continue; }
            let cw = 720.0 / cc as f64; let f = axiro_plot::build(&self.chart_json(&l, c, Some(now), Some((cw * 25.4 / 72.0, 150.0 * 25.4 / 72.0)), Some(if dark { "dark" } else { "paper" })))?;
            let (q, _) = axiro_plot::layout(&f); let (ox, oy) = ((c % cc) as f64 * cw, top + vh + 4.0 + (c / cc) as f64 * 150.0);
            for mut p in q.p { shift(&mut p, ox, oy); s.p.push(p); }
        }
        drop(l);
        let (w, h, rgb) = axiro_plot::out::pixels(&s, 72.0 * k)?;
        Ok((w as usize, h as usize, rgb))
    }
    /// GIF animasi seluruh riwayat, `fps` bingkai per detik nyata, diputar secepat `speed` kali waktu simulasi.
    pub fn gif(&self, turn: (f32, f32, f32), pan: (f32, f32), dark: bool, w: usize, fps: f64, speed: f64, progress: impl Fn(f64)) -> Result<Vec<u8>, String> {
        let (a, b) = self.times(); let step = speed / fps; let n = ((b - a) / step).floor() as usize + 1;
        if n > 3000 { return Err(format!("GIF ini memerlukan {n} bingkai; percepat pemutarannya atau perpendek simulasinya")); }
        let mut out = vec![]; let (_, h, _) = self.poster(Some(a), turn, pan, dark, w)?;
        let mut e = gif::Encoder::new(&mut out, w as u16, h as u16, &[]).map_err(|e| e.to_string())?;
        e.set_repeat(gif::Repeat::Infinite).map_err(|e| e.to_string())?;
        // Satu palet untuk seluruh gerak: palet per bingkai membuat jejak samar di tempat yang baru ditinggalkan benda.
        // 255 warna; warna ke-255 berarti "sama seperti bingkai sebelumnya", sehingga berkas jauh lebih kecil.
        // Tiap warna diberi bobot akar jumlah pikselnya, supaya garis grafik dan benda kecil tetap berwarna benar.
        let mut hist: HashMap<[u8; 3], (u32, [u8; 3])> = HashMap::new(); let m = n.min(10);
        for i in 0..m {
            let (_, _, px) = self.poster(Some(a + (i * (n - 1) / (m - 1).max(1)) as f64 * step), turn, pan, dark, w)?;
            for p in px.chunks_exact(3) { hist.entry([p[0] >> 2, p[1] >> 2, p[2] >> 2]).or_insert((0, [p[0], p[1], p[2]])).0 += 1; }
        }
        let mut keys: Vec<_> = hist.into_iter().collect(); keys.sort_unstable();
        let mut smp: Vec<u8> = keys.iter().flat_map(|(_, (n, c))| std::iter::repeat([c[0], c[1], c[2], 255]).take(((*n as f64 / m as f64).sqrt() as usize).clamp(1, 60))).flatten().collect();
        while smp.len() < 4 * 1200 { smp.extend_from_within(..); }
        let q = color_quant::NeuQuant::new(3, 207, &smp);
        // 48 tempat untuk warna tegas yang paling berjauhan, supaya garis PID, LQR, dan MPC tidak saling mirip
        let far = |a: &[u8], b: &[u8]| (0..3).map(|i| (a[i] as i32 - b[i] as i32).pow(2)).sum::<i32>();
        let mut pal = q.color_map_rgb(); pal.truncate(207 * 3);
        let mut pure: Vec<([u8; 3], i32)> = keys.iter().map(|k| k.1.1).filter(|c| c.iter().max().unwrap() - c.iter().min().unwrap() > 45).map(|c| (c, pal.chunks_exact(3).map(|p| far(p, &c)).min().unwrap_or(i32::MAX))).collect();
        for _ in 0..48 { let Some(c) = pure.iter().max_by_key(|p| p.1).filter(|p| p.1 > 30).map(|p| p.0) else { break }; pal.extend(c); for p in &mut pure { p.1 = p.1.min(far(&c, &p.0)); } }
        let mut memo: HashMap<[u8; 3], u8> = HashMap::new(); let mut old: Vec<u8> = vec![]; let mut full = pal.clone(); full.resize(768, 0);
        for i in 0..n {
            let (w, h, px) = self.poster(Some(a + i as f64 * step), turn, pan, dark, w)?;
            let ix: Vec<u8> = px.chunks_exact(3).map(|p| *memo.entry([p[0], p[1], p[2]]).or_insert_with(|| pal.chunks_exact(3).enumerate().min_by_key(|(_, c)| far(c, p)).map_or(0, |k| k.0) as u8)).collect();
            let buf: Vec<u8> = ix.iter().enumerate().map(|(k, v)| if old.get(k) == Some(v) { 255 } else { *v }).collect(); old = ix;
            let mut f = gif::Frame { width: w as u16, height: h as u16, buffer: buf.into(), palette: Some(full.clone()), transparent: Some(255), dispose: gif::DisposalMethod::Keep, ..Default::default() };
            f.delay = if i + 1 == n { 200 } else { (100.0 / fps).round() as u16 };
            e.write_frame(&f).map_err(|e| e.to_string())?; progress((i + 1) as f64 / n as f64);
        }
        drop(e); Ok(out)
    }
    pub fn png(&self, t: Option<f64>, turn: (f32, f32, f32), pan: (f32, f32), dark: bool, w: usize) -> Result<Vec<u8>, String> { let (w, h, px) = self.poster(t, turn, pan, dark, w)?; axiro_plot::out::encode_rgb(w as u32, h as u32, &px) }
}
fn shift(p: &mut axiro_plot::scene::Prim, dx: f64, dy: f64) {
    use axiro_plot::scene::{Prim, Seg};
    match p {
        Prim::Path { d, .. } => for s in d { match s { Seg::M(x, y) | Seg::L(x, y) => { *x += dx; *y += dy; } Seg::C(a, b, c, e, x, y) => { *a += dx; *b += dy; *c += dx; *e += dy; *x += dx; *y += dy; } Seg::Z => {} } },
        Prim::Text { x, y, .. } | Prim::Image { x, y, .. } | Prim::Clip { x, y, .. } => { *x += dx; *y += dy; }
        Prim::EndClip => {}
    }
}

#[cfg(test)]
mod tests;
