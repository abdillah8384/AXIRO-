//! Model gambar: perintah blok `figure` (JSON) menjadi struktur yang dapat disunting di Studio.

use crate::color::{hex, look, look_names, to_hex};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{Map, Value as J};

/// `null` dari editor berarti "kembali ke bawaan".
fn nul<'de, D: Deserializer<'de>, T: Default + Deserialize<'de>>(d: D) -> Result<T, D::Error> { Ok(Option::<T>::deserialize(d)?.unwrap_or_default()) }
fn yes<'de, D: Deserializer<'de>>(d: D) -> Result<bool, D::Error> { Ok(Option::<bool>::deserialize(d)?.unwrap_or(true)) }
fn nan<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<f64>, D::Error> { Ok(Option::<Vec<Option<f64>>>::deserialize(d)?.unwrap_or_default().into_iter().map(|v| v.unwrap_or(f64::NAN)).collect()) }
fn nan2<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<Vec<f64>>, D::Error> { Ok(Option::<Vec<Vec<Option<f64>>>>::deserialize(d)?.unwrap_or_default().into_iter().map(|r| r.into_iter().map(|v| v.unwrap_or(f64::NAN)).collect()).collect()) }
fn on() -> bool { true }

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Axis { #[serde(deserialize_with = "nul")] pub label: String, pub min: Option<f64>, pub max: Option<f64>, pub size: Option<f64>, #[serde(deserialize_with = "nul")] pub log: bool, pub ticks: Option<Vec<f64>>, pub names: Option<Vec<J>> }
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Legend { #[serde(deserialize_with = "yes")] pub show: bool, pub pos: J, #[serde(deserialize_with = "yes")] pub frame: bool, pub size: Option<f64>, pub cols: Option<f64> }
impl Default for Legend { fn default() -> Self { Legend { show: true, pos: J::from("best"), frame: true, size: None, cols: None } } }
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Grid { pub on: Option<bool>, #[serde(deserialize_with = "nul")] pub minor: bool, pub color: Option<String>, pub width: Option<f64>, pub dash: Option<String> }
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Frame { pub style: Option<String>, pub color: Option<String>, pub width: Option<f64> }
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Inset { pub x0: f64, pub x1: f64, pub y0: Option<f64>, pub y1: Option<f64>, pub pos: String, pub w: f64, pub h: f64 }

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Series {
    pub k: String,
    #[serde(deserialize_with = "nul")] pub label: String,
    pub color: Option<String>,
    pub width: Option<f64>,
    pub dash: Option<String>,
    pub marker: Option<String>,
    pub msize: Option<f64>,
    pub alpha: Option<f64>,
    #[serde(default = "on", deserialize_with = "yes")] pub show: bool,
    /// memakai sumbu Y kanan
    #[serde(deserialize_with = "nul")] pub right: bool,
    #[serde(deserialize_with = "nan", skip_serializing_if = "Vec::is_empty")] pub x: Vec<f64>,
    /// kategori bila x berupa teks
    #[serde(skip_serializing_if = "Option::is_none")] pub cats: Option<Vec<String>>,
    #[serde(deserialize_with = "nan", skip_serializing_if = "Vec::is_empty")] pub y: Vec<f64>,
    #[serde(deserialize_with = "nan", skip_serializing_if = "Vec::is_empty")] pub y0: Vec<f64>,
    #[serde(deserialize_with = "nan", skip_serializing_if = "Vec::is_empty")] pub e: Vec<f64>,
    /// nilai pewarna tiap titik, atau komponen v panah
    #[serde(deserialize_with = "nan", skip_serializing_if = "Vec::is_empty")] pub c: Vec<f64>,
    #[serde(deserialize_with = "nan2", skip_serializing_if = "Vec::is_empty")] pub z: Vec<Vec<f64>>,
    #[serde(skip_serializing_if = "Vec::is_empty")] pub groups: Vec<Vec<f64>>,
    #[serde(skip_serializing_if = "Vec::is_empty")] pub names: Vec<String>,
    pub map: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")] pub levels: Option<Vec<f64>>,
    pub nlev: Option<f64>,
    #[serde(deserialize_with = "nul")] pub bar: bool,
    #[serde(deserialize_with = "nul")] pub fill: bool,
    #[serde(deserialize_with = "nul")] pub stacked: bool,
    pub hatch: Option<String>,
    pub bw: f64,
    pub at: f64,
    #[serde(deserialize_with = "nul")] pub text: String,
    #[serde(skip_serializing_if = "Option::is_none")] pub to: Option<[f64; 2]>,
}
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Panel {
    pub r: usize, pub c: usize, pub i: usize,
    #[serde(deserialize_with = "nul")] pub title: String,
    pub x: Axis, pub y: Axis, pub y2: Axis, pub z: Axis,
    pub legend: Legend, pub grid: Grid, pub frame: Frame,
    pub az: f64, pub el: f64,
    pub inset: Option<Inset>,
    pub series: Vec<Series>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Figure {
    #[serde(deserialize_with = "nul")] pub title: String, pub w: f64, pub h: f64, pub font: String, pub fs: f64, pub look: String,
    #[serde(rename = "showTitle", deserialize_with = "yes")] pub show_title: bool,
    /// huruf panel otomatis: "", "(a)", "a", "A", "a)"
    #[serde(deserialize_with = "nul")] pub tags: String,
    /// "", "x", "y", atau "xy"
    #[serde(deserialize_with = "nul")] pub share: String,
    /// teks SVG tetap dapat disunting
    #[serde(rename = "liveText", deserialize_with = "nul")] pub live_text: bool,
    pub panels: Vec<Panel>,
}
impl Default for Figure { fn default() -> Self { Figure { title: String::new(), w: 120.0, h: 80.0, font: "Arial".into(), fs: 8.0, look: "paper".into(), show_title: true, tags: String::new(), share: String::new(), live_text: false, panels: vec![] } } }

/// Ukuran cetak yang umum diminta jurnal (mm).
pub const SIZES: &[(&str, &str, f64, f64)] = &[
    ("ieee1", "IEEE 1 column (3.5 x 2.6 in)", 88.9, 66.0), ("ieee2", "IEEE 2 columns (7.16 x 3.2 in)", 181.9, 81.3),
    ("elsevier1", "Elsevier 1 column (90 x 65 mm)", 90.0, 65.0), ("elsevier15", "Elsevier 1.5 columns (140 x 80 mm)", 140.0, 80.0), ("elsevier2", "Elsevier full width (190 x 90 mm)", 190.0, 90.0),
    ("springer1", "Springer 1 column (84 x 62 mm)", 84.0, 62.0), ("springer2", "Springer 2 columns (174 x 85 mm)", 174.0, 85.0),
    ("nature1", "Nature 1 column (89 x 65 mm)", 89.0, 65.0), ("nature2", "Nature 2 columns (183 x 90 mm)", 183.0, 90.0), ("slide", "Slide 16:9 (254 x 143 mm)", 254.0, 143.0),
];

fn num(v: &J) -> f64 { v.as_f64().unwrap_or(f64::NAN) }
fn is_tensor(v: &J) -> bool { v.get("d").is_some() }
fn vec(v: Option<&J>, w: &str) -> Result<Vec<f64>, String> {
    match v {
        None => Err(format!("{w}: data belum diberikan")),
        Some(J::Array(a)) => if a.iter().any(|v| !v.is_number() && !v.is_null()) { Err(format!("{w}: data harus angka")) } else { Ok(a.iter().map(num).collect()) },
        Some(v) if is_tensor(v) => Ok(v["d"].as_array().unwrap().iter().map(num).collect()),
        Some(v) if v.is_number() => Ok(vec![num(v)]),
        _ => Err(format!("{w}: data harus angka")),
    }
}
fn mat(v: Option<&J>, w: &str) -> Result<Vec<Vec<f64>>, String> {
    let v = v.filter(|v| is_tensor(v)).ok_or_else(|| format!("{w}: data harus matriks"))?;
    let c = v["c"].as_u64().unwrap_or(0) as usize;
    let d = vec(Some(v), w)?;
    if c == 0 { return Err(format!("{w}: matriks kosong")); }
    Ok(d.chunks_exact(c).map(|r| r.to_vec()).collect())
}
fn cols(v: &J, w: &str) -> Result<Vec<Vec<f64>>, String> {
    let multi = is_tensor(v) && v["c"].as_u64() > Some(1) && v["r"].as_u64() > Some(1);
    if !multi { return Ok(vec![vec(Some(v), w)?]); }
    let m = mat(Some(v), w)?;
    Ok((0..m[0].len()).map(|j| m.iter().map(|r| r[j]).collect()).collect())
}
fn texts(v: Option<&J>) -> Option<Vec<String>> { v?.as_array().map(|a| a.iter().map(show).collect()) }
fn show(v: &J) -> String { match v { J::String(s) => s.clone(), J::Number(n) => { let f = n.as_f64().unwrap_or(0.0); if f.fract() == 0.0 && f.abs() < 1e15 { format!("{}", f as i64) } else { format!("{f}") } } _ => String::new() } }
fn truthy(v: &J) -> bool { match v { J::Bool(b) => *b, J::Number(n) => n.as_f64() != Some(0.0), J::String(s) => !s.is_empty() && s != "none" && s != "off", J::Null => false, _ => true } }
fn check_color(v: Option<&J>, w: &str) -> Result<Option<String>, String> {
    let Some(v) = v else { return Ok(None) };
    let s = v.as_str().ok_or_else(|| format!("{w}: color harus teks, misalnya \"blue\" atau \"#0072B2\""))?;
    hex(s).map(|c| Some(to_hex(c))).ok_or_else(|| format!("{w}: warna '{s}' tidak dikenal; pakai nama umum atau \"#rrggbb\""))
}

const PLOTS: &[&str] = &["blocks", "line", "points", "bars", "area", "steps", "stems", "errors", "hist", "box", "violin", "heat", "contour", "surface", "pie", "hline", "vline", "note", "band", "arrows", "stack", "pareto", "converge", "spectrum", "bode"];

fn panel(r: usize, c: usize, i: usize) -> Panel { Panel { r, c, i, az: -50.0, el: 28.0, ..Default::default() } }

/// JSON dari `figure ... end` -> model gambar.
pub fn build(raw: &str) -> Result<Figure, String> {
    let raw: J = serde_json::from_str(raw).map_err(|e| format!("data gambar rusak: {e}"))?;
    let mut f = Figure { title: raw["title"].as_str().unwrap_or("").to_string(), ..Default::default() };
    let none = vec![];
    let mut size_set = false;
    for it in raw["items"].as_array().unwrap_or(&none) {
        let k = it["k"].as_str().unwrap_or("");
        let a = it["a"].as_array().unwrap_or(&none);
        let empty = Map::new();
        let o = it["o"].as_object().unwrap_or(&empty);
        let s0 = a.first().and_then(|v| v.as_str());
        let on = |q: &str| o.get(q).and_then(|v| v.as_f64());
        if PLOTS.contains(&k) {
            if k == "bode" { bode(&mut f, a, o, size_set)?; continue; }
            if f.panels.is_empty() { f.panels.push(panel(1, 1, 1)); }
            add(f.panels.last_mut().unwrap(), k, a, o)?;
            // Kertas diagram blok mengikuti bentuk diagramnya
            if k == "blocks" && f.panels.len() == 1 && !size_set { if let Some(b) = f.panels[0].series.last().and_then(|s| crate::layout::scheme_box(s)) { let (w, h) = (b[2] - b[0] + 3.0, b[3] - b[1] + 3.0); f.w = (w * 3.4).clamp(90.0, 180.0); f.h = (f.w * h / w + 8.0).clamp(30.0, 200.0); } }
            continue;
        }
        if k == "panel" {
            let q: Vec<usize> = a.iter().map(|v| num(v) as usize).collect();
            if q.len() != 3 || q[0] == 0 || q[1] == 0 || q[2] == 0 || q[2] > q[0] * q[1] { return Err("panel baris, kolom, nomor: nomor di luar jumlah panel".into()); }
            f.panels.push(panel(q[0], q[1], q[2]));
            continue;
        }
        match k {
            "size" => {
                size_set = true;
                if let Some(s) = s0 { let q = SIZES.iter().find(|q| q.0 == s).ok_or_else(|| format!("size: preset '{s}' tidak ada; pilih {}", SIZES.iter().map(|q| q.0).collect::<Vec<_>>().join(", ")))?; f.w = q.2; f.h = a.get(1).and_then(|v| v.as_f64()).unwrap_or(q.3); }
                else { let q = vec(Some(&J::Array(a.clone())), "size")?; if q.len() != 2 { return Err("size lebar, tinggi (mm) atau size \"ieee1\"".into()); } f.w = q[0]; f.h = q[1]; }
                if !(20.0..=1000.0).contains(&f.w) || !(20.0..=1000.0).contains(&f.h) { return Err("size lebar, tinggi: 20 sampai 1000 mm".into()); }
                continue;
            }
            "font" => { if let Some(s) = s0 { f.font = s.into(); } if let Some(v) = on("size") { f.fs = v; } continue; }
            "look" => { let s = s0.unwrap_or(""); if look(s).is_none() { return Err(format!("look: pilih {}", look_names())); } f.look = s.into(); continue; }
            "tags" => { f.tags = match a.first() { None => "(a)".into(), Some(J::String(s)) => if s == "none" { String::new() } else { s.clone() }, Some(v) => if truthy(v) { "(a)".into() } else { String::new() } }; continue; }
            "share" => { let s = s0.unwrap_or("x"); if !["x", "y", "xy", "none"].contains(&s) { return Err("share: pilih \"x\", \"y\", atau \"xy\"".into()); } f.share = if s == "none" { String::new() } else { s.into() }; continue; }
            _ => {}
        }
        if f.panels.is_empty() { f.panels.push(panel(1, 1, 1)); }
        let p = f.panels.last_mut().unwrap();
        match k {
            "title" => p.title = a.first().map(show).unwrap_or_default(),
            "legend" => {
                if let Some(v) = a.first() { if !truthy(v) { p.legend.show = false; } else { p.legend.pos = v.clone(); } }
                if let Some(v) = o.get("frame") { p.legend.frame = truthy(v); }
                if let Some(v) = on("size") { p.legend.size = Some(v); }
                if let Some(v) = on("columns") { p.legend.cols = Some(v); }
            }
            "grid" => {
                p.grid.on = Some(a.first().map_or(true, truthy));
                if let Some(v) = o.get("minor") { p.grid.minor = truthy(v); }
                p.grid.color = check_color(o.get("color"), k)?; p.grid.width = on("width"); p.grid.dash = o.get("dash").and_then(|v| v.as_str()).map(str::to_string);
            }
            "frame" => { p.frame.style = s0.map(str::to_string); p.frame.color = check_color(o.get("color"), k)?; p.frame.width = on("width"); }
            "inset" => {
                let q = vec(Some(&J::Array(a.clone())), k)?;
                if q.len() != 2 && q.len() != 4 || q[1] <= q[0] { return Err("inset x0, x1 [, y0, y1], pos=\"top right\", w=0.4, h=0.4".into()); }
                p.inset = Some(Inset { x0: q[0], x1: q[1], y0: q.get(2).copied(), y1: q.get(3).copied(), pos: o.get("pos").and_then(|v| v.as_str()).unwrap_or("top right").into(), w: on("w").unwrap_or(0.4).clamp(0.1, 0.9), h: on("h").unwrap_or(0.4).clamp(0.1, 0.9) });
            }
            "xaxis" | "yaxis" | "zaxis" | "y2axis" => {
                let ax = match k { "xaxis" => &mut p.x, "yaxis" => &mut p.y, "zaxis" => &mut p.z, _ => &mut p.y2 };
                if let Some(v) = a.first() { ax.label = show(v); }
                if let Some(v) = on("min") { ax.min = Some(v); }
                if let Some(v) = on("max") { ax.max = Some(v); }
                if let Some(v) = on("size") { ax.size = Some(v); }
                if let Some(v) = o.get("log") { ax.log = truthy(v); }
                if let Some(v) = o.get("ticks") { ax.ticks = Some(vec(Some(v), k)?); }
                if let Some(v) = o.get("names") { ax.names = v.as_array().cloned(); }
            }
            _ => return Err(format!("perintah gambar '{k}' tidak dikenal")),
        }
    }
    if f.panels.is_empty() { f.panels.push(panel(1, 1, 1)); }
    Ok(f)
}

fn add(p: &mut Panel, k: &str, a: &[J], o: &Map<String, J>) -> Result<(), String> {
    let on = |q: &str| o.get(q).and_then(|v| v.as_f64());
    let os = |q: &str| o.get(q).and_then(|v| v.as_str()).map(str::to_string);
    let st = Series {
        k: k.into(), label: o.get("label").filter(|v| !v.is_array()).map(show).unwrap_or_default(), color: check_color(o.get("color"), k)?, width: on("width"), dash: os("dash"),
        marker: os("marker"), msize: on("size"), alpha: on("alpha"), show: true, right: os("axis").as_deref() == Some("right"), hatch: os("hatch"), map: os("map"), ..Default::default()
    };
    if let Some(m) = &st.map { if !crate::color::map_names().contains(&m.as_str()) { return Err(format!("{k}: map '{m}' tidak ada; pilih {}", crate::color::map_names().join(", "))); } }
    let same = |x: usize, y: usize| if x == y { Ok(()) } else { Err(format!("{k}: panjang x ({x}) dan y ({y}) berbeda")) };
    match k {
        "line" | "points" | "steps" | "stems" | "bars" | "converge" | "stack" => {
            let (xv, yv) = if a.len() >= 2 { (Some(&a[0]), &a[1]) } else { (None, a.first().ok_or_else(|| format!("{k}: data belum diberikan"))?) };
            let ys = cols(yv, k)?;
            let cats = xv.filter(|v| v.as_array().is_some_and(|a| a.iter().any(|q| q.is_string()))).and_then(|v| texts(Some(v)));
            let x = match (&cats, xv) { (Some(c), _) => (0..c.len()).map(|i| i as f64).collect(), (None, Some(v)) => vec(Some(v), k)?, _ => (0..ys[0].len()).map(|i| i as f64).collect::<Vec<_>>() };
            let many = ys.len() > 1;
            let by = match o.get("by") { Some(v) => vec(Some(v), k)?, None => vec![] };
            let labels = o.get("label").and_then(|v| v.as_array());
            let mut base = vec![0.0; x.len()];
            for (j, y) in ys.into_iter().enumerate() {
                same(x.len(), y.len())?;
                if !by.is_empty() && by.len() != y.len() { return Err(format!("{k}: by harus sepanjang data")); }
                let label = if many { labels.and_then(|l| l.get(j)).map(show).unwrap_or(format!("{} {}", if st.label.is_empty() { "kolom" } else { &st.label }, j)) } else { st.label.clone() };
                let mut s = Series { x: x.clone(), cats: cats.clone(), y, label, c: by.clone(), ..st.clone() };
                match k {
                    // Nilai terbaik sejauh ini
                    "converge" => { s.k = "steps".into(); let mut m = f64::INFINITY; for v in s.y.iter_mut() { if v.is_finite() { m = m.min(*v); } *v = m; } if j == 0 && s.y.iter().all(|v| *v > 0.0) && !o.contains_key("linear") { p.y.log = true; } }
                    "stack" => { s.k = "area".into(); s.alpha = Some(st.alpha.unwrap_or(0.85)); s.y0 = base.clone(); for (q, v) in s.y.iter_mut().zip(&mut base) { *q += *v; *v = *q; } }
                    "bars" => s.stacked = o.get("stacked").is_some_and(truthy),
                    "points" if !by.is_empty() => { s.bar = o.get("bar").map_or(true, truthy); }
                    _ => {}
                }
                p.series.push(s);
            }
        }
        "area" => {
            let x = vec(a.first(), k)?;
            let (lo, hi) = if a.len() > 2 { (vec(a.get(1), k)?, vec(a.get(2), k)?) } else { (vec![0.0; x.len()], vec(a.get(1), k)?) };
            same(x.len(), lo.len())?; same(x.len(), hi.len())?;
            p.series.push(Series { x, y: hi, y0: lo, alpha: Some(st.alpha.unwrap_or(0.3)), ..st });
        }
        "band" => {
            // band x, rerata, simpangan [, simpangan atas]
            let (x, y, d) = (vec(a.first(), k)?, vec(a.get(1), k)?, vec(a.get(2), k)?);
            let u = if a.len() > 3 { vec(a.get(3), k)? } else { d.clone() };
            same(x.len(), y.len())?; same(x.len(), d.len())?; same(x.len(), u.len())?;
            let m = on("k").unwrap_or(1.0);
            let lo = y.iter().zip(&d).map(|(a, b)| a - m * b).collect();
            let hi = y.iter().zip(&u).map(|(a, b)| a + m * b).collect();
            p.series.push(Series { x, y, y0: lo, e: hi, alpha: Some(st.alpha.unwrap_or(0.22)), ..st });
        }
        "errors" => { let (x, y, e) = (vec(a.first(), k)?, vec(a.get(1), k)?, vec(a.get(2), k)?); same(x.len(), y.len())?; same(x.len(), e.len())?; p.series.push(Series { x, y, e, marker: Some(st.marker.clone().unwrap_or("o".into())), ..st }); }
        "arrows" => { let q: Vec<Vec<f64>> = (0..4).map(|i| vec(a.get(i), k)).collect::<Result<_, _>>()?; for v in &q[1..] { same(q[0].len(), v.len())?; } let mut q = q.into_iter(); p.series.push(Series { x: q.next().unwrap(), y: q.next().unwrap(), e: q.next().unwrap(), c: q.next().unwrap(), bw: on("scale").unwrap_or(1.0), ..st }); }
        "hist" => {
            let d: Vec<f64> = vec(a.first(), k)?.into_iter().filter(|v| v.is_finite()).collect();
            if d.is_empty() { return Err("hist: tidak ada data".into()); }
            let (lo, hi) = ext(&d);
            let n = (on("bins").unwrap_or(((d.len() as f64).log2() + 1.0).ceil()).round() as usize).clamp(1, 2000);
            let w = if hi > lo { hi - lo } else { 1.0 } / n as f64;
            let mut y = vec![0.0; n];
            for v in &d { y[(((v - lo) / w) as usize).min(n - 1)] += 1.0; }
            if o.get("density").is_some_and(truthy) { y.iter_mut().for_each(|c| *c /= d.len() as f64 * w); }
            p.series.push(Series { x: (0..n).map(|i| lo + w * (i as f64 + 0.5)).collect(), y, bw: w, ..st });
        }
        "box" | "violin" => {
            let g: Vec<Vec<f64>> = cols(a.first().ok_or("box: data belum diberikan")?, k)?.into_iter().map(|g| { let mut g: Vec<f64> = g.into_iter().filter(|v| v.is_finite()).collect(); g.sort_by(f64::total_cmp); g }).collect();
            let names = texts(o.get("names")).unwrap_or((1..=g.len()).map(|i| i.to_string()).collect());
            p.series.push(Series { groups: g, names, ..st });
        }
        "heat" | "contour" | "surface" => {
            let z = mat(a.last(), k)?;
            let (x, y) = if a.len() >= 3 { (vec(a.first(), k)?, vec(a.get(1), k)?) } else { ((0..z[0].len()).map(|i| i as f64).collect(), (0..z.len()).map(|i| i as f64).collect()) };
            if x.len() != z[0].len() || y.len() != z.len() { return Err(format!("{k}: Z {}x{} butuh x sepanjang {} dan y sepanjang {}", z.len(), z[0].len(), z[0].len(), z.len())); }
            let fill = o.get("fill").is_some_and(truthy);
            let lv = o.get("levels").filter(|v| !v.is_number()).map(|v| vec(Some(v), k)).transpose()?;
            p.series.push(Series { x, y, z, map: Some(st.map.clone().unwrap_or("viridis".into())), levels: lv, nlev: on("levels"), fill, bar: o.get("bar").map_or(k == "heat" || fill, truthy), ..st });
        }
        "blocks" => { let names = texts(a.first()).unwrap_or_default(); if names.is_empty() { return Err("blocks: diagram kosong".into()); } p.series.push(Series { names, ..st }); }
        "pie" => { let v = vec(a.last(), k)?; if v.iter().any(|q| !(*q >= 0.0)) { return Err("pie: nilai harus >= 0".into()); } let names = texts(o.get("names")).or_else(|| if a.len() > 1 { texts(a.first()) } else { None }).unwrap_or((1..=v.len()).map(|i| i.to_string()).collect()); p.series.push(Series { y: v, names, ..st }); }
        "hline" | "vline" => { let v = *vec(a.first(), k)?.first().ok_or("hline: nilai belum diberikan")?; p.series.push(Series { at: v, ..st }); }
        "note" => {
            let to = o.get("to").map(|v| vec(Some(v), k)).transpose()?.filter(|v| v.len() == 2).map(|v| [v[0], v[1]]);
            p.series.push(Series { x: vec(a.first(), k)?, y: vec(a.get(1), k)?, text: a.get(2).map(show).unwrap_or_default(), to, ..st });
        }
        "pareto" => {
            // Kedua tujuan diminimalkan
            let (x, y) = (vec(a.first(), k)?, vec(a.get(1), k)?);
            same(x.len(), y.len())?;
            let mut ix: Vec<usize> = (0..x.len()).filter(|&i| x[i].is_finite() && y[i].is_finite()).collect();
            ix.sort_by(|&a, &b| x[a].total_cmp(&x[b]).then(y[a].total_cmp(&y[b])));
            let mut m = f64::INFINITY;
            let fr: Vec<usize> = ix.into_iter().filter(|&i| { let k = y[i] < m; if k { m = y[i]; } k }).collect();
            let name = if st.label.is_empty() { "Front Pareto".to_string() } else { st.label.clone() };
            p.series.push(Series { k: "points".into(), color: Some("#a6a6a6".into()), msize: Some(st.msize.unwrap_or(1.3)), label: os("others").unwrap_or("Terdominasi".into()), x: x.clone(), y: y.clone(), marker: None, alpha: Some(0.7), ..st.clone() });
            p.series.push(Series { k: "steps".into(), label: name, marker: Some(st.marker.clone().unwrap_or("o".into())), x: fr.iter().map(|&i| x[i]).collect(), y: fr.iter().map(|&i| y[i]).collect(), ..st });
        }
        "spectrum" => {
            let y = vec(a.first(), k)?;
            let fs = on("fs").unwrap_or(1.0);
            let (f, m) = spectrum(&y, fs, os("window").as_deref() != Some("none"))?;
            if p.x.label.is_empty() { p.x.label = if o.contains_key("fs") { "Frekuensi (Hz)".into() } else { "Frekuensi (siklus/sampel)".into() }; }
            if p.y.label.is_empty() { p.y.label = "Amplitudo".into(); }
            p.series.push(Series { k: "line".into(), x: f, y: m, ..st });
        }
        _ => unreachable!(),
    }
    Ok(())
}

pub fn ext(a: &[f64]) -> (f64, f64) { a.iter().filter(|v| v.is_finite()).fold((f64::INFINITY, f64::NEG_INFINITY), |m, v| (m.0.min(*v), m.1.max(*v))) }

/// Spektrum amplitudo satu sisi dengan jendela Hann (amplitudo dikoreksi terhadap penguatan jendela).
fn spectrum(y: &[f64], fs: f64, hann: bool) -> Result<(Vec<f64>, Vec<f64>), String> {
    let n = y.len();
    if n < 4 || y.iter().any(|v| !v.is_finite()) { return Err("spectrum: butuh minimal 4 sampel yang semuanya angka".into()); }
    let tau = std::f64::consts::TAU;
    let w: Vec<f64> = (0..n).map(|i| if hann { 0.5 - 0.5 * (tau * i as f64 / n as f64).cos() } else { 1.0 }).collect();
    let g: f64 = w.iter().sum();
    let mean = y.iter().sum::<f64>() / n as f64;
    // Chirp-z (Bluestein) agar panjang data bebas
    let m = (2 * n - 1).next_power_of_two();
    let ch = |k: usize| { let a = std::f64::consts::PI * ((k * k) % (2 * n)) as f64 / n as f64; (a.cos(), a.sin()) };
    let (mut a, mut b) = (vec![(0.0, 0.0); m], vec![(0.0, 0.0); m]);
    for k in 0..n { let (c, s) = ch(k); let v = (y[k] - mean) * w[k]; a[k] = (v * c, -v * s); b[k] = (c, s); if k > 0 { b[m - k] = (c, s); } }
    fft(&mut a, false); fft(&mut b, false);
    for (p, q) in a.iter_mut().zip(&b) { *p = (p.0 * q.0 - p.1 * q.1, p.0 * q.1 + p.1 * q.0); }
    fft(&mut a, true);
    let h = n / 2 + 1;
    Ok(((0..h).map(|k| k as f64 * fs / n as f64).collect(), (0..h).map(|k| { let v = a[k].0.hypot(a[k].1) / m as f64 / g; if k == 0 { v + mean.abs() } else if 2 * k == n { v } else { 2.0 * v } }).collect()))
}
fn fft(a: &mut [(f64, f64)], inv: bool) {
    let n = a.len();
    let mut j = 0;
    for i in 1..n { let mut b = n >> 1; while j & b != 0 { j ^= b; b >>= 1; } j |= b; if i < j { a.swap(i, j); } }
    let mut l = 2;
    while l <= n {
        let t = if inv { 1.0 } else { -1.0 } * std::f64::consts::TAU / l as f64;
        for k in 0..l / 2 { let (s, c) = (t * k as f64).sin_cos(); let mut i = k; while i < n { let (u, v) = (a[i], a[i + l / 2]); let q = (v.0 * c - v.1 * s, v.0 * s + v.1 * c); a[i] = (u.0 + q.0, u.1 + q.1); a[i + l / 2] = (u.0 - q.0, u.1 - q.1); i += l; } }
        l *= 2;
    }
}

/// `bode num, den`: magnitudo (dB) dan fase (derajat) fungsi alih kontinu, dua panel bertumpuk.
fn bode(f: &mut Figure, a: &[J], o: &Map<String, J>, size_set: bool) -> Result<(), String> {
    let (nu, de) = (vec(a.first(), "bode")?, vec(a.get(1), "bode")?);
    if de.iter().all(|v| *v == 0.0) || nu.is_empty() { return Err("bode pembilang, penyebut: koefisien dari pangkat tertinggi".into()); }
    let on = |q: &str| o.get(q).and_then(|v| v.as_f64()).filter(|v| *v > 0.0);
    // Rentang bawaan: satu setengah dekade di luar batas akar Cauchy
    let sc = |c: &[f64]| { let c: Vec<f64> = c.iter().copied().skip_while(|v| *v == 0.0).collect(); let n = c.len(); let mut r = vec![]; for i in 1..n { if c[i] != 0.0 { r.push((c[i] / c[0]).abs().powf(1.0 / i as f64)); } } r };
    // Kurva berikutnya memakai rentang frekuensi kurva pertama
    let prev = f.panels.last().filter(|p| p.y.label.starts_with("Fase")).and_then(|p| p.series.first()).map(|s| ext(&s.x));
    let r: Vec<f64> = sc(&nu).into_iter().chain(sc(&de)).collect();
    let (l, h) = if r.is_empty() { (0.1, 10.0) } else { let (a, b) = ext(&r); (a / 30.0, b * 30.0) };
    let (l, h) = prev.unwrap_or((l, h));
    let (l, h) = (on("min").unwrap_or(l), on("max").unwrap_or(h));
    if h <= l { return Err("bode: max harus lebih besar dari min".into()); }
    let n = 400;
    let w: Vec<f64> = (0..n).map(|i| l * (h / l).powf(i as f64 / (n - 1) as f64)).collect();
    let ev = |c: &[f64], w: f64| c.iter().fold((0.0, 0.0), |s, k| (-s.1 * w + k, s.0 * w));
    let (mut mag, mut ph) = (vec![], vec![]);
    let mut last: Option<f64> = None;
    for &w in &w {
        let (a, b) = (ev(&nu, w), ev(&de, w));
        mag.push(20.0 * (a.0.hypot(a.1) / b.0.hypot(b.1)).log10());
        let mut p = (a.1.atan2(a.0) - b.1.atan2(b.0)).to_degrees();
        if let Some(q) = last { while p - q > 180.0 { p -= 360.0; } while p - q < -180.0 { p += 360.0; } } else { while p > 180.0 { p -= 360.0; } while p <= -180.0 { p += 360.0; } }
        last = Some(p);
        ph.push(p);
    }
    let is = f.panels.len() >= 2 && f.panels[f.panels.len() - 1].y.label.starts_with("Fase");
    if !is {
        if f.panels.iter().any(|p| !p.series.is_empty()) { return Err("bode memakai dua panel sendiri; letakkan di blok figure terpisah".into()); }
        f.panels = vec![panel(2, 1, 1), panel(2, 1, 2)];
        f.share = "x".into();
        if !size_set { f.h = 100.0; }
        f.panels[0].y.label = "Magnitudo (dB)".into();
        f.panels[1].y.label = "Fase (\\deg)".into();
        f.panels[1].x.label = "\\omega (rad/s)".into();
        f.panels[1].legend.show = false;
        for p in &mut f.panels { p.x.log = true; p.grid.on = Some(true); }
    }
    let k = f.panels.len();
    let mut q = Map::new(); for (n, v) in o { if !["min", "max"].contains(&n.as_str()) { q.insert(n.clone(), v.clone()); } }
    let (wj, mj, pj) = (J::from(w), J::from(mag), J::from(ph));
    add(&mut f.panels[k - 2], "line", &[wj.clone(), mj], &q)?;
    add(&mut f.panels[k - 1], "line", &[wj, pj], &q)
}
