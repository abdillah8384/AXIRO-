//! Tata letak: panel, sumbu, seri, legenda. Satuan pt pada ukuran cetak sebenarnya, jadi huruf 8 pt tercetak 8 pt.

use crate::color::{cmap, hex, look, luma, mix, Look, Rgb};
use crate::model::{ext, Axis, Figure, Panel, Series};
use crate::scene::*;
use crate::text::Fonts;
use serde::Serialize;

const MM: f64 = 72.0 / 25.4;

#[derive(Clone, Debug, Default, Serialize)]
pub struct Ax { pub lo: f64, pub hi: f64, pub log: bool, pub cat: bool, #[serde(skip)] ticks: Vec<f64>, #[serde(skip)] text: Vec<String>, #[serde(skip)] minor: Vec<f64>, #[serde(skip)] e: i32 }
/// Letak panel pada kertas untuk interaksi di layar.
#[derive(Clone, Debug, Default, Serialize)]
pub struct Hot { pub pi: usize, pub x: f64, pub y: f64, pub w: f64, pub h: f64, pub kind: &'static str, pub xa: Ax, pub ya: Ax, pub y2: Option<Ax>, pub cats: Option<Vec<String>>, pub leg: Option<[f64; 4]>, pub colors: Vec<String> }

fn nice(lo: f64, hi: f64, n: f64) -> (Vec<f64>, f64) {
    let raw = (hi - lo) / n.max(1.0);
    let m = 10f64.powf(raw.log10().floor());
    let f = raw / m;
    let st = if f < 1.5 { 1.0 } else if f < 3.0 { 2.0 } else if f < 7.0 { 5.0 } else { 10.0 } * m;
    let dec = (-st.log10().floor()).max(0.0) as usize;
    let mut t = vec![];
    let mut i = (lo / st - 1e-9).ceil();
    while i * st <= hi + st * 1e-9 && t.len() < 200 { let v = i * st; t.push(if dec < 15 { format!("{v:.dec$}").parse().unwrap_or(v) } else { v }); i += 1.0; }
    (t, st)
}
fn fmt_ticks(t: &[f64]) -> (Vec<String>, i32) {
    let m = t.iter().fold(0.0f64, |a, v| a.max(v.abs()));
    if m == 0.0 { return (t.iter().map(|_| "0".into()).collect(), 0); }
    let e = if m >= 1e5 || m < 1e-3 { m.log10().floor() as i32 } else { 0 };
    let v: Vec<f64> = t.iter().map(|x| x / 10f64.powi(e)).collect();
    let d = (0..=6).find(|&d| v.iter().all(|x| { let k = 10f64.powi(d); ((x * k).round() / k - x).abs() < 1e-7 * (m / 10f64.powi(e)) })).unwrap_or(6) as usize;
    (v.iter().map(|x| format!("{:.*}", d, if x.abs() < 1e-12 { 0.0 } else { *x }).replace('-', "−")).collect(), e)
}
fn pow10(e: i32) -> String { format!("10^{{{}}}", e.to_string().replace('-', "−")) }

fn axis(ax: &Axis, vals: &[f64], cats: Option<&[String]>, zero: bool, tight: bool, n: f64) -> Ax {
    if let Some(c) = cats { return Ax { cat: true, lo: -0.5, hi: c.len() as f64 - 0.5, ticks: (0..c.len()).map(|i| i as f64).collect(), text: c.to_vec(), ..Default::default() }; }
    let v: Vec<f64> = vals.iter().copied().filter(|x| x.is_finite() && (!ax.log || *x > 0.0)).collect();
    let (mut lo, mut hi) = if v.is_empty() { if ax.log { (1.0, 10.0) } else { (0.0, 1.0) } } else { ext(&v) };
    if ax.log {
        let (mut a, mut b) = (lo.log10(), hi.log10());
        if a == b { a -= 0.5; b += 0.5; }
        let m = (b - a) * if tight { 0.0 } else { 0.04 };
        lo = ax.min.filter(|v| *v > 0.0).unwrap_or(10f64.powf(a - m)); hi = ax.max.filter(|v| *v > 0.0).unwrap_or(10f64.powf(b + m));
    } else {
        if zero { lo = lo.min(0.0); hi = hi.max(0.0); }
        if lo == hi { let d = if lo != 0.0 { lo.abs() * 0.1 } else { 1.0 }; lo -= d; hi += d; }
        let m = (hi - lo) * if tight { 0.0 } else { 0.05 };
        let (l0, h0) = (lo, hi);
        lo -= m; hi += m;
        if zero && l0 == 0.0 { lo = 0.0; }
        if zero && h0 == 0.0 { hi = 0.0; }
        lo = ax.min.unwrap_or(lo); hi = ax.max.unwrap_or(hi);
    }
    if !(hi > lo) { hi = lo + lo.abs().max(1.0) * 1e-6 + if ax.log { lo * 9.0 } else { 1.0 }; }
    let (mut ticks, mut text, mut minor, mut e): (Vec<f64>, Vec<String>, Vec<f64>, i32);
    minor = vec![]; e = 0;
    if let Some(t) = &ax.ticks { ticks = t.iter().copied().filter(|t| *t >= lo && *t <= hi).collect(); (text, e) = fmt_ticks(&ticks); }
    else if ax.log {
        let (a, b) = ((lo.log10() - 1e-9).ceil() as i32, (hi.log10() + 1e-9).floor() as i32);
        let sk = (((b - a + 1) as f64 / (n + 2.0)).ceil() as i32).max(1);
        ticks = (a..=b).filter(|i| (i - a) % sk == 0).map(|i| 10f64.powi(i)).collect();
        if ticks.len() < 2 { ticks = nice(lo, hi, n).0.into_iter().filter(|t| *t > 0.0).collect(); (text, e) = fmt_ticks(&ticks); } else { text = ticks.iter().map(|t| pow10(t.log10().round() as i32)).collect(); }
        if b - a < 12 { for i in a - 1..=b { for k in 2..10 { let t = k as f64 * 10f64.powi(i); if t >= lo && t <= hi { minor.push(t); } } } }
    } else {
        let (t, st) = nice(lo, hi, n);
        ticks = t; (text, e) = fmt_ticks(&ticks);
        let s = st / if (st / 10f64.powf(st.log10().floor())).round() == 2.0 { 4.0 } else { 5.0 };
        let mut i = (lo / s).ceil();
        while i * s <= hi && minor.len() < 400 { minor.push(i * s); i += 1.0; }
    }
    if let Some(nm) = &ax.names { text = (0..ticks.len()).map(|i| nm.get(i).map(|v| v.as_str().map(str::to_string).unwrap_or_else(|| v.to_string())).unwrap_or_default()).collect(); }
    Ax { lo, hi, log: ax.log, cat: false, ticks, text, minor, e }
}
/// Data -> kertas.
#[derive(Clone, Copy)]
struct Map { log: bool, lo: f64, hi: f64, a: f64, b: f64 }
impl Map {
    fn new(x: &Ax, a: f64, b: f64) -> Map { let g = |v: f64| if x.log { v.log10() } else { v }; Map { log: x.log, lo: g(x.lo), hi: g(x.hi), a, b } }
    fn at(&self, v: f64) -> f64 { let v = if self.log { if v > 0.0 { v.log10() } else { return f64::NAN } } else { v }; self.a + (v - self.lo) / (self.hi - self.lo) * (self.b - self.a) }
}

fn quant(s: &[f64], q: f64) -> f64 { let k = (s.len() - 1) as f64 * q; let i = k as usize; s[i] + (s.get(i + 1).unwrap_or(&s[i]) - s[i]) * (k - i as f64) }
fn bandwidth(g: &[f64]) -> f64 { let n = g.len() as f64; let m = g.iter().sum::<f64>() / n; let s = (g.iter().map(|v| (v - m).powi(2)).sum::<f64>() / (n - 1.0).max(1.0)).sqrt(); (1.06 * s).max(1e-9) * n.powf(-0.2) }
/// Kurva sangat rapat diringankan: per 0,1 pt disimpan titik awal, terendah, tertinggi, akhir.
fn thin(d: Vec<Seg>) -> Vec<Seg> {
    if d.len() < 4000 { return d; }
    let xy = |s: &Seg| match s { Seg::M(x, y) | Seg::L(x, y) => (*x, *y), _ => (0.0, 0.0) };
    let mut o = vec![];
    let mut i = 0;
    while i < d.len() {
        let k = (xy(&d[i]).0 * 10.0).floor();
        let (mut j, mut lo, mut hi) = (i, i, i);
        while j + 1 < d.len() && matches!(d[j + 1], Seg::L(..)) && (xy(&d[j + 1]).0 * 10.0).floor() == k { j += 1; if xy(&d[j]).1 < xy(&d[lo]).1 { lo = j; } if xy(&d[j]).1 > xy(&d[hi]).1 { hi = j; } }
        let mut q = [i, lo, hi, j]; q.sort_unstable();
        for (n, v) in q.iter().enumerate() { if n == 0 || q[n - 1] != *v { o.push(d[*v]); } }
        i = j + 1;
    }
    o
}
/// Potong poligon ke setengah bidang nilai z >= l (atau <= l).
fn cut(p: &[(f64, f64, f64)], l: f64, up: bool) -> Vec<(f64, f64, f64)> {
    let inn = |z: f64| if up { z >= l } else { z <= l };
    let mut o = vec![];
    for i in 0..p.len() {
        let (a, b) = (p[i], p[(i + 1) % p.len()]);
        if inn(a.2) { o.push(a); }
        if inn(a.2) != inn(b.2) { let t = (l - a.2) / (b.2 - a.2); o.push((a.0 + t * (b.0 - a.0), a.1 + t * (b.1 - a.1), l)); }
    }
    o
}
fn march(s: &Series, l: f64) -> Vec<((f64, f64), (f64, f64))> {
    let mut o = vec![];
    for i in 0..s.y.len().saturating_sub(1) { for j in 0..s.x.len().saturating_sub(1) {
        let c = [(s.x[j], s.y[i], s.z[i][j]), (s.x[j + 1], s.y[i], s.z[i][j + 1]), (s.x[j + 1], s.y[i + 1], s.z[i + 1][j + 1]), (s.x[j], s.y[i + 1], s.z[i + 1][j])];
        if c.iter().any(|q| !q.2.is_finite()) { continue; }
        let mut h = vec![];
        for k in 0..4 { let (a, b) = (c[k], c[(k + 1) % 4]); if (a.2 < l) != (b.2 < l) { let t = (l - a.2) / (b.2 - a.2); h.push((a.0 + t * (b.0 - a.0), a.1 + t * (b.1 - a.1))); } }
        if h.len() == 2 { o.push((h[0], h[1])); }
        else if h.len() == 4 { let m = (((c[0].2 + c[1].2 + c[2].2 + c[3].2) / 4.0) < l) == (c[0].2 < l); if m { o.push((h[0], h[1])); o.push((h[2], h[3])); } else { o.push((h[0], h[3])); o.push((h[1], h[2])); } }
    } }
    o
}
/// Sambung ruas-ruas kontur menjadi garis panjang agar pola putus-putusnya rapi.
fn chain(s: Vec<((f64, f64), (f64, f64))>) -> Vec<Vec<(f64, f64)>> {
    use std::collections::HashMap;
    let key = |p: (f64, f64)| ((p.0 * 1e4).round() as i64, (p.1 * 1e4).round() as i64);
    let mut at: HashMap<(i64, i64), Vec<usize>> = HashMap::new();
    for (i, q) in s.iter().enumerate() { at.entry(key(q.0)).or_default().push(i); at.entry(key(q.1)).or_default().push(i); }
    let mut used = vec![false; s.len()];
    let mut out = vec![];
    for i in 0..s.len() {
        if used[i] { continue; }
        used[i] = true;
        let mut l = std::collections::VecDeque::from([s[i].0, s[i].1]);
        for front in [false, true] {
            loop {
                let e = if front { l[0] } else { l[l.len() - 1] };
                let Some(&k) = at[&key(e)].iter().find(|&&k| !used[k]) else { break };
                used[k] = true;
                let n = if key(s[k].0) == key(e) { s[k].1 } else { s[k].0 };
                if front { l.push_front(n) } else { l.push_back(n) }
            }
        }
        out.push(l.into_iter().collect());
    }
    out
}

struct Draw<'a> { p: Vec<Prim>, f: &'a Fonts, fg: Rgb, fs: f64 }
#[derive(Clone)]
struct Tx { size: f64, a: Anchor, rot: f64, bold: bool, c: Rgb, id: String }
impl Draw<'_> {
    fn fill(&mut self, d: Vec<Seg>, c: Rgb, alpha: f64) { self.p.push(Prim::Path { d, fill: Some(c), stroke: None, alpha, id: String::new() }); }
    fn line(&mut self, d: Vec<Seg>, c: Rgb, w: f64, dash: Vec<f64>, alpha: f64) { if w > 0.0 { self.p.push(Prim::Path { d, fill: None, stroke: Some(Stroke { c, w, dash }), alpha, id: String::new() }); } }
    fn both(&mut self, d: Vec<Seg>, f: Rgb, c: Rgb, w: f64, alpha: f64) { self.p.push(Prim::Path { d, fill: Some(f), stroke: Some(Stroke { c, w, dash: vec![] }), alpha, id: String::new() }); }
    fn t(&self) -> Tx { Tx { size: self.fs, a: Anchor::Middle, rot: 0.0, bold: false, c: self.fg, id: String::new() } }
    fn text(&mut self, x: f64, y: f64, s: &str, o: Tx) { if !s.is_empty() { self.p.push(Prim::Text { x, y, s: s.into(), size: o.size, c: o.c, a: o.a, rot: o.rot, bold: o.bold, id: o.id }); } }
    fn w(&self, s: &str, z: f64) -> f64 { self.f.width(s, z, false) }
    fn mark(&mut self, m: &str, x: f64, y: f64, r: f64, c: Rgb, al: f64, open: Option<Rgb>) {
        if !x.is_finite() || !y.is_finite() { return; }
        let q: &[(f64, f64)] = match m { "s" => &[(-1., -1.), (1., -1.), (1., 1.), (-1., 1.)], "d" => &[(0., -1.35), (1.35, 0.), (0., 1.35), (-1.35, 0.)], "^" => &[(0., -1.25), (1.15, 0.85), (-1.15, 0.85)], "v" => &[(0., 1.25), (1.15, -0.85), (-1.15, -0.85)], _ => &[] };
        match m {
            "x" | "+" => { let k = if m == "x" { 0.8 * r } else { 1.1 * r }; let mut d = vec![]; if m == "x" { d.extend(seg(x - k, y - k, x + k, y + k)); d.extend(seg(x - k, y + k, x + k, y - k)); } else { d.extend(seg(x - k, y, x + k, y)); d.extend(seg(x, y - k, x, y + k)); } self.line(d, c, (r * 0.4).max(0.6), vec![], al); }
            _ => {
                let d = if q.is_empty() { circle(x, y, if m == "." { r * 0.6 } else { r }) } else { poly(q.iter().map(|p| (x + p.0 * r * 0.9, y + p.1 * r * 0.9)), true) };
                match open { Some(bg) => self.both(d, bg, c, (r * 0.32).clamp(0.5, 1.2), al), None => self.fill(d, c, al) }
            }
        }
    }
    /// Arsir di dalam persegi.
    fn hatch(&mut self, h: &str, x: f64, y: f64, w: f64, ht: f64, c: Rgb) {
        let st = if h.len() > 1 && h != "xx" { 2.6 } else { 4.0 };
        let mut d = vec![];
        let mut diag = |sg: f64| {
            // Garis x*sg + y = k dipotong ke persegi
            let (lo, hi) = (if sg > 0.0 { x + y } else { y - x - w }, if sg > 0.0 { x + w + y + ht } else { y + ht - x });
            let mut k = (lo / st).ceil() * st;
            while k < hi { let g = |yy: f64| (k - yy) * sg; let (mut a, mut b) = (g(y), g(y + ht)); let (mut ya, mut yb) = (y, y + ht); if a > b { std::mem::swap(&mut a, &mut b); std::mem::swap(&mut ya, &mut yb); } let yy = |xx: f64| k - xx * sg; if a < x { ya = yy(x); a = x; } if b > x + w { yb = yy(x + w); b = x + w; } if a < b { d.extend(seg(a, ya, b, yb)); } k += st; }
        };
        if h.contains('/') || h.contains('x') { diag(1.0); }
        if h.contains('\\') || h.contains('x') { diag(-1.0); }
        if h.contains('-') || h.contains('+') { let mut k = (y / st).ceil() * st; while k < y + ht { d.extend(seg(x, k, x + w, k)); k += st; } }
        if h.contains('|') || h.contains('+') { let mut k = (x / st).ceil() * st; while k < x + w { d.extend(seg(k, y, k, y + ht)); k += st; } }
        self.line(d, c, 0.45, vec![], 1.0);
        if h.contains('.') { let mut yy = (y / st).ceil() * st + 1.0; while yy < y + ht - 0.6 { let mut xx = (x / st).ceil() * st + 1.0; while xx < x + w - 0.6 { let q = circle(xx, yy, 0.45); self.fill(q, c, 1.0); xx += st; } yy += st; } }
    }
}

const DASHES: [&str; 4] = ["-", "--", "-.", ":"];
const MARKS: [&str; 6] = ["o", "s", "^", "d", "v", "x"];
const HATCH: [&str; 6] = ["", "//", "xx", "..", "\\\\", "--"];

/// Seri dengan gaya yang sudah ditetapkan (warna, putus-putus, penanda).
struct Sty { c: Rgb, dash: String, marker: String, hatch: String, idx: usize }

/// Semua yang dihitung sebelum menggambar satu panel 2 dimensi.
struct Prep { xa: Ax, ya: Ax, y2: Option<Ax>, cats: Option<Vec<String>>, l: f64, r: f64, t: f64, b: f64, img: bool, bstep: f64, cbar: Option<usize>, hide_x: bool, hide_y: bool, yw: f64, y2w: f64 }

pub fn layout(f: &Figure) -> (Scene, Vec<Hot>) {
    let l = look(&f.look).unwrap_or_else(|| look("paper").unwrap());
    let fonts = Fonts::new(&f.font);
    let (w, h, fs) = (f.w * MM, f.h * MM, f.fs.clamp(2.0, 100.0));
    let mut g = Draw { p: vec![], f: &fonts, fg: l.fg, fs };
    let mut hots = vec![];
    g.fill(rect(0.0, 0.0, w, h), l.bg, 1.0);
    let multi = f.panels.len() > 1;
    let mut top = 2.0;
    if multi && f.show_title && !f.title.is_empty() { let t = Tx { size: fs * 1.15, bold: true, id: "title".into(), ..g.t() }; g.text(w / 2.0, fs * 1.35 + 2.0, &f.title, t); top += fs * 1.8; }

    let stys: Vec<Vec<Sty>> = f.panels.iter().map(|p| styles(p, l)).collect();
    let is3 = |p: &Panel| p.series.iter().any(|s| s.show && s.k == "surface");
    let blk = |p: &Panel| p.series.iter().any(|s| s.show && s.k == "blocks");
    let pie = |p: &Panel| p.series.iter().any(|s| s.show && s.k == "pie") || blk(p);
    let flat = |p: &Panel| !is3(p) && !pie(p);
    let cell = |p: &Panel| { let (cw, ch) = (w / p.c.max(1) as f64, (h - top) / p.r.max(1) as f64); let i = p.i.max(1) - 1; ((i % p.c.max(1)) as f64 * cw, top + (i / p.c.max(1)) as f64 * ch, cw, ch) };
    let tag = |k: usize| -> String { if f.tags.is_empty() || !(multi || f.tags != "(a)") { return String::new(); } let c = (b'a' + (k % 26) as u8) as char; f.tags.chars().map(|q| if q == 'a' { c } else if q == 'A' { c.to_ascii_uppercase() } else { q }).collect() };
    let title = |k: usize, p: &Panel| -> String {
        let t = if !p.title.is_empty() { p.title.clone() } else if !multi && f.show_title { f.title.clone() } else { String::new() };
        let g = tag(k);
        if g.is_empty() { t } else if t.is_empty() { g } else { format!("{g} {t}") }
    };
    let head = |k: usize, p: &Panel| if title(k, p).is_empty() { fs * 0.7 } else { fs * 1.9 };

    // --- hitung sumbu dan margin, lalu samakan antar panel agar tepinya lurus ---
    let share = |a: char, p: &Panel, q: &Panel| f.share.contains(a) && p.r == q.r && p.c == q.c && flat(q) && if a == 'x' { (p.i - 1) % p.c == (q.i - 1) % q.c } else { (p.i - 1) / p.c == (q.i - 1) / q.c };
    let mut prep: Vec<Option<Prep>> = f.panels.iter().enumerate().map(|(k, p)| if flat(p) { let (_, _, cw, ch) = cell(p); Some(prepare(&g, f, l, p, k, cw, ch, head(k, p), &share)) } else { None }).collect();
    let same: Vec<(usize, usize, usize, usize)> = f.panels.iter().map(|p| (p.r, p.c, (p.i.max(1) - 1) % p.c.max(1), (p.i.max(1) - 1) / p.c.max(1))).collect();
    let mar: Vec<Option<[f64; 4]>> = prep.iter().map(|q| q.as_ref().map(|q| [q.l, q.r, q.t, q.b])).collect();
    for (k, q) in prep.iter_mut().enumerate() {
        let Some(q) = q else { continue };
        for (j, m) in mar.iter().enumerate() {
            let Some(m) = m else { continue };
            if (same[j].0, same[j].1) != (same[k].0, same[k].1) { continue; }
            if same[j].2 == same[k].2 { q.l = q.l.max(m[0]); q.r = q.r.max(m[1]); }
            if same[j].3 == same[k].3 { q.t = q.t.max(m[2]); q.b = q.b.max(m[3]); }
        }
    }

    for (pi, p) in f.panels.iter().enumerate() {
        let (cx, cy, cw, ch) = cell(p);
        let ttl = title(pi, p);
        let colors: Vec<String> = stys[pi].iter().map(|s| crate::color::to_hex(s.c)).collect();
        let th = head(pi, p);
        let tid = if p.title.is_empty() && !multi { "title".to_string() } else { format!("panels.{pi}.title") };
        let tx = Tx { size: fs * 1.05, bold: true, id: tid, ..g.t() };
        if pie(p) || is3(p) {
            g.text(cx + cw / 2.0, cy + fs * 1.3, &ttl, tx);
            if blk(p) { scheme(&mut g, p.series.iter().find(|s| s.show && s.k == "blocks").unwrap(), &stys[pi], cx, cy + th, cw, ch - th); } else if pie(p) { draw_pie(&mut g, l, p.series.iter().find(|s| s.show && s.k == "pie").unwrap(), cx, cy + th, cw, ch - th); } else { draw3(&mut g, l, p, cx, cy + th, cw, ch - th); }
            hots.push(Hot { pi, kind: if pie(p) { "pie" } else { "3d" }, x: cx, y: cy + th, w: cw, h: ch - th, colors, ..Default::default() });
            continue;
        }
        let q = prep[pi].take().unwrap();
        let (x0, x1, y0, y1) = (cx + q.l, cx + cw - q.r, cy + q.t, cy + ch - q.b);
        if x1 - x0 < 12.0 || y1 - y0 < 12.0 { let t = g.t(); g.text(cx + cw / 2.0, cy + ch / 2.0, "ukuran gambar terlalu kecil", t); hots.push(Hot { pi, kind: "none", colors, ..Default::default() }); continue; }
        g.text((x0 + x1) / 2.0, y0 - fs * 0.6 - if q.ya.e != 0 || q.y2.as_ref().is_some_and(|a| a.e != 0) { fs * 0.95 } else { 0.0 }, &ttl, tx);
        let leg = panel2(&mut g, l, p, pi, &q, &stys[pi], [x0, y0, x1, y1], [cx, cy, cw, ch]);
        if let Some(ins) = &p.inset { inset(&mut g, l, p, &q, &stys[pi], ins, [x0, y0, x1, y1]); }
        hots.push(Hot { pi, kind: "2d", x: x0, y: y0, w: x1 - x0, h: y1 - y0, xa: q.xa, ya: q.ya, y2: q.y2, cats: q.cats, leg, colors });
    }
    (Scene { w, h, p: g.p, font: f.font.clone() }, hots)
}

fn styles(p: &Panel, l: &Look) -> Vec<Sty> {
    let gray = l.name == "gray";
    let mut n = 0;
    p.series.iter().enumerate().map(|(idx, s)| {
        let own = s.color.as_deref().and_then(hex);
        let free = matches!(s.k.as_str(), "hline" | "vline" | "note" | "heat" | "surface" | "pie" | "contour" | "arrows");
        let i = n;
        if own.is_none() && !free { n += 1; }
        let c = own.unwrap_or(if free { l.fg } else { l.pal[i % l.pal.len()] });
        let auto = gray && !free;
        // Mode abu-abu: seri dibedakan pola garis, penanda, dan arsir, bukan warna saja
        Sty { c, idx, dash: s.dash.clone().unwrap_or(if auto && s.k == "line" { DASHES[i % 4].into() } else { "-".into() }),
            marker: s.marker.clone().unwrap_or(match s.k.as_str() { "points" => if gray { MARKS[i % 6].into() } else { "o".into() }, "stems" => "o".into(), "errors" => "o".into(), _ => String::new() }),
            hatch: s.hatch.clone().unwrap_or(if auto && s.k == "bars" { HATCH[i % 6].into() } else { String::new() }) }
    }).collect()
}

/// Letak x sebuah seri; kategori diterjemahkan ke urutan bersama satu panel.
fn xs(s: &Series, cats: &Option<Vec<String>>) -> Vec<f64> {
    match (&s.cats, cats) { (Some(c), Some(all)) => c.iter().map(|v| all.iter().position(|q| q == v).map_or(f64::NAN, |i| i as f64)).collect(), _ => s.x.clone() }
}
fn vis(p: &Panel) -> impl Iterator<Item = &Series> { p.series.iter().filter(|s| s.show) }

struct Range { x: Vec<f64>, y: Vec<f64>, y2: Vec<f64>, cats: Option<Vec<String>>, bstep: f64 }
fn ranges(p: &Panel) -> Range {
    let mut cats: Option<Vec<String>> = vis(p).find(|s| !s.groups.is_empty()).map(|s| s.names.clone());
    if cats.is_none() && vis(p).any(|s| s.cats.is_some()) { let mut c: Vec<String> = vec![]; for s in vis(p) { for v in s.cats.iter().flatten() { if !c.contains(v) { c.push(v.clone()); } } } cats = Some(c); }
    let mut bx: Vec<f64> = vis(p).filter(|s| s.k == "bars").flat_map(|s| xs(s, &cats)).filter(|v| v.is_finite()).collect();
    bx.sort_by(f64::total_cmp); bx.dedup();
    let bstep = bx.windows(2).map(|w| w[1] - w[0]).fold(f64::INFINITY, f64::min);
    let bstep = if bstep.is_finite() { bstep } else { 1.0 };
    let mut r = Range { x: vec![], y: vec![], y2: vec![], cats, bstep };
    let mut tops: Vec<(f64, f64, f64, bool)> = vec![]; // tumpukan batang: x, positif, negatif, sumbu kanan
    for s in vis(p) {
        let mut y: Vec<f64> = vec![];
        match s.k.as_str() {
            "hline" => y.push(s.at), "vline" => r.x.push(s.at),
            "box" | "violin" => for g in &s.groups { if !g.is_empty() { let d = if s.k == "violin" { 2.0 * bandwidth(g) } else { 0.0 }; y.push(g[0] - d); y.push(g[g.len() - 1] + d); } },
            "heat" | "contour" => for (v, o) in [(&s.x, 0), (&s.y, 1)] { let (a, b) = ext(v); let d = if s.k == "heat" && v.len() > 1 { (b - a) / (v.len() - 1) as f64 / 2.0 } else { 0.0 }; if o == 0 { r.x.extend([a - d, b + d]); } else { y.extend([a - d, b + d]); } },
            "bars" if s.stacked => { for (x, v) in xs(s, &r.cats).into_iter().zip(&s.y) { r.x.extend([x - r.bstep / 2.0, x + r.bstep / 2.0]); if !v.is_finite() { continue; } let t = match tops.iter_mut().find(|t| t.0 == x && t.3 == s.right) { Some(t) => t, None => { tops.push((x, 0.0, 0.0, s.right)); tops.last_mut().unwrap() } }; if *v >= 0.0 { t.1 += v } else { t.2 += v } } }
            _ => {
                let e = match s.k.as_str() { "bars" => r.bstep / 2.0, "hist" => s.bw / 2.0, _ => 0.0 };
                let (a, b) = ext(&xs(s, &r.cats));
                if a.is_finite() { let e = if p.x.log { 0.0 } else { e }; r.x.extend([a - e, b + e]); if p.x.log { r.x.extend(xs(s, &r.cats).into_iter().filter(|v| *v > 0.0)); } }
                y.extend(&s.y); y.extend(&s.y0);
                match s.k.as_str() { "band" => y.extend(&s.e), "errors" => for (v, e) in s.y.iter().zip(&s.e) { y.extend([v - e, v + e]); }, _ => {} }
                if let Some(t) = s.to { r.x.push(t[0]); y.push(t[1]); }
            }
        }
        if s.right { r.y2.extend(y) } else { r.y.extend(y) }
    }
    for t in tops { let y = if t.3 { &mut r.y2 } else { &mut r.y }; y.extend([t.1, t.2]); }
    r
}

#[allow(clippy::too_many_arguments)]
fn prepare(g: &Draw, f: &Figure, l: &Look, p: &Panel, k: usize, cw: f64, ch: f64, th: f64, share: &dyn Fn(char, &Panel, &Panel) -> bool) -> Prep {
    let fs = g.fs;
    let mut r = ranges(p);
    let img = vis(p).any(|s| s.k == "heat" || s.k == "contour");
    let line = p.series.iter().any(|s| s.show) && vis(p).all(|s| ["line", "steps", "hline", "area", "note", "vline", "band"].contains(&s.k.as_str()));
    let (mut hide_x, mut hide_y) = (false, false);
    let (mut px, mut py) = (p.x.clone(), p.y.clone());
    for (j, q) in f.panels.iter().enumerate() {
        if j == k { continue; }
        if share('x', p, q) { let o = ranges(q); r.x.extend(o.x); px.min = px.min.or(q.x.min); px.max = px.max.or(q.x.max); if q.i > p.i { hide_x = true; } }
        if share('y', p, q) { let o = ranges(q); r.y.extend(o.y); py.min = py.min.or(q.y.min); py.max = py.max.or(q.y.max); if q.i < p.i { hide_y = true; } }
    }
    let zero = |right: bool| vis(p).any(|s| s.right == right && matches!(s.k.as_str(), "bars" | "hist" | "stems"));
    let nx = ((cw - 30.0) / (fs * 5.2)).clamp(2.0, 9.0);
    let ny = ((ch - 30.0) / (fs * 2.6)).clamp(2.0, 7.0);
    let xa = axis(&px, &r.x, r.cats.as_deref(), false, img || line || f.share.contains('x') && p.x.log, nx);
    let ya = axis(&py, &r.y, None, zero(false), img, ny);
    let y2 = if vis(p).any(|s| s.right) { Some(axis(&p.y2, &r.y2, None, zero(true), false, ny)) } else { None };
    let (tk, tky) = (p.x.size.unwrap_or(fs * 0.92), p.y.size.unwrap_or(fs * 0.92));
    let out = if l.tick_in { 0.0 } else { 2.6 };
    let yw = if hide_y { 0.0 } else { ya.text.iter().map(|s| g.w(s, tky)).fold(0.0, f64::max) };
    let y2w = y2.as_ref().map_or(0.0, |a| a.text.iter().map(|s| g.w(s, tky)).fold(0.0, f64::max));
    let cbar = p.series.iter().position(|s| s.show && s.bar && (!s.z.is_empty() || !s.c.is_empty()));
    let last = if r.cats.is_some() || hide_x { 0.0 } else { xa.text.last().map_or(0.0, |s| g.w(s, tk)) * 0.5 };
    // Label sumbu X terakhir hanya menonjol bila tanda sumbunya dekat tepi kanan
    let near = xa.ticks.last().map_or(0.0, |t| { let m = Map::new(&xa, 0.0, 1.0); m.at(*t) });
    let lft = 4.0 + if p.y.label.is_empty() || hide_y { 0.0 } else { fs * 1.4 } + yw + 3.0 + out;
    let rgt = 5.0 + if cbar.is_some() { let s = &p.series[cbar.unwrap()]; let a = cb_axis(s); a.text.iter().map(|t| g.w(t, tky * 0.92)).fold(0.0, f64::max) + 17.0 } else if y2.is_some() { y2w + 3.0 + out + if p.y2.label.is_empty() { 0.0 } else { fs * 1.4 } } else { (last - (1.0 - near) * (cw - lft - 5.0)).max(2.0) };
    let t = th + if ya.e != 0 || y2.as_ref().is_some_and(|a| a.e != 0) { fs * 0.95 } else { 0.0 };
    let b = 3.0 + if hide_x { fs * 0.4 } else { (if p.x.label.is_empty() { 0.0 } else { fs * 1.4 }) + tk * 1.3 + out + if xa.e != 0 && p.x.label.is_empty() { tk } else { 0.0 } };
    Prep { xa, ya, y2, cats: r.cats, l: lft, r: rgt, t, b, img, bstep: r.bstep, cbar, hide_x, hide_y, yw, y2w }
}
fn cb_axis(s: &Series) -> Ax { let (a, b) = if s.z.is_empty() { ext(&s.c) } else { zr(s) }; axis(&Axis::default(), &[a, b], None, false, true, 5.0) }
fn zr(s: &Series) -> (f64, f64) { s.z.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |m, r| { let e = ext(r); (m.0.min(e.0), m.1.max(e.1)) }) }
fn levels(s: &Series) -> Vec<f64> {
    if let Some(v) = &s.levels { let mut v = v.clone(); v.sort_by(f64::total_cmp); return v; }
    let (a, b) = zr(s);
    if !(b > a) { return vec![]; }
    let n = s.nlev.unwrap_or(8.0).clamp(1.0, 60.0);
    let v: Vec<f64> = nice(a, b, n).0.into_iter().filter(|v| *v > a && *v < b).collect();
    if v.is_empty() { vec![(a + b) / 2.0] } else { v }
}

#[allow(clippy::too_many_arguments)]
fn panel2(g: &mut Draw, l: &Look, p: &Panel, pi: usize, q: &Prep, st: &[Sty], [x0, y0, x1, y1]: [f64; 4], [cx, _, cw, _]: [f64; 4]) -> Option<[f64; 4]> {
    let fs = g.fs;
    let (mx, my) = (Map::new(&q.xa, x0, x1), Map::new(&q.ya, y1, y0));
    let my2 = q.y2.as_ref().map(|a| Map::new(a, y1, y0));
    let gc = p.grid.color.as_deref().and_then(hex).unwrap_or(l.grid);
    let (gon, gw) = (p.grid.on.unwrap_or(l.grid_on), p.grid.width.unwrap_or(0.5));
    let fc = p.frame.color.as_deref().and_then(hex).unwrap_or(l.fg);
    let fw = p.frame.width.unwrap_or(0.7);
    let fr = p.frame.style.clone().unwrap_or(l.frame.into());
    g.fill(rect(x0, y0, x1 - x0, y1 - y0), l.ax, 1.0);
    let grid = |g: &mut Draw| {
        let ln = |xt: &[f64], yt: &[f64]| { let mut d = vec![]; if !q.xa.cat { for t in xt { d.extend(seg(mx.at(*t), y0, mx.at(*t), y1)); } } for t in yt { d.extend(seg(x0, my.at(*t), x1, my.at(*t))); } d };
        if gon && p.grid.minor { g.line(ln(&q.xa.minor, &q.ya.minor), gc, gw * 0.5, vec![], 0.7); }
        if gon { g.line(ln(&q.xa.ticks, &q.ya.ticks), gc, gw, dash(p.grid.dash.as_deref().unwrap_or("-")), 1.0); }
    };
    if !q.img { grid(g); }
    g.p.push(Prim::Clip { x: x0, y: y0, w: x1 - x0, h: y1 - y0 });
    series(g, l, p, pi, q, st, mx, my, my2, [x0, y0, x1, y1]);
    g.p.push(Prim::EndClip);
    if q.img && p.grid.on == Some(true) { grid(g); }
    // --- bingkai dan tanda sumbu ---
    let two = q.y2.is_some();
    match fr.as_str() { "box" => g.line(rect(x0, y0, x1 - x0, y1 - y0), fc, fw, vec![], 1.0), "axes" => { let mut d = poly([(x0, y0), (x0, y1), (x1, y1)], false); if two { d.push(Seg::L(x1, y0)); } g.line(d, fc, fw, vec![], 1.0); } _ => {} }
    let tl = 2.6;
    let s = if l.tick_in { -1.0 } else { 1.0 };
    let both = fr == "box" && l.tick_in;
    let ticks = |xt: &[f64], yt: &[f64], rt: &[f64], n: f64| {
        let mut d = vec![];
        if !q.xa.cat { for t in xt { let u = mx.at(*t); if u >= x0 - 0.01 && u <= x1 + 0.01 { d.extend(seg(u, y1, u, y1 + s * n)); if both { d.extend(seg(u, y0, u, y0 + n)); } } } }
        for t in yt { let v = my.at(*t); if v >= y0 - 0.01 && v <= y1 + 0.01 { d.extend(seg(x0, v, x0 - s * n, v)); if both && !two { d.extend(seg(x1, v, x1 - n, v)); } } }
        if let Some(m) = my2 { for t in rt { let v = m.at(*t); if v >= y0 - 0.01 && v <= y1 + 0.01 { d.extend(seg(x1, v, x1 + s * n, v)); } } }
        d
    };
    let e: Vec<f64> = vec![];
    if fr != "none" {
        g.line(ticks(&q.xa.ticks, &q.ya.ticks, q.y2.as_ref().map_or(&e, |a| &a.ticks), tl), fc, fw, vec![], 1.0);
        let mn = |a: &Ax| if l.tick_in || a.log { a.minor.clone() } else { vec![] };
        g.line(ticks(&mn(&q.xa), &mn(&q.ya), &q.y2.as_ref().map_or(vec![], mn), tl * 0.55), fc, fw * 0.7, vec![], 1.0);
    }
    let out = if l.tick_in { 0.0 } else { tl };
    let (tk, tky) = (p.x.size.unwrap_or(fs * 0.92), p.y.size.unwrap_or(fs * 0.92));
    let yo = y1 + 2.0 + out;
    if !q.hide_x {
        let mut last = f64::NEG_INFINITY;
        for (t, s) in q.xa.ticks.iter().zip(&q.xa.text) { let u = mx.at(*t); let w = g.w(s, tk); if u - w / 2.0 < last + 2.0 { continue; } last = u + w / 2.0; let o = Tx { size: tk, ..g.t() }; g.text(u, yo + tk * 0.95, s, o); }
        if q.xa.e != 0 { let o = Tx { size: tk, a: Anchor::End, ..g.t() }; g.text(x1, yo + tk * 0.95 + if p.x.label.is_empty() { tk } else { fs * 1.25 }, &format!("×{}", pow10(q.xa.e)), o); }
        let o = Tx { id: format!("panels.{pi}.x.label"), ..g.t() };
        g.text((x0 + x1) / 2.0, yo + tk * 1.05 + fs * 1.15, &p.x.label, o);
    }
    // Sumbu ganda: warna label mengikuti satu-satunya seri di sisinya
    let side = |right: bool| -> Rgb { let v: Vec<&Sty> = st.iter().filter(|s| { let q = &p.series[s.idx]; q.show && q.right == right && !matches!(q.k.as_str(), "hline" | "vline" | "note") }).collect(); if two && v.len() == 1 && l.name != "gray" { v[0].c } else { l.fg } };
    if !q.hide_y {
        let c = side(false);
        for (t, s) in q.ya.ticks.iter().zip(&q.ya.text) { let o = Tx { size: tky, a: Anchor::End, c, ..g.t() }; g.text(x0 - 3.0 - out, my.at(*t) + tky * 0.35, s, o); }
        let o = Tx { rot: -90.0, c, id: format!("panels.{pi}.y.label"), ..g.t() };
        g.text(x0 - 3.0 - out - q.yw - fs * 0.55, (y0 + y1) / 2.0, &p.y.label, o);
    }
    if q.ya.e != 0 { let o = Tx { size: tky, a: Anchor::Start, ..g.t() }; g.text(x0, y0 - 2.5, &format!("×{}", pow10(q.ya.e)), o); }
    if let (Some(a), Some(m)) = (&q.y2, my2) {
        let c = side(true);
        for (t, s) in a.ticks.iter().zip(&a.text) { let o = Tx { size: tky, a: Anchor::Start, c, ..g.t() }; g.text(x1 + 3.0 + out, m.at(*t) + tky * 0.35, s, o); }
        let o = Tx { rot: 90.0, c, id: format!("panels.{pi}.y2.label"), ..g.t() };
        g.text(x1 + 3.0 + out + q.y2w + fs * 0.55, (y0 + y1) / 2.0, &p.y2.label, o);
        if a.e != 0 { let o = Tx { size: tky, a: Anchor::End, ..g.t() }; g.text(x1, y0 - 2.5, &format!("×{}", pow10(a.e)), o); }
    }
    let _ = (cx, cw);
    if let Some(k) = q.cbar {
        let s = &p.series[k];
        let a = cb_axis(s);
        let (x, w, name) = (x1 + 5.0, 6.0, s.map.as_deref().unwrap_or("viridis"));
        let (lo, hi) = if s.z.is_empty() { ext(&s.c) } else { zr(s) };
        let px: Vec<Rgb> = if s.fill && s.k == "contour" { let lv = levels(s); (0..256).map(|i| band_color(name, &lv, lo, hi, hi - (hi - lo) * i as f64 / 255.0)).collect() } else { (0..128).map(|i| cmap(name, 1.0 - i as f64 / 127.0)).collect() };
        g.p.push(Prim::Image { x, y: y0, w, h: y1 - y0, nx: 1, ny: px.len(), px, id: String::new() });
        g.line(rect(x, y0, w, y1 - y0), fc, 0.5, vec![], 1.0);
        if hi > lo {
            let m = Map { log: false, lo, hi, a: y1, b: y0 };
            for (t, s) in a.ticks.iter().zip(&a.text) { let v = m.at(*t); if v < y0 - 0.01 || v > y1 + 0.01 { continue; } g.line(seg(x + w, v, x + w + 1.5, v).to_vec(), fc, 0.5, vec![], 1.0); let o = Tx { size: tky * 0.92, a: Anchor::Start, ..g.t() }; g.text(x + w + 3.0, v + tky * 0.32, s, o); }
            if a.e != 0 { let o = Tx { size: tky * 0.9, a: Anchor::Start, ..g.t() }; g.text(x, y0 - 2.5, &format!("×{}", pow10(a.e)), o); }
        }
    }
    legend(g, l, p, pi, q, st, mx, my, my2, [x0, y0, x1, y1], fc)
}
fn band_color(name: &str, lv: &[f64], lo: f64, hi: f64, v: f64) -> Rgb {
    let k = lv.iter().filter(|l| **l <= v).count();
    let a = if k == 0 { lo } else { lv[k - 1] };
    let b = if k == lv.len() { hi } else { lv[k] };
    cmap(name, ((a + b) / 2.0 - lo) / (hi - lo))
}

#[allow(clippy::too_many_arguments)]
fn series(g: &mut Draw, l: &Look, p: &Panel, pi: usize, q: &Prep, st: &[Sty], mx: Map, my0: Map, my2: Option<Map>, [x0, y0, x1, y1]: [f64; 4]) {
    let fs = g.fs;
    let groups: Vec<usize> = p.series.iter().enumerate().filter(|(_, s)| s.show && s.k == "bars" && !s.stacked).map(|v| v.0).collect();
    let anys = p.series.iter().any(|s| s.show && s.k == "bars" && s.stacked);
    let nb = groups.len() + anys as usize;
    let mut stack: Vec<(f64, f64, f64)> = vec![];
    for (si, s) in p.series.iter().enumerate() {
        if !s.show { continue; }
        let t = &st[si];
        let (c, w) = (t.c, s.width.unwrap_or(1.1));
        let r = s.msize.unwrap_or((w * 1.6).max(1.5));
        let ds = dash(&t.dash);
        let al = s.alpha.unwrap_or(1.0);
        let (my, yaxis) = if s.right { (my2.unwrap_or(my0), q.y2.as_ref().unwrap_or(&q.ya)) } else { (my0, &q.ya) };
        let base = my.at(if yaxis.log { yaxis.lo } else { 0f64.clamp(yaxis.lo, yaxis.hi) });
        let n0 = g.p.len();
        let sx = xs(s, &q.cats);
        let px: Vec<f64> = sx.iter().map(|v| mx.at(*v)).collect();
        let py: Vec<f64> = if s.z.is_empty() { s.y.iter().map(|v| my.at(*v)).collect() } else { vec![] };
        let pts = || px.iter().copied().zip(py.iter().copied());
        // Titik penanda dijarangkan bila data sangat rapat dan penanda berasal dari garis
        let marks = |g: &mut Draw| {
            if t.marker.is_empty() { return; }
            let every = if matches!(s.k.as_str(), "line" | "steps" | "band") { (px.len() / 25).max(1) } else { 1 };
            let (a, b) = ext(&s.c);
            for (i, (x, y)) in pts().enumerate() { if i % every != 0 { continue; } let c = if s.c.len() == px.len() && s.k == "points" { cmap(s.map.as_deref().unwrap_or("viridis"), if b > a { (s.c[i] - a) / (b - a) } else { 0.5 }) } else { c }; g.mark(&t.marker, x, y, r, c, al, None); }
        };
        match s.k.as_str() {
            "line" => { g.line(thin(poly(pts(), false)), c, w, ds, al); marks(g); }
            "points" => marks(g),
            "steps" => { let mut d = vec![]; for i in 0..px.len() { if i > 0 { d.push((px[i], py[i - 1])); } d.push((px[i], py[i])); } g.line(thin(poly(d, false)), c, w, ds, al); marks(g); }
            "stems" => { let d = pts().filter(|v| v.1.is_finite()).flat_map(|(x, y)| seg(x, base, x, y)).collect(); g.line(d, c, w * 0.8, vec![], al); marks(g); }
            "area" | "band" => {
                let up: Vec<f64> = if s.k == "band" { s.e.iter().map(|v| my.at(*v)).collect() } else { py.clone() };
                let lo: Vec<f64> = s.y0.iter().map(|v| { let v = my.at(*v); if v.is_finite() { v } else { base } }).collect();
                let d = poly(px.iter().copied().zip(up.iter().copied()).chain(px.iter().copied().zip(lo.iter().copied()).rev()), true);
                g.fill(d, c, al);
                if s.k == "band" { g.line(thin(poly(pts(), false)), c, w, ds, 1.0); marks(g); }
            }
            "errors" => { let mut d = vec![]; for i in 0..px.len() { let (a, b) = (my.at(s.y[i] - s.e[i]), my.at(s.y[i] + s.e[i])); let a = if a.is_finite() { a } else { base }; if !b.is_finite() || !px[i].is_finite() { continue; } let x = px[i]; d.extend(seg(x, a, x, b)); d.extend(seg(x - 2.0, a, x + 2.0, a)); d.extend(seg(x - 2.0, b, x + 2.0, b)); } g.line(d, c, w * 0.8, vec![], al); marks(g); }
            "arrows" => {
                // Panah terpanjang kira-kira sejarak titik rata-rata
                let m = s.e.iter().zip(&s.c).map(|(u, v)| u.hypot(*v)).filter(|v| v.is_finite()).fold(0.0, f64::max);
                let len = ((x1 - x0) * (y1 - y0) / px.len().max(1) as f64).sqrt() * 0.95 * s.bw;
                let (mut d, mut hd) = (vec![], vec![]);
                for i in 0..px.len() { let (u, v) = (s.e[i] / m * len, -s.c[i] / m * len); let n = u.hypot(v); if !(n > 0.3) || !px[i].is_finite() || !py[i].is_finite() { continue; } let (a, b) = (px[i] - u / 2.0, py[i] - v / 2.0); let (ex, ey) = (a + u, b + v); let h = (n * 0.35).min(3.2); let (ux, uy) = (u / n, v / n); d.extend(seg(a, b, ex - ux * h * 0.8, ey - uy * h * 0.8)); hd.extend(poly([(ex, ey), (ex - ux * h - uy * h * 0.4, ey - uy * h + ux * h * 0.4), (ex - ux * h + uy * h * 0.4, ey - uy * h - ux * h * 0.4)], true)); }
                g.line(d, c, s.width.unwrap_or(0.6), vec![], al); g.fill(hd, c, al);
            }
            "hist" => { let b = if yaxis.log { my.at(yaxis.lo) } else { base }; let d = sx.iter().zip(&s.y).filter(|v| *v.1 > 0.0).flat_map(|(x, y)| { let (a, e) = (mx.at(x - s.bw / 2.0), mx.at(x + s.bw / 2.0)); rect(a, my.at(*y), e - a, b - my.at(*y)) }).collect(); g.both(d, c, l.ax, 0.4, s.alpha.unwrap_or(0.8)); }
            "bars" => {
                let wd = q.bstep * 0.8 / nb.max(1) as f64;
                let j = if s.stacked { groups.len() } else { groups.iter().position(|g| *g == si).unwrap() };
                let mut rs = vec![];
                for (x, y) in sx.iter().zip(&s.y) {
                    if !y.is_finite() || !x.is_finite() { continue; }
                    let (mut a, mut b) = (0.0, *y);
                    if s.stacked { let k = match stack.iter().position(|t| t.0 == *x) { Some(k) => k, None => { stack.push((*x, 0.0, 0.0)); stack.len() - 1 } }; let t = &mut stack[k]; if *y >= 0.0 { a = t.1; t.1 += y; b = t.1; } else { a = t.2; t.2 += y; b = t.2; } }
                    let lf = x - q.bstep * 0.4 + j as f64 * wd;
                    let (u, v) = (mx.at(lf), mx.at(lf + wd));
                    let (ya, yb) = (if a == 0.0 { base } else { my.at(a) }, my.at(b));
                    rs.push((u, ya.min(yb), v - u, (ya - yb).abs()));
                }
                let d: Vec<Seg> = rs.iter().flat_map(|r| rect(r.0, r.1, r.2, r.3)).collect();
                if t.hatch.is_empty() { g.fill(d.clone(), c, al); if s.stacked { g.line(d, l.ax, 0.4, vec![], 1.0); } }
                else { let bg = if l.name == "gray" { mix([255; 3], c, 0.22) } else { mix(l.ax, c, 0.35) }; g.both(d, bg, c, 0.6, al); for r in rs { g.hatch(&t.hatch, r.0, r.1, r.2, r.3, c); } }
            }
            "box" => for (i, v) in s.groups.iter().enumerate() {
                if v.is_empty() { continue; }
                let i = i as f64;
                let (q1, q2, q3) = (quant(v, 0.25), quant(v, 0.5), quant(v, 0.75));
                let iq = 1.5 * (q3 - q1);
                let lo = *v.iter().find(|x| **x >= q1 - iq).unwrap(); let hi = *v.iter().rev().find(|x| **x <= q3 + iq).unwrap();
                let (a, b, m) = (mx.at(i - 0.28), mx.at(i + 0.28), mx.at(i));
                let cc = if s.color.is_some() { c } else { l.pal[i as usize % l.pal.len()] };
                let mut d = vec![]; for (u, v) in [(lo, q1), (q3, hi)] { d.extend(seg(m, my.at(u), m, my.at(v))); } for u in [lo, hi] { d.extend(seg(mx.at(i - 0.14), my.at(u), mx.at(i + 0.14), my.at(u))); }
                g.line(d, l.fg, 0.7, vec![], 1.0);
                g.fill(rect(a, my.at(q3), b - a, my.at(q1) - my.at(q3)), cc, s.alpha.unwrap_or(0.55));
                g.line(rect(a, my.at(q3), b - a, my.at(q1) - my.at(q3)), l.fg, 0.7, vec![], 1.0);
                g.line(seg(a, my.at(q2), b, my.at(q2)).to_vec(), l.fg, 1.3, vec![], 1.0);
                for x in v.iter().filter(|x| **x < lo || **x > hi) { g.mark("o", m, my.at(*x), 1.2, l.fg, 0.7, Some(l.ax)); }
            },
            "violin" => for (i, v) in s.groups.iter().enumerate() {
                if v.len() < 2 { continue; }
                let h = bandwidth(v); let (a, b) = (v[0] - 2.0 * h, v[v.len() - 1] + 2.0 * h);
                let y: Vec<f64> = (0..=80).map(|j| a + (b - a) * j as f64 / 80.0).collect();
                let d: Vec<f64> = y.iter().map(|y| v.iter().map(|u| (-0.5 * ((y - u) / h).powi(2)).exp()).sum()).collect();
                let m = d.iter().copied().fold(0.0, f64::max); let fi = i as f64;
                let e = |sg: f64| y.iter().zip(&d).map(|(y, d)| (mx.at(fi + sg * 0.4 * d / m), my.at(*y))).collect::<Vec<_>>();
                let cc = if s.color.is_some() { c } else { l.pal[i % l.pal.len()] };
                let shape = poly(e(1.0).into_iter().chain(e(-1.0).into_iter().rev()), true);
                g.fill(shape.clone(), cc, s.alpha.unwrap_or(0.55)); g.line(shape, l.fg, 0.6, vec![], 1.0);
                let (q1, q3) = (my.at(quant(v, 0.25)), my.at(quant(v, 0.75)));
                g.fill(rect(mx.at(fi) - 1.4, q3, 2.8, q1 - q3), l.fg, 0.85);
                g.mark("o", mx.at(fi), my.at(quant(v, 0.5)), 1.3, [255; 3], 1.0, None);
            },
            "heat" => {
                let (lo, hi) = zr(s); let (nx, ny) = (s.x.len(), s.y.len());
                let sp = |v: &[f64]| if v.len() > 1 { (v[v.len() - 1] - v[0]) / (v.len() - 1) as f64 } else { 1.0 };
                let (dx, dy) = (sp(&s.x), sp(&s.y));
                let (a, b, u, d) = (mx.at(s.x[0] - dx / 2.0), mx.at(s.x[nx - 1] + dx / 2.0), my.at(s.y[0] - dy / 2.0), my.at(s.y[ny - 1] + dy / 2.0));
                if [a, b, u, d].iter().all(|v| v.is_finite()) {
                    let name = s.map.as_deref().unwrap_or("viridis");
                    let px = (0..ny).flat_map(|i| (0..nx).map(move |j| (i, j))).map(|(i, j)| cmap(name, if hi > lo { (s.z[if u > d { ny - 1 - i } else { i }][if b > a { j } else { nx - 1 - j }] - lo) / (hi - lo) } else { 0.5 })).collect();
                    g.p.push(Prim::Image { x: a.min(b), y: u.min(d), w: (b - a).abs(), h: (u - d).abs(), nx, ny, px, id: String::new() });
                }
            }
            "contour" => {
                let (lo, hi) = zr(s); let lv = levels(s); let name = s.map.as_deref().unwrap_or("viridis");
                if s.fill && hi > lo {
                    let mut e = vec![lo - 1.0]; e.extend(&lv); e.push(hi + 1.0);
                    for k in 0..e.len() - 1 {
                        let mut d = vec![];
                        for i in 0..s.y.len() - 1 { for j in 0..s.x.len() - 1 {
                            let c = [(s.x[j], s.y[i], s.z[i][j]), (s.x[j + 1], s.y[i], s.z[i][j + 1]), (s.x[j + 1], s.y[i + 1], s.z[i + 1][j + 1]), (s.x[j], s.y[i + 1], s.z[i + 1][j])];
                            if c.iter().any(|v| !v.2.is_finite()) { continue; }
                            // Lapisan bawah menutupi penuh sehingga tidak ada celah antarpita
                            let q = if k == 0 { c.to_vec() } else { cut(&c, e[k], true) };
                            if q.len() > 2 { d.extend(poly(q.iter().map(|v| (mx.at(v.0), my.at(v.1))), true)); }
                        } }
                        if d.is_empty() { continue; }
                        let c = band_color(name, &lv, lo, hi, if k == 0 { lo } else { e[k] });
                        g.both(d, c, c, 0.25, 1.0);
                    }
                }
                for v in &lv {
                    let d: Vec<Seg> = chain(march(s, *v)).into_iter().flat_map(|l| poly(l.into_iter().map(|p| (mx.at(p.0), my.at(p.1))), false)).collect();
                    let c = if s.color.is_some() { c } else if s.fill { mix(l.fg, [255; 3], 0.15) } else { cmap(name, (v - lo) / (hi - lo)) };
                    if !d.is_empty() { g.line(d, c, s.width.unwrap_or(if s.fill { 0.35 } else { 0.8 }), ds.clone(), al); }
                }
            }
            "hline" => g.line(seg(x0, my.at(s.at), x1, my.at(s.at)).to_vec(), c, s.width.unwrap_or(0.8), ds, al),
            "vline" => g.line(seg(mx.at(s.at), y0, mx.at(s.at), y1).to_vec(), c, s.width.unwrap_or(0.8), ds, al),
            "note" => if let (Some(&x), Some(&y)) = (px.first(), py.first()) {
                let z = s.msize.unwrap_or(fs * 0.92);
                if let Some(t) = s.to {
                    let (ex, ey) = (mx.at(t[0]), my.at(t[1])); let wd = g.w(&s.text, z);
                    let (sx, sy) = (ex.clamp(x, x + wd), if ey > y { y + z * 0.3 } else { y - z * 0.85 });
                    let n = (ex - sx).hypot(ey - sy);
                    if n > 3.0 { let (ux, uy) = ((ex - sx) / n, (ey - sy) / n); g.line(seg(sx, sy, ex - ux * 2.5, ey - uy * 2.5).to_vec(), c, 0.6, vec![], 1.0); let h = 3.4; g.fill(poly([(ex, ey), (ex - ux * h - uy * 1.2, ey - uy * h + ux * 1.2), (ex - ux * h + uy * 1.2, ey - uy * h - ux * 1.2)], true), c, 1.0); }
                }
                let o = Tx { size: z, a: Anchor::Start, c, ..g.t() }; g.text(x, y, &s.text, o);
            },
            _ => {}
        }
        let id0 = format!("s{pi}.{si}");
        for q in &mut g.p[n0..] { match q { Prim::Path { id, .. } | Prim::Text { id, .. } | Prim::Image { id, .. } => *id = id0.clone(), _ => {} } }
    }
}

#[allow(clippy::too_many_arguments)]
fn legend(g: &mut Draw, l: &Look, p: &Panel, pi: usize, q: &Prep, st: &[Sty], mx: Map, my: Map, my2: Option<Map>, [x0, y0, x1, y1]: [f64; 4], fc: Rgb) -> Option<[f64; 4]> {
    let v: Vec<(&Series, &Sty)> = p.series.iter().zip(st).filter(|(s, _)| s.show && !s.label.is_empty() && !["heat", "contour", "note", "surface"].contains(&s.k.as_str())).collect();
    let lg = &p.legend;
    if !lg.show || v.is_empty() { return None; }
    let z = lg.size.unwrap_or(g.fs * 0.9);
    let (sw, rh) = (z * 2.3, z * 1.32);
    let nc = (lg.cols.unwrap_or(1.0) as usize).clamp(1, v.len());
    let nr = v.len().div_ceil(nc);
    // Tiap kolom selebar isinya sendiri
    let cwid: Vec<f64> = (0..nc).map(|c| sw + 4.0 + v.iter().skip(c * nr).take(nr).map(|s| g.w(&s.0.label, z)).fold(0.0, f64::max) + if c + 1 < nc { 9.0 } else { 0.0 }).collect();
    let (lw, lh) = (cwid.iter().sum::<f64>() + 8.0, rh * nr as f64 + 5.0);
    let m = 4.5;
    let (xm, ym) = ((x0 + x1 - lw) / 2.0, (y0 + y1 - lh) / 2.0);
    let spots = [("top right", x1 - lw - m, y0 + m), ("top left", x0 + m, y0 + m), ("bottom right", x1 - lw - m, y1 - lh - m), ("bottom left", x0 + m, y1 - lh - m), ("top", xm, y0 + m), ("bottom", xm, y1 - lh - m), ("left", x0 + m, ym), ("right", x1 - lw - m, ym)];
    let at = if let Some(a) = lg.pos.as_array().filter(|a| a.len() == 2) { (x0 + a[0].as_f64().unwrap_or(0.0) * (x1 - x0), y0 + a[1].as_f64().unwrap_or(0.0) * (y1 - y0)) }
        else if let Some(s) = spots.iter().find(|s| lg.pos.as_str() == Some(s.0)) { (s.1, s.2) }
        else {
            // Tempat dengan tumpang tindih data paling sedikit
            let mut best = (f64::INFINITY, (spots[0].1, spots[0].2));
            for s in &spots {
                let (a, b) = (s.1 - 2.0, s.2 - 2.0);
                let (c, d) = (a + lw + 4.0, b + lh + 4.0);
                let mut n = 0.0;
                for q0 in vis(p) {
                    if !q0.z.is_empty() || q0.x.is_empty() { continue; }
                    let m2 = if q0.right { my2.unwrap_or(my) } else { my };
                    let e = xs(q0, &q.cats);
                    let pt = |i: usize| (mx.at(e[i]), m2.at(q0.y[i]));
                    let full = matches!(q0.k.as_str(), "bars" | "hist" | "area");
                    let seg = matches!(q0.k.as_str(), "line" | "steps" | "band");
                    let k = 1.0 / e.len().max(1) as f64;
                    for i in 0..e.len() {
                        let (u, v) = pt(i);
                        let half = if q0.k == "bars" { (mx.at(e[i] + q.bstep * 0.4) - u).abs() } else { 0.0 };
                        if u + half > a && u - half < c && v < d && (full || v > b) { n += k; }
                        // ruas panjang antar titik yang jarang
                        if seg && i + 1 < e.len() && e.len() < 200 { let w = pt(i + 1); for t in 1..6 { let t = t as f64 / 6.0; let (uu, vv) = (u + (w.0 - u) * t, v + (w.1 - v) * t); if uu > a && uu < c && vv > b && vv < d { n += k * 0.2; } } }
                    }
                }
                if n < best.0 - 1e-9 { best = (n, (s.1, s.2)); }
            }
            best.1
        };
    let n0 = g.p.len();
    if lg.frame { g.fill(rect(at.0, at.1, lw, lh), l.ax, 0.9); g.line(rect(at.0, at.1, lw, lh), mix(fc, l.ax, 0.45), 0.45, vec![], 1.0); }
    for (i, (s, t)) in v.iter().enumerate() {
        let a = at.0 + 4.0 + cwid[..i / nr].iter().sum::<f64>();
        let b = at.1 + 2.5 + (i % nr) as f64 * rh + rh / 2.0;
        let w = s.width.unwrap_or(1.1);
        match s.k.as_str() {
            "bars" | "hist" | "area" | "box" | "violin" => {
                let (y, h) = (b - z * 0.32, z * 0.64);
                if t.hatch.is_empty() { g.fill(rect(a, y, sw, h), t.c, s.alpha.unwrap_or(match s.k.as_str() { "area" => 0.3, "hist" => 0.8, _ => 1.0 })); }
                else { let bg = if l.name == "gray" { mix([255; 3], t.c, 0.22) } else { mix(l.ax, t.c, 0.35) }; g.both(rect(a, y, sw, h), bg, t.c, 0.6, 1.0); g.hatch(&t.hatch, a, y, sw, h, t.c); }
            }
            k => {
                if k == "band" { g.fill(rect(a, b - z * 0.32, sw, z * 0.64), t.c, s.alpha.unwrap_or(0.22)); }
                if k == "errors" { g.line([seg(a + sw / 2.0, b - z * 0.42, a + sw / 2.0, b + z * 0.42), seg(a + sw / 2.0 - 1.6, b - z * 0.42, a + sw / 2.0 + 1.6, b - z * 0.42), seg(a + sw / 2.0 - 1.6, b + z * 0.42, a + sw / 2.0 + 1.6, b + z * 0.42)].concat(), t.c, w * 0.8, vec![], 1.0); }
                if !matches!(k, "points" | "errors") { g.line(seg(a, b, a + sw, b).to_vec(), t.c, w, dash(&t.dash), 1.0); }
                if !t.marker.is_empty() { let c = if s.c.is_empty() || k != "points" { t.c } else { cmap(s.map.as_deref().unwrap_or("viridis"), 0.4) }; g.mark(&t.marker, a + sw / 2.0, b, s.msize.unwrap_or((w * 1.6).max(1.5)).min(z * 0.4), c, 1.0, None); }
            }
        }
        let o = Tx { size: z, a: Anchor::Start, ..g.t() };
        g.text(a + sw + 4.0, b + z * 0.34, &s.label, o);
    }
    let id0 = format!("legend{pi}");
    for q in &mut g.p[n0..] { match q { Prim::Path { id, .. } | Prim::Text { id, .. } | Prim::Image { id, .. } => *id = id0.clone(), _ => {} } }
    Some([at.0, at.1, lw, lh])
}

/// Gambar sisipan yang memperbesar sebagian panel.
fn inset(g: &mut Draw, l: &Look, p: &Panel, q: &Prep, st: &[Sty], s: &crate::model::Inset, [x0, y0, x1, y1]: [f64; 4]) {
    let (mx, my) = (Map::new(&q.xa, x0, x1), Map::new(&q.ya, y1, y0));
    let tk = g.fs * 0.78;
    // Rentang y otomatis dari data di dalam rentang x
    let mut ys = vec![];
    for v in vis(p) { if v.right || !v.z.is_empty() || v.x.is_empty() { continue; } for (x, y) in xs(v, &q.cats).iter().zip(&v.y) { if *x >= s.x0 && *x <= s.x1 { ys.push(*y); } } }
    let (a, b) = if ys.is_empty() { (q.ya.lo, q.ya.hi) } else { ext(&ys) };
    let d = (b - a).max(1e-12) * 0.1;
    let ax = Axis { min: Some(s.x0), max: Some(s.x1), log: q.xa.log, ..Default::default() };
    let ay = Axis { min: Some(s.y0.unwrap_or(a - d)), max: Some(s.y1.unwrap_or(b + d)), log: q.ya.log, ..Default::default() };
    let (w, h) = ((x1 - x0) * s.w, (y1 - y0) * s.h);
    let xa = axis(&ax, &[], None, false, true, (w / (tk * 5.0)).clamp(1.0, 5.0));
    let ya = axis(&ay, &[], None, false, true, (h / (tk * 2.4)).clamp(1.0, 5.0));
    let yw = ya.text.iter().map(|t| g.w(t, tk)).fold(0.0, f64::max) + 4.0;
    let bh = tk * 1.2 + 2.0;
    let m = 5.0;
    let bx = if s.pos.contains("left") { x0 + m + yw } else if s.pos.contains("right") { x1 - m - w } else { (x0 + x1 - w) / 2.0 };
    let by = if s.pos.contains("top") { y0 + m } else if s.pos.contains("bottom") { y1 - m - bh - h } else { (y0 + y1 - h) / 2.0 };
    let gray = mix(l.fg, l.ax, 0.45);
    // Daerah asal dan garis penghubung
    let (rx, ry) = (mx.at(s.x0), my.at(ya.hi).max(y0));
    let (rw, rh) = (mx.at(s.x1) - rx, my.at(ya.lo).min(y1) - ry);
    g.line(rect(rx, ry, rw, rh), gray, 0.55, vec![], 1.0);
    let below = ry > by + h;
    let ln = |x: f64, ix: f64| seg(x, if below { ry } else { ry + rh }, ix, if below { by + h } else { by }).to_vec();
    if below || ry + rh < by { let mut d = ln(rx, bx); d.extend(ln(rx + rw, bx + w)); g.line(d, gray, 0.45, vec![2.0, 1.5], 1.0); }
    g.fill(rect(bx - yw, by - 2.0, w + yw + 2.0, h + bh + 2.0), l.ax, 0.93);
    let sub = Prep { xa, ya, y2: None, cats: q.cats.clone(), l: 0.0, r: 0.0, t: 0.0, b: 0.0, img: false, bstep: q.bstep, cbar: None, hide_x: false, hide_y: false, yw: 0.0, y2w: 0.0 };
    let (ux, uy) = (Map::new(&sub.xa, bx, bx + w), Map::new(&sub.ya, by + h, by));
    let mut pp = p.clone();
    pp.series.iter_mut().for_each(|v| if v.right || v.k == "note" { v.show = false; });
    g.p.push(Prim::Clip { x: bx, y: by, w, h });
    let n0 = g.p.len();
    series(g, l, &pp, 0, &sub, st, ux, uy, None, [bx, by, bx + w, by + h]);
    for q in &mut g.p[n0..] { match q { Prim::Path { id, .. } | Prim::Text { id, .. } | Prim::Image { id, .. } => id.clear(), _ => {} } }
    g.p.push(Prim::EndClip);
    g.line(rect(bx, by, w, h), l.fg, 0.6, vec![], 1.0);
    let mut d = vec![];
    for (t, s) in sub.xa.ticks.iter().zip(&sub.xa.text) { let u = ux.at(*t); d.extend(seg(u, by + h, u, by + h - 1.8)); let o = Tx { size: tk, ..g.t() }; g.text(u, by + h + 1.5 + tk * 0.9, s, o); }
    for (t, s) in sub.ya.ticks.iter().zip(&sub.ya.text) { let v = uy.at(*t); d.extend(seg(bx, v, bx + 1.8, v)); let o = Tx { size: tk, a: Anchor::End, ..g.t() }; g.text(bx - 2.0, v + tk * 0.34, s, o); }
    g.line(d, l.fg, 0.5, vec![], 1.0);
}

/// Batas diagram blok: x0, y0, x1, y1.
pub fn scheme_box(s: &Series) -> Option<[f64; 4]> { let v: Vec<f64> = s.names.iter().find(|q| q.starts_with("B "))?[2..].split(' ').filter_map(|v| v.parse().ok()).collect(); v.try_into().ok() }
/// Diagram blok: kotak, penjumlah, kabel, dan teks dalam satuan tinggi huruf.
fn scheme(g: &mut Draw, s: &Series, st: &[Sty], x: f64, y: f64, w: f64, h: f64) {
    let Some(b) = scheme_box(s) else { return };
    let k = (w / (b[2] - b[0] + 1.6)).min(h / (b[3] - b[1] + 1.2)).min(g.fs * 1.25);
    let (ox, oy) = (x + (w - k * (b[2] + b[0])) / 2.0, y + (h - k * (b[3] + b[1])) / 2.0);
    let (fg, lw) = (g.fg, s.width.unwrap_or(0.9));
    let edge = if s.color.is_some() { st.first().map(|q| q.c).unwrap_or(fg) } else { fg };
    for q in &s.names {
        let (c, r) = q.split_once(' ').unwrap_or((q, ""));
        if c == "T" { let v: Vec<&str> = r.splitn(5, ' ').collect(); if v.len() == 5 { let n = |i: usize| v[i].parse::<f64>().unwrap_or(0.0); let t = Tx { size: k * n(2), a: match v[3] { "start" => Anchor::Start, "end" => Anchor::End, _ => Anchor::Middle }, ..g.t() }; g.text(ox + k * n(0), oy + k * n(1), v[4], t); } continue; }
        let v: Vec<f64> = r.split(' ').filter_map(|v| v.parse().ok()).collect();
        let p: Vec<(f64, f64)> = v.chunks_exact(2).map(|c| (ox + k * c[0], oy + k * c[1])).collect();
        match c {
            "R" if v.len() == 4 => g.line(rect(p[0].0, p[0].1, k * v[2], k * v[3]), edge, lw * 1.2, vec![], 1.0),
            "C" if v.len() == 3 => g.line(poly((0..48).map(|i| { let a = i as f64 / 48.0 * std::f64::consts::TAU; (p[0].0 + k * v[2] * a.cos(), p[0].1 + k * v[2] * a.sin()) }), true), edge, lw * 1.2, vec![], 1.0),
            "D" => g.fill(poly((0..24).map(|i| { let a = i as f64 / 24.0 * std::f64::consts::TAU; (p[0].0 + k * 0.16 * a.cos(), p[0].1 + k * 0.16 * a.sin()) }), true), fg, 1.0),
            "L" => g.line(poly(p, false), fg, lw, vec![], 1.0),
            "A" if p.len() > 1 => {
                let mut p = p;
                let (a, e) = (p[p.len() - 2], p[p.len() - 1]);
                let l = (e.0 - a.0).hypot(e.1 - a.1).max(1e-9);
                let (u, z) = (((e.0 - a.0) / l, (e.1 - a.1) / l), 0.62 * k);
                let m = (e.0 - u.0 * z, e.1 - u.1 * z);
                g.fill(poly([e, (m.0 - u.1 * z * 0.36, m.1 + u.0 * z * 0.36), (m.0 + u.1 * z * 0.36, m.1 - u.0 * z * 0.36)], true), fg, 1.0);
                *p.last_mut().unwrap() = (e.0 - u.0 * z * 0.8, e.1 - u.1 * z * 0.8);
                g.line(poly(p, false), fg, lw, vec![], 1.0);
            }
            _ => {}
        }
    }
}

fn draw_pie(g: &mut Draw, l: &Look, s: &Series, x: f64, y: f64, w: f64, h: f64) {
    let tot: f64 = s.y.iter().sum();
    if !(tot > 0.0) { return; }
    let (r, mx, my) = (w.min(h) * 0.36, x + w / 2.0, y + h / 2.0);
    let mut a = -std::f64::consts::FRAC_PI_2;
    for (i, v) in s.y.iter().enumerate() {
        let b = a + v / tot * std::f64::consts::TAU;
        let n = (((b - a) / 0.04).ceil() as usize).max(2);
        let c = l.pal[i % l.pal.len()];
        let mut p = vec![(mx, my)]; p.extend((0..=n).map(|k| { let t = a + (b - a) * k as f64 / n as f64; (mx + r * t.cos(), my + r * t.sin()) }));
        g.both(poly(p, true), c, l.bg, 0.8, 1.0);
        let t = (a + b) / 2.0;
        let pc = 100.0 * v / tot;
        if pc >= 5.0 { let o = Tx { c: if luma(c) > 0.6 { [0; 3] } else { [255; 3] }, size: g.fs * 0.92, ..g.t() }; g.text(mx + r * 0.66 * t.cos(), my + r * 0.66 * t.sin() + g.fs * 0.32, &format!("{pc:.1}%"), o); }
        let nm = s.names.get(i).cloned().unwrap_or_default();
        let nm = if pc >= 5.0 { nm } else { format!("{nm} ({pc:.1}%)") };
        let o = Tx { a: if t.cos() >= 0.0 { Anchor::Start } else { Anchor::End }, ..g.t() };
        g.text(mx + r * 1.08 * t.cos(), my + r * 1.08 * t.sin() + g.fs * 0.35, &nm, o);
        a = b;
    }
}

fn draw3(g: &mut Draw, l: &Look, p: &Panel, x: f64, y: f64, w: f64, h: f64) {
    let fs = g.fs;
    let ss: Vec<&Series> = vis(p).filter(|s| s.k == "surface").collect();
    let (az, el) = (p.az.to_radians(), p.el.to_radians());
    let all = |f: &dyn Fn(&Series) -> Vec<f64>| ext(&ss.iter().flat_map(|s| f(s)).collect::<Vec<_>>());
    let (xr, yr, mut zr) = (all(&|s| s.x.clone()), all(&|s| s.y.clone()), all(&|s| s.z.concat()));
    if !(zr.1 > zr.0) { zr = (zr.0 - 1.0, zr.0 + 1.0); }
    let ax = |a: &Axis, r: (f64, f64), t: bool| axis(&Axis { log: false, ..a.clone() }, &[r.0, r.1], None, false, t, 4.0);
    let (xa, ya, za) = (ax(&p.x, xr, true), ax(&p.y, yr, true), ax(&p.z, zr, false));
    // Sisakan tempat untuk angka dan label sumbu Z agar tidak menabrak panel sebelah
    let side = za.text.iter().map(|s| g.w(s, fs * 0.88)).fold(0.0, f64::max) + 5.0 + if p.z.label.is_empty() { 0.0 } else { fs * 2.2 };
    let s = ((w - side - fs * 1.5) / 1.42).min(h / 1.55);
    let (ox, oy) = (x + (w + (side - fs * 1.5) * if az.sin() >= 0.0 { -1.0 } else { 1.0 }) / 2.0, y + h * 0.48);
    let nrm = |a: &Ax, v: f64| (v - a.lo) / (a.hi - a.lo) - 0.5;
    let pj = |a: f64, b: f64, c: f64| { let (u, v) = (a * az.cos() - b * az.sin(), a * az.sin() + b * az.cos()); (ox + u * s, oy - (c * 0.75 * el.cos() + v * el.sin()) * s, v * el.cos() - c * el.sin()) };
    let bk = if az.cos() >= 0.0 { 0.5 } else { -0.5 };
    let xb = if az.sin() >= 0.0 { 0.5 } else { -0.5 };
    let gc = if l.grid_on || p.grid.on == Some(true) { l.grid } else { [204; 3] };
    let mut d = vec![];
    let mut ln = |a: (f64, f64, f64), b: (f64, f64, f64)| d.extend(seg(a.0, a.1, b.0, b.1));
    if p.grid.on != Some(false) {
        for t in &xa.ticks { let a = nrm(&xa, *t); ln(pj(a, -0.5, -0.5), pj(a, 0.5, -0.5)); ln(pj(a, bk, -0.5), pj(a, bk, 0.5)); }
        for t in &ya.ticks { let b = nrm(&ya, *t); ln(pj(-0.5, b, -0.5), pj(0.5, b, -0.5)); ln(pj(xb, b, -0.5), pj(xb, b, 0.5)); }
        for t in &za.ticks { let c = nrm(&za, *t); ln(pj(-0.5, bk, c), pj(0.5, bk, c)); ln(pj(xb, -0.5, c), pj(xb, 0.5, c)); }
    }
    g.line(d, gc, 0.4, vec![], 1.0);
    let mut q = vec![];
    for s in &ss {
        let (nx, ny) = (s.x.len(), s.y.len());
        let (sx, sy) = (nx.div_ceil(90).max(1), ny.div_ceil(90).max(1));
        for i in (0..ny.saturating_sub(sy)).step_by(sy) { for j in (0..nx.saturating_sub(sx)).step_by(sx) {
            let c = [(i, j), (i, j + sx), (i + sy, j + sx), (i + sy, j)];
            let z: Vec<f64> = c.iter().map(|v| s.z[v.0][v.1]).collect();
            if z.iter().any(|v| !v.is_finite()) { continue; }
            let v: Vec<_> = c.iter().zip(&z).map(|(c, z)| pj(nrm(&xa, s.x[c.1]), nrm(&ya, s.y[c.0]), nrm(&za, *z))).collect();
            // Pencahayaan lembut dari kemiringan permukaan
            let (gx, gy) = (nrm(&za, (z[1] + z[2]) / 2.0) - nrm(&za, (z[0] + z[3]) / 2.0), nrm(&za, (z[2] + z[3]) / 2.0) - nrm(&za, (z[0] + z[1]) / 2.0));
            let (dx, dy) = ((nrm(&xa, s.x[c[1].1]) - nrm(&xa, s.x[c[0].1])).abs().max(1e-9), (nrm(&ya, s.y[c[2].0]) - nrm(&ya, s.y[c[0].0])).abs().max(1e-9));
            let nl = { let (a, b) = (-gx / dx, -gy / dy); (0.35 * a + 0.35 * b + 1.0) / (1.0 + a * a + b * b).sqrt() / 1.12 };
            let c = cmap(s.map.as_deref().unwrap_or("viridis"), (z.iter().sum::<f64>() / 4.0 - zr.0) / (zr.1 - zr.0));
            let c = if nl < 0.8 { mix(c, [0; 3], (0.8 - nl).min(0.8) * 0.35) } else { mix(c, [255; 3], ((nl - 0.8) * 0.45).clamp(0.0, 0.12)) };
            q.push((v.iter().map(|v| v.2).sum::<f64>(), v, c, *s));
        } }
    }
    q.sort_by(|a, b| b.0.total_cmp(&a.0));
    let dense = q.len() > 2500;
    for (_, v, c, s) in q { let e = s.color.as_deref().and_then(hex).unwrap_or(mix(c, [0; 3], 0.3)); let w = s.width.unwrap_or(if dense { 0.0 } else { 0.18 }); g.both(poly(v.iter().map(|v| (v.0, v.1)), true), c, if w == 0.0 { c } else { e }, if w == 0.0 { 0.25 } else { w }, s.alpha.unwrap_or(1.0)); }
    let zz = (pj(xb, -bk, -0.5), pj(xb, -bk, 0.5));
    let mut d = vec![]; for (a, b) in [(pj(-0.5, -bk, -0.5), pj(0.5, -bk, -0.5)), (pj(-xb, -0.5, -0.5), pj(-xb, 0.5, -0.5)), zz] { d.extend(seg(a.0, a.1, b.0, b.1)); }
    g.line(d, l.fg, 0.6, vec![], 1.0);
    let mid = pj(0.0, 0.0, -0.5);
    let out = |v: (f64, f64, f64), d: f64| { let (a, b) = (v.0 - mid.0, v.1 - mid.1); let n = a.hypot(b).max(1e-9); (v.0 + a / n * d, v.1 + b / n * d) };
    let z = fs * 0.88;
    for (t, s) in xa.ticks.iter().zip(&xa.text) { let u = out(pj(nrm(&xa, *t), -bk, -0.5), z * 1.1); let o = Tx { size: z, ..g.t() }; g.text(u.0, u.1 + z * 0.35, s, o); }
    for (t, s) in ya.ticks.iter().zip(&ya.text) { let u = out(pj(-xb, nrm(&ya, *t), -0.5), z * 1.1); let o = Tx { size: z, ..g.t() }; g.text(u.0, u.1 + z * 0.35, s, o); }
    let left = zz.0 .0 < ox;
    let zw = za.text.iter().map(|s| g.w(s, z)).fold(0.0, f64::max);
    for (t, s) in za.ticks.iter().zip(&za.text) { let u = pj(xb, -bk, nrm(&za, *t)); let o = Tx { size: z, a: if left { Anchor::End } else { Anchor::Start }, ..g.t() }; g.text(u.0 + if left { -4.0 } else { 4.0 }, u.1 + z * 0.35, s, o); }
    let (lx, ly, m) = (out(pj(0.0, -bk, -0.5), z * 3.0), out(pj(-xb, 0.0, -0.5), z * 3.0), pj(xb, -bk, 0.0));
    let o = g.t();
    g.text(lx.0, lx.1 + fs * 0.35, &p.x.label, o.clone());
    g.text(ly.0, ly.1 + fs * 0.35, &p.y.label, o.clone());
    g.text(m.0 + if left { -1.0 } else { 1.0 } * (zw + fs * 1.5), m.1, &p.z.label, Tx { rot: -90.0, ..o });
}
