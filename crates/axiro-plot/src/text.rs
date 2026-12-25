//! Huruf: pengukuran dan garis bentuknya, plus notasi matematika ringan pada label.
//!
//! `x^2`, `x_{i,j}`, `\alpha`, `\bar{x}`, `\hat{x}`, dan `$x$` (huruf latin miring).
//! Teks keluar sebagai bentuk vektor, jadi SVG, PDF, dan PNG terlihat sama di komputer mana pun
//! dan PDF tidak bergantung pada huruf yang harus ditanam.

use crate::scene::Seg;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};
use ttf_parser::{Face, GlyphId, OutlineBuilder};

static SANS: [&[u8]; 3] = [include_bytes!("../fonts/LiberationSans-Regular.ttf"), include_bytes!("../fonts/LiberationSans-Bold.ttf"), include_bytes!("../fonts/LiberationSans-Italic.ttf")];
static SERIF: [&[u8]; 3] = [include_bytes!("../fonts/LiberationSerif-Regular.ttf"), include_bytes!("../fonts/LiberationSerif-Bold.ttf"), include_bytes!("../fonts/LiberationSerif-Italic.ttf")];

type Data = Option<Arc<Vec<u8>>>;
/// Huruf yang terpasang di Windows; bila tidak ada, huruf bawaan yang selebar sama dipakai.
fn system(file: &str) -> Data {
    static C: OnceLock<Mutex<HashMap<String, Data>>> = OnceLock::new();
    let mut c = C.get_or_init(Default::default).lock().unwrap_or_else(|e| e.into_inner());
    c.entry(file.to_string()).or_insert_with(|| {
        let root = std::env::var("WINDIR").unwrap_or_else(|_| "C:\\Windows".into());
        ["", "/usr/share/fonts/truetype/dejavu/"].iter().find_map(|d| {
            let p = if d.is_empty() { format!("{root}\\Fonts\\{file}") } else { format!("{d}{file}") };
            std::fs::read(p).ok()
        }).filter(|b| Face::parse(b, 0).is_ok()).map(Arc::new)
    }).clone()
}
fn files(name: &str) -> Option<[&'static str; 3]> {
    Some(match name.to_ascii_lowercase().as_str() {
        "arial" => ["arial.ttf", "arialbd.ttf", "ariali.ttf"],
        "times new roman" | "times" => ["times.ttf", "timesbd.ttf", "timesi.ttf"],
        "calibri" => ["calibri.ttf", "calibrib.ttf", "calibrii.ttf"],
        "cambria" => ["cambria.ttc", "cambriab.ttf", "cambriai.ttf"],
        "georgia" => ["georgia.ttf", "georgiab.ttf", "georgiai.ttf"],
        _ => return None,
    })
}

/// Satu keluarga huruf siap pakai: tegak, tebal, miring.
pub struct Fonts { pub name: String, sys: [Data; 3], serif: bool, extra: Data }
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Style { Regular = 0, Bold = 1, Italic = 2 }

#[derive(Clone, Debug)]
pub struct Glyph { pub c: char, pub style: Style, pub x: f64, pub y: f64, pub size: f64 }
#[derive(Clone, Debug, Default)]
pub struct Line { pub g: Vec<Glyph>, pub width: f64, /** garis atas (\bar): x0, x1, y, tebal */ pub bars: Vec<(f64, f64, f64, f64)> }

struct Pen<'a> { o: &'a mut Vec<Seg>, k: f64, x: f64, y: f64, last: (f64, f64), flip: Option<f64> }
impl Pen<'_> { fn p(&self, x: f32, y: f32) -> (f64, f64) { let y = match self.flip { Some(h) => h - y as f64, None => y as f64 }; (self.x + x as f64 * self.k, self.y - y * self.k) } }
impl OutlineBuilder for Pen<'_> {
    fn move_to(&mut self, x: f32, y: f32) { let p = self.p(x, y); self.last = p; self.o.push(Seg::M(p.0, p.1)); }
    fn line_to(&mut self, x: f32, y: f32) { let p = self.p(x, y); self.last = p; self.o.push(Seg::L(p.0, p.1)); }
    fn quad_to(&mut self, x1: f32, y1: f32, x: f32, y: f32) {
        let (q, p, l) = (self.p(x1, y1), self.p(x, y), self.last);
        self.o.push(Seg::C(l.0 + (q.0 - l.0) * 2.0 / 3.0, l.1 + (q.1 - l.1) * 2.0 / 3.0, p.0 + (q.0 - p.0) * 2.0 / 3.0, p.1 + (q.1 - p.1) * 2.0 / 3.0, p.0, p.1));
        self.last = p;
    }
    fn curve_to(&mut self, a: f32, b: f32, c: f32, d: f32, x: f32, y: f32) { let (u, v, p) = (self.p(a, b), self.p(c, d), self.p(x, y)); self.o.push(Seg::C(u.0, u.1, v.0, v.1, p.0, p.1)); self.last = p; }
    fn close(&mut self) { self.o.push(Seg::Z); }
}

impl Fonts {
    pub fn new(name: &str) -> Fonts {
        let l = name.to_ascii_lowercase();
        let serif = ["times", "serif", "roman", "georgia", "cambria"].iter().any(|k| l.contains(k)) && !l.contains("sans");
        let sys = match files(name) { Some(f) => [system(f[0]), system(f[1]), system(f[2])], None => [None, None, None] };
        let sys = if sys.iter().all(|s| s.is_some()) { sys } else { [None, None, None] };
        Fonts { name: name.to_string(), sys, serif, extra: system("seguisym.ttf").or_else(|| system("DejaVuSans.ttf")) }
    }
    fn faces(&self, st: Style) -> [Option<Face<'_>>; 3] {
        let k = st as usize;
        [self.sys[k].as_ref().and_then(|b| Face::parse(b, 0).ok()), Face::parse(if self.serif { SERIF[k] } else { SANS[k] }, 0).ok(), self.extra.as_ref().and_then(|b| Face::parse(b, 0).ok())]
    }
    fn find<'a, 'b>(f: &'a [Option<Face<'b>>; 3], c: char) -> Option<(&'a Face<'b>, GlyphId)> { f.iter().flatten().find_map(|f| f.glyph_index(c).map(|g| (f, g))) }

    /// Tata satu baris label. Titik asal di garis dasar kiri.
    pub fn line(&self, s: &str, size: f64, bold: bool) -> Line {
        let faces = [self.faces(Style::Regular), self.faces(Style::Bold), self.faces(Style::Italic)];
        let adv = |c: char, st: Style, sz: f64| -> f64 {
            let q = if c == '∇' { 'Δ' } else { c };
            Self::find(&faces[st as usize], q).map(|(f, g)| f.glyph_hor_advance(g).unwrap_or(0) as f64 * sz / f.units_per_em() as f64).unwrap_or(sz * 0.5)
        };
        let kern = |a: char, b: char, st: Style, sz: f64| -> f64 {
            let Some((f, g)) = Self::find(&faces[st as usize], a) else { return 0.0 };
            let Some(h) = f.glyph_index(b) else { return 0.0 };
            f.tables().kern.map(|k| k.subtables.into_iter().filter(|t| t.horizontal && !t.variable).find_map(|t| t.glyphs_kerning(g, h)).unwrap_or(0)).unwrap_or(0) as f64 * sz / f.units_per_em() as f64
        };
        let mut out = Line::default();
        let mut x = 0.0;
        let t = parse(s);
        place(&t, 0.0, size, if bold { Style::Bold } else { Style::Regular }, &adv, &kern, &mut x, &mut out);
        out.width = x;
        out
    }
    pub fn width(&self, s: &str, size: f64, bold: bool) -> f64 { self.line(s, size, bold).width }

    /// Bentuk vektor sebuah baris pada titik (x, y).
    pub fn outline(&self, l: &Line, x: f64, y: f64) -> Vec<Seg> {
        let faces = [self.faces(Style::Regular), self.faces(Style::Bold), self.faces(Style::Italic)];
        let mut o = vec![];
        for g in &l.g {
            let nab = g.c == '∇';
            if let Some((f, id)) = Self::find(&faces[g.style as usize], if nab { 'Δ' } else { g.c }) {
                let flip = if nab { f.glyph_bounding_box(id).map(|b| (b.y_min + b.y_max) as f64) } else { None };
                f.outline_glyph(id, &mut Pen { k: g.size / f.units_per_em() as f64, x: x + g.x, y: y + g.y, last: (0.0, 0.0), flip, o: &mut o });
            }
        }
        for &(a, b, h, w) in &l.bars { o.extend([Seg::M(x + a, y + h), Seg::L(x + b, y + h), Seg::L(x + b, y + h + w), Seg::L(x + a, y + h + w), Seg::Z]); }
        o
    }
    /// Nama keluarga CSS untuk SVG dengan teks yang dapat disunting.
    pub fn css(&self) -> String { format!("{}, {}", self.name.replace(['"', '<', '&'], ""), if self.serif { "Liberation Serif, Times New Roman, serif" } else { "Liberation Sans, Arial, sans-serif" }) }
}

#[derive(Clone, Debug, PartialEq)]
enum T { Ch(char, bool), Sup(Vec<T>), Sub(Vec<T>), Acc(char, Vec<T>) }

const GREEK: &[(&str, char)] = &[
    ("alpha", 'α'), ("beta", 'β'), ("gamma", 'γ'), ("delta", 'δ'), ("epsilon", 'ε'), ("varepsilon", 'ε'), ("zeta", 'ζ'), ("eta", 'η'), ("theta", 'θ'), ("iota", 'ι'), ("kappa", 'κ'), ("lambda", 'λ'), ("mu", 'μ'), ("nu", 'ν'), ("xi", 'ξ'), ("pi", 'π'), ("rho", 'ρ'), ("sigma", 'σ'), ("tau", 'τ'), ("upsilon", 'υ'), ("phi", 'φ'), ("varphi", 'φ'), ("chi", 'χ'), ("psi", 'ψ'), ("omega", 'ω'),
    ("Gamma", 'Γ'), ("Delta", 'Δ'), ("Theta", 'Θ'), ("Lambda", 'Λ'), ("Xi", 'Ξ'), ("Pi", 'Π'), ("Sigma", 'Σ'), ("Phi", 'Φ'), ("Psi", 'Ψ'), ("Omega", 'Ω'),
    ("deg", '°'), ("cdot", '·'), ("times", '×'), ("pm", '±'), ("leq", '≤'), ("le", '≤'), ("geq", '≥'), ("ge", '≥'), ("neq", '≠'), ("approx", '≈'), ("infty", '∞'), ("partial", '∂'), ("nabla", '∇'), ("sum", '∑'), ("prod", '∏'), ("int", '∫'), ("sqrt", '√'), ("to", '→'), ("rightarrow", '→'), ("ell", 'ℓ'), ("ldots", '…'), ("in", '∈'), ("prime", '′'),
];

fn parse(s: &str) -> Vec<T> { let c: Vec<char> = s.chars().collect(); let mut i = 0; let mut it = false; seq(&c, &mut i, false, &mut it) }
fn seq(c: &[char], i: &mut usize, inner: bool, it: &mut bool) -> Vec<T> {
    let mut o = vec![];
    while *i < c.len() {
        match c[*i] {
            '}' if inner => { *i += 1; return o; }
            '$' if c[*i + 1..].contains(&'$') || *it => { *it = !*it; *i += 1; }
            k @ ('^' | '_') if *i + 1 < c.len() && !(o.is_empty() && !inner) => { *i += 1; let a = arg(c, i, it); o.push(if k == '^' { T::Sup(a) } else { T::Sub(a) }); }
            '\\' => {
                let st = *i + 1;
                let mut e = st;
                while e < c.len() && c[e].is_ascii_alphabetic() { e += 1; }
                let w: String = c[st..e].iter().collect();
                match w.as_str() {
                    "bar" | "hat" | "dot" | "tilde" => { *i = e; let a = arg(c, i, it); o.push(T::Acc(match w.as_str() { "bar" => '-', "hat" => 'ˆ', "dot" => '˙', _ => '˜' }, a)); }
                    "mathrm" | "text" | "mathbf" => { *i = e; let k = *it; *it = false; o.extend(arg(c, i, it)); *it = k; }
                    "frac" => { *i = e; let a = arg(c, i, it); let b = arg(c, i, it); o.extend(a); o.push(T::Ch('/', false)); o.extend(b); }
                    _ => if let Some(g) = GREEK.iter().find(|g| g.0 == w) { o.push(T::Ch(g.1, *it && g.1.is_lowercase() && g.1.is_alphabetic())); *i = e; if c.get(e) == Some(&' ') && c.get(e + 1).is_some_and(|q| q.is_alphanumeric()) { *i += 1; } } else { o.push(T::Ch('\\', false)); *i += 1; }
                }
            }
            q => { o.push(T::Ch(if *it && q == '-' { '−' } else if q == '⋅' { '·' } else { q }, *it && q.is_ascii_alphabetic())); *i += 1; }
        }
    }
    o
}
/// Argumen: {..}, bilangan, perintah, atau satu huruf.
fn arg(c: &[char], i: &mut usize, it: &mut bool) -> Vec<T> {
    match c.get(*i) {
        None => vec![],
        Some('{') => { *i += 1; seq(c, i, true, it) }
        Some('\\') => { let st = *i; let mut e = st + 1; while e < c.len() && c[e].is_ascii_alphabetic() { e += 1; } let part: Vec<char> = c[st..e].to_vec(); *i = e; let mut k = 0; seq(&part, &mut k, true, it) }
        Some(q) if q.is_ascii_digit() || (*q == '-' && c.get(*i + 1).is_some_and(|d| d.is_ascii_digit())) => { let mut o = vec![T::Ch(if *q == '-' { '−' } else { *q }, false)]; *i += 1; while c.get(*i).is_some_and(|d| d.is_ascii_digit()) { o.push(T::Ch(c[*i], false)); *i += 1; } o }
        Some(q) => { *i += 1; vec![T::Ch(*q, *it && q.is_ascii_alphabetic())] }
    }
}
#[allow(clippy::too_many_arguments)]
fn place(t: &[T], y: f64, sz: f64, st: Style, adv: &dyn Fn(char, Style, f64) -> f64, kern: &dyn Fn(char, char, Style, f64) -> f64, x: &mut f64, o: &mut Line) {
    let mut prev: Option<(char, Style)> = None;
    let mut k = 0;
    while k < t.len() {
        match &t[k] {
            T::Ch(c, it) => {
                let s = if *it { Style::Italic } else { st };
                if let Some((p, ps)) = prev { if ps == s { *x += kern(p, *c, s, sz); } }
                o.g.push(Glyph { c: *c, style: s, x: *x, y, size: sz });
                *x += adv(*c, s, sz);
                prev = Some((*c, s));
            }
            T::Sup(_) | T::Sub(_) => {
                // Pangkat dan indeks yang berdampingan ditumpuk
                let (x0, mut xm) = (*x, *x);
                let mut seen = (false, false);
                while let Some(q) = t.get(k) {
                    let (a, up) = match q { T::Sup(a) if !seen.0 => { seen.0 = true; (a, true) } T::Sub(a) if !seen.1 => { seen.1 = true; (a, false) } _ => break };
                    let mut xx = x0 + if up && prev.is_some_and(|p| p.1 == Style::Italic) { sz * 0.06 } else { sz * 0.02 };
                    place(a, y + if up { -0.36 } else { 0.18 } * sz, sz * 0.7, st, adv, kern, &mut xx, o);
                    xm = xm.max(xx);
                    k += 1;
                }
                *x = xm + sz * 0.03;
                prev = None;
                continue;
            }
            T::Acc(a, v) => {
                let (x0, n0) = (*x, o.g.len());
                place(v, y, sz, st, adv, kern, x, o);
                let tall = o.g[n0..].iter().any(|g| g.c.is_uppercase() || "bdfhklt".contains(g.c));
                let h = if tall { 0.80 } else { 0.60 } * sz;
                let sl = if o.g[n0..].iter().any(|g| g.style == Style::Italic) { 0.06 * sz } else { 0.0 };
                if *a == '-' { o.bars.push((x0 + 0.05 * sz + sl, *x - 0.02 * sz + sl, y - h - 0.05 * sz, 0.055 * sz)); }
                else { let w = adv(*a, st, sz); o.g.push(Glyph { c: *a, style: st, x: (x0 + *x - w) / 2.0 + sl, y: y - if tall { 0.2 * sz } else { 0.0 }, size: sz }); }
                prev = None;
            }
        }
        k += 1;
    }
}
