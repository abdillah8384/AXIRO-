//! Daftar primitif gambar dalam satuan pt, sama untuk semua format keluaran.
use crate::color::Rgb;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Seg { M(f64, f64), L(f64, f64), C(f64, f64, f64, f64, f64, f64), Z }

#[derive(Clone, Debug)]
pub struct Stroke { pub c: Rgb, pub w: f64, pub dash: Vec<f64> }
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Anchor { Start, Middle, End }

#[derive(Clone, Debug)]
pub enum Prim {
    Path { d: Vec<Seg>, fill: Option<Rgb>, stroke: Option<Stroke>, alpha: f64, id: String },
    Text { x: f64, y: f64, s: String, size: f64, c: Rgb, a: Anchor, rot: f64, bold: bool, id: String },
    /// piksel baris demi baris, dari kiri atas
    Image { x: f64, y: f64, w: f64, h: f64, nx: usize, ny: usize, px: Vec<Rgb>, id: String },
    Clip { x: f64, y: f64, w: f64, h: f64 },
    EndClip,
}
pub struct Scene { pub w: f64, pub h: f64, pub p: Vec<Prim>, pub font: String }

pub fn dash(s: &str) -> Vec<f64> { match s { "--" => vec![5.0, 2.5], ":" => vec![1.0, 2.0], "-." => vec![5.0, 2.0, 1.0, 2.0], _ => vec![] } }
pub fn poly(pts: impl IntoIterator<Item = (f64, f64)>, close: bool) -> Vec<Seg> {
    let (mut d, mut pen) = (vec![], false);
    for (x, y) in pts {
        if !x.is_finite() || !y.is_finite() { pen = false; continue; }
        d.push(if pen { Seg::L(x, y) } else { Seg::M(x, y) });
        pen = true;
    }
    if close && !d.is_empty() { d.push(Seg::Z); }
    d
}
pub fn rect(x: f64, y: f64, w: f64, h: f64) -> Vec<Seg> { poly([(x, y), (x + w, y), (x + w, y + h), (x, y + h)], true) }
pub fn seg(x0: f64, y0: f64, x1: f64, y1: f64) -> [Seg; 2] { [Seg::M(x0, y0), Seg::L(x1, y1)] }
pub fn circle(x: f64, y: f64, r: f64) -> Vec<Seg> {
    let k = 0.5522847498 * r;
    vec![Seg::M(x + r, y), Seg::C(x + r, y + k, x + k, y + r, x, y + r), Seg::C(x - k, y + r, x - r, y + k, x - r, y), Seg::C(x - r, y - k, x - k, y - r, x, y - r), Seg::C(x + k, y - r, x + r, y - k, x + r, y), Seg::Z]
}
