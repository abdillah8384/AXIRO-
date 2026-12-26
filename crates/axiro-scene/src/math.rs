//! Vektor dan putaran. Sumbu z ke atas, sudut dalam derajat, tangan kanan.
pub type V3 = [f32; 3];
pub fn add(a: V3, b: V3) -> V3 { [a[0] + b[0], a[1] + b[1], a[2] + b[2]] }
pub fn sub(a: V3, b: V3) -> V3 { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] }
pub fn mul(a: V3, k: f32) -> V3 { [a[0] * k, a[1] * k, a[2] * k] }
pub fn dot(a: V3, b: V3) -> f32 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }
pub fn cross(a: V3, b: V3) -> V3 { [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]] }
pub fn len(a: V3) -> f32 { dot(a, a).sqrt() }
pub fn unit(a: V3) -> V3 { let l = len(a); if l > 0.0 { mul(a, 1.0 / l) } else { [0.0, 0.0, 1.0] } }
/// Matriks putar, disimpan per baris.
pub type M3 = [V3; 3];
pub const EYE: M3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
pub fn mv(m: &M3, v: V3) -> V3 { [dot(m[0], v), dot(m[1], v), dot(m[2], v)] }
pub fn mm(a: &M3, b: &M3) -> M3 { let c = |j: usize| [b[0][j], b[1][j], b[2][j]]; let r = |i: usize| [dot(a[i], c(0)), dot(a[i], c(1)), dot(a[i], c(2))]; [r(0), r(1), r(2)] }
/// Putar terhadap x, lalu y, lalu z.
pub fn euler(d: V3) -> M3 {
    let s = |i: usize| (d[i].to_radians().sin(), d[i].to_radians().cos());
    let ((sx, cx), (sy, cy), (sz, cz)) = (s(0), s(1), s(2));
    [[cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx], [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx], [-sy, cy * sx, cy * cx]]
}
/// Putaran yang membawa sumbu z ke arah `d`.
pub fn toward(d: V3) -> M3 {
    let z = unit(d);
    let x = unit(cross(if z[2].abs() > 0.95 { [1.0, 0.0, 0.0] } else { [0.0, 0.0, 1.0] }, z));
    let y = cross(z, x);
    [[x[0], y[0], z[0]], [x[1], y[1], z[1]], [x[2], y[2], z[2]]]
}
/// Letak benda terhadap induknya. `s` memanjangkan sumbu z (untuk batang penghubung).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pose { pub p: V3, pub r: M3, pub s: f32, /** kali lebar sumbu x dan y, dari `resize` */ pub k: [f32; 2] }
impl Pose {
    pub const ZERO: Pose = Pose { p: [0.0; 3], r: EYE, s: 1.0, k: [1.0; 2] };
    pub fn at(&self, v: V3) -> V3 { add(self.p, mv(&self.r, v)) }
    pub fn then(&self, c: &Pose) -> Pose { Pose { p: self.at(c.p), r: mm(&self.r, &c.r), s: c.s, k: c.k } }
}
