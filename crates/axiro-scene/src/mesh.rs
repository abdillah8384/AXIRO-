use crate::math::*;
/// Segitiga beserta arah permukaan tiap titik.
#[derive(Default, Clone)]
pub struct Mesh { pub v: Vec<V3>, pub n: Vec<V3>, pub t: Vec<[u32; 3]>, /** panjang untuk `link`; 0 = dari ujung ke ujung */ pub h: f32 }
impl Mesh {
    fn quad(&mut self, p: [V3; 4], n: V3) { let k = self.v.len() as u32; self.v.extend(p); self.n.extend([n; 4]); self.t.extend([[k, k + 1, k + 2], [k, k + 2, k + 3]]); }
}
pub fn cuboid(s: V3) -> Mesh {
    let mut m = Mesh::default();
    for a in 0..3 { for d in [-1.0f32, 1.0] {
        let (b, c) = ((a + 1) % 3, (a + 2) % 3);
        let mut n = [0.0; 3]; n[a] = d;
        let f = |u: f32, w: f32| { let mut p = [0.0; 3]; p[a] = d * s[a] / 2.0; p[b] = u * d * s[b] / 2.0; p[c] = w * s[c] / 2.0; p };
        m.quad([f(-1.0, -1.0), f(1.0, -1.0), f(1.0, 1.0), f(-1.0, 1.0)], n);
    } }
    m
}
/// Balok dengan rusuk dan sudut membulat berjari-jari `r`.
pub fn rounded(s: V3, r: f32) -> Mesh {
    let half = mul(s, 0.5); let r = r.min(half[0]).min(half[1]).min(half[2]); if r <= 0.0 { return cuboid(s); }
    const K: usize = 4;
    let line = |h: f32| -> Vec<f32> { let a: Vec<f32> = (0..=K).map(|i| h - r + r * (std::f32::consts::FRAC_PI_4 * i as f32 / K as f32).tan()).collect(); a.iter().rev().map(|v| -v).chain(a.iter().copied()).collect() };
    let mut m = Mesh::default();
    for a in 0..3 { for d in [-1.0f32, 1.0] {
        let (b, c) = ((a + 1) % 3, (a + 2) % 3); let (lu, lw) = (line(half[b]), line(half[c])); let k0 = m.v.len() as u32; let w = lw.len() as u32;
        for u in &lu { for v in &lw {
            let mut p = [0.0; 3]; p[a] = d * half[a]; p[b] = d * u; p[c] = *v;
            let q = [0, 1, 2].map(|i| p[i].clamp(r - half[i], half[i] - r)); let n = unit(sub(p, q));
            m.v.push(add(q, mul(n, r))); m.n.push(n);
        } }
        for i in 0..lu.len() as u32 - 1 { for j in 0..w - 1 { let k = k0 + i * w + j; m.t.extend([[k, k + w, k + w + 1], [k, k + w + 1, k + 1]]); } }
    } }
    m
}
/// Badan licin berujung bulat: jari-jari `r0` di bawah, `r1` di atas, `h` = jarak kedua pusat ujung, `flat` = tebal arah x dibanding y.
pub fn capsule(r0: f32, r1: f32, h: f32, flat: f32) -> Mesh {
    let n = 8; let tilt = ((r0 - r1) / h.max(1e-6)).clamp(-0.99, 0.99).asin(); let q = std::f32::consts::FRAC_PI_2; let mut rows = vec![];
    for i in 0..=n { let (s, c) = (-q + (q + tilt) * i as f32 / n as f32).sin_cos(); rows.push((r0 * c, r0 * s - h / 2.0, c, s)); }
    for i in 0..=n { let (s, c) = (tilt + (q - tilt) * i as f32 / n as f32).sin_cos(); rows.push((r1 * c, r1 * s + h / 2.0, c, s)); }
    let mut m = lathe(&rows, 28); m.h = h;
    for v in &mut m.v { v[0] *= flat; } for v in &mut m.n { v[0] /= flat; *v = unit(*v); }
    m
}
/// Benda putar dari garis (jari-jari, tinggi, arah normal) terhadap sumbu z.
fn lathe(rows: &[(f32, f32, f32, f32)], k: usize) -> Mesh {
    let mut m = Mesh::default();
    for (r, z, nr, nz) in rows { for i in 0..=k { let (s, c) = (std::f32::consts::TAU * i as f32 / k as f32).sin_cos(); m.v.push([r * c, r * s, *z]); m.n.push(unit([nr * c, nr * s, *nz])); } }
    let w = k as u32 + 1;
    for j in (0..rows.len() as u32 - 1).filter(|j| rows[*j as usize] != rows[*j as usize + 1]) { for i in 0..k as u32 { let a = j * w + i; m.t.extend([[a, a + 1, a + w + 1], [a, a + w + 1, a + w]]); } }
    m
}
pub fn sphere(r: f32) -> Mesh { let n = 20; let rows: Vec<_> = (0..=n).map(|i| { let (s, c) = (std::f32::consts::PI * (i as f32 / n as f32 - 0.5)).sin_cos(); (r * c, r * s, c, s) }).collect(); lathe(&rows, 32) }
pub fn cylinder(r0: f32, r1: f32, h: f32) -> Mesh {
    let (z, sl) = (h / 2.0, (r0 - r1) / h.max(1e-9));
    lathe(&[(0.0, -z, 0.0, -1.0), (r0, -z, 0.0, -1.0), (r0, -z, 1.0, sl), (r1, z, 1.0, sl), (r1, z, 0.0, 1.0), (0.0, z, 0.0, 1.0)], 36)
}
pub fn torus(r: f32, w: f32) -> Mesh { let n = 14; let rows: Vec<_> = (0..=n).map(|i| { let (s, c) = (std::f32::consts::TAU * i as f32 / n as f32).sin_cos(); (r + w / 2.0 * c, w / 2.0 * s, c, s) }).collect(); lathe(&rows, 48) }
pub fn plane(s: f32) -> Mesh {
    // Dipecah agar pemotongan di depan kamera tidak merusak ketelitian
    let mut m = Mesh::default(); let n = 8; let g = |i: i32| (i as f32 / n as f32 - 0.5) * s;
    for i in 0..n { for j in 0..n { m.quad([[g(i), g(j), 0.0], [g(i + 1), g(j), 0.0], [g(i + 1), g(j + 1), 0.0], [g(i), g(j + 1), 0.0]], [0.0, 0.0, 1.0]); } }
    m
}
