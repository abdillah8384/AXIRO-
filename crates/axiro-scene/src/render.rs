//! Perender 3D perangkat lunak: penyangga kedalaman, empat sampel tepi, cahaya matahari dengan bayangan.
//! Tidak memerlukan kartu grafis, jadi hasilnya sama di semua komputer.
use crate::math::*;
use rayon::prelude::*;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera { pub az: f32, pub el: f32, pub dist: f32, pub look: V3 }
#[derive(Clone, Copy, PartialEq)]
pub enum Paint { Lit, /** garis: warna rata tanpa cahaya */ Flat, /** lantai berkotak, jarak garis */ Grid(f32) }
/// Benda siap gambar dalam koordinat dunia.
pub struct Item<'a> { pub v: Vec<V3>, pub n: Vec<V3>, pub t: &'a [[u32; 3]], pub c: [u8; 3], pub paint: Paint, pub shadow: bool, /** kilap 0..1 dan logam 0..1 */ pub mat: (f32, f32) }
/// Garis: titik-titik dunia dan tebal dalam piksel.
pub struct Stroke { pub p: Vec<V3>, pub c: [u8; 3], pub w: f32 }

const SUN: V3 = [0.42, -0.36, 0.83];
const S4: [(f32, f32); 4] = [(0.375, 0.125), (0.875, 0.375), (0.125, 0.625), (0.625, 0.875)];
const NEAR: f32 = 0.02;
const SM: usize = 896;

struct Tri { x: [f32; 3], y: [f32; 3], iz: [f32; 3], w: [V3; 3], n: [V3; 3], c: V3, paint: Paint, mat: (f32, f32) }
fn lin(c: [u8; 3]) -> V3 { let f = |v: u8| (v as f32 / 255.0).powi(2); [f(c[0]), f(c[1]), f(c[2])] }

/// Pembulatan ke bawah tanpa pemanggilan pustaka (CPU x64 lama tidak punya perintahnya)
fn floor(x: f32) -> f32 { let i = x as i32 as f32; if i > x { i - 1.0 } else { i } }
fn out8(c: V3) -> [u8; 4] { let f = |v: f32| (v.clamp(0.0, 1.0).sqrt() * 255.0 + 0.5) as u8; [f(c[0]), f(c[1]), f(c[2]), 255] }

struct Shadow { d: Vec<f32>, x: V3, y: V3, z: V3, o: (f32, f32), k: f32, bias: f32 }
impl Shadow {
    fn new(items: &[Item]) -> Option<Shadow> {
        let z = unit(SUN); let x = unit(cross([0.0, 0.0, 1.0], z)); let y = cross(z, x);
        let (mut lo, mut hi) = ([f32::INFINITY; 2], [f32::NEG_INFINITY; 2]);
        for v in items.iter().filter(|i| i.shadow).flat_map(|i| &i.v) { for (k, a) in [x, y].iter().enumerate() { let q = dot(*a, *v); lo[k] = lo[k].min(q); hi[k] = hi[k].max(q); } }
        if !(lo[0] < hi[0]) { return None; }
        let size = (hi[0] - lo[0]).max(hi[1] - lo[1]) * 1.04; let k = SM as f32 / size;
        let mut s = Shadow { d: vec![f32::NEG_INFINITY; SM * SM], x, y, z, o: (lo[0] - size * 0.02, lo[1] - size * 0.02), k, bias: 2.2 / k };
        // Cukup sisi yang menghadap matahari
        let mut tr: Vec<[V3; 3]> = vec![];
        for i in items.iter().filter(|i| i.shadow) {
            let p: Vec<V3> = i.v.iter().map(|v| s.at(*v)).collect();
            tr.extend(i.t.iter().map(|t| t.map(|k| p[k as usize])).filter(|[a, b, c]| (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]) > 1e-9));
        }
        let rows = 56;
        s.d.par_chunks_mut(SM * rows).enumerate().for_each(|(bi, d)| {
            let (lo, hi) = ((bi * rows) as f32, (bi * rows + d.len() / SM) as f32);
            for [a, b, c] in &tr {
                let y0 = a[1].min(b[1]).min(c[1]).max(lo) as usize; let y1 = (a[1].max(b[1]).max(c[1]) + 1.0).min(hi) as usize;
                if y1 <= y0 { continue; }
                let inv = 1.0 / ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]));
                let e = |p: &V3, q: &V3| ((p[1] - q[1]) * inv, (q[0] - p[0]) * inv, (p[0] * q[1] - q[0] * p[1]) * inv);
                let e = [e(b, c), e(c, a), e(a, b)];
                let dz = e[0].0 * a[2] + e[1].0 * b[2] + e[2].0 * c[2];
                for y in y0..y1 {
                    let py = y as f32 + 0.5;
                    let (mut xa, mut xb) = (a[0].min(b[0]).min(c[0]), a[0].max(b[0]).max(c[0]));
                    for (k, m, n) in e { let v = m * py + n; if k > 1e-12 { xa = xa.max(-v / k); } else if k < -1e-12 { xb = xb.min(-v / k); } else if v < 0.0 { xb = xa - 1.0; } }
                    let x0 = (xa + 0.5).max(0.0) as usize; let x1 = (xb + 0.5).clamp(0.0, SM as f32) as usize;
                    if x1 <= x0 { continue; }
                    let w = e.map(|(k, m, n)| k * (x0 as f32 + 0.5) + m * py + n); let mut z = w[0] * a[2] + w[1] * b[2] + w[2] * c[2];
                    let r = (y - bi * rows) * SM;
                    for q in &mut d[r + x0..r + x1] { if z > *q { *q = z; } z += dz; }
                }
            }
        });
        Some(s)
    }
    fn at(&self, v: V3) -> V3 { [(dot(self.x, v) - self.o.0) * self.k, (dot(self.y, v) - self.o.1) * self.k, dot(self.z, v)] }
    /// 1 = terang, 0 = teduh
    fn lit(&self, v: V3, n: V3) -> f32 {
        let p = self.at(add(v, mul(n, self.bias)));
        if !(p[0] >= 1.0 && p[1] >= 1.0 && p[0] < SM as f32 - 2.0 && p[1] < SM as f32 - 2.0) { return 1.0; }
        let (fx, fy) = (p[0] - 0.5, p[1] - 0.5); let (ix, iy) = (floor(fx), floor(fy)); let (tx, ty) = (fx - ix, fy - iy);
        let g = |dx: isize, dy: isize| { let (x, y) = (ix as isize + dx, iy as isize + dy); if x < 0 || y < 0 || x >= SM as isize || y >= SM as isize { return 1.0 } if self.d[y as usize * SM + x as usize] > p[2] + self.bias { 0.0 } else { 1.0f32 } };
        let q = [g(-1, -1), g(2, -1), g(-1, 2), g(2, 2)]; if q[0] == q[1] && q[1] == q[2] && q[2] == q[3] && g(0, 0) == q[0] && g(1, 1) == q[0] { return q[0]; }
        let mut s = 0.0;
        for (dy, wy) in [(-1, 1.0 - ty), (0, 1.0), (1, 1.0), (2, ty)] { for (dx, wx) in [(-1, 1.0 - tx), (0, 1.0), (1, 1.0), (2, tx)] { s += wx * wy * g(dx, dy); } }
        s / 9.0
    }
}

/// Gambar ke `out` (RGBA, w*h*4).
pub fn render(items: &[Item], strokes: &[Stroke], cam: &Camera, dark: bool, w: usize, h: usize, out: &mut [u8]) {
    let (sa, ca) = cam.az.to_radians().sin_cos(); let (se, ce) = cam.el.clamp(-89.0, 89.0).to_radians().sin_cos();
    let back = [ca * ce, sa * ce, se];
    let eye = add(cam.look, mul(back, cam.dist));
    let right = unit(cross([0.0, 0.0, 1.0], back)); let up = cross(back, right);
    let foc = 0.5 * (w.min(h * 4 / 3) as f32) / (20f32).to_radians().tan();
    let near = NEAR * cam.dist;
    let view = |v: V3| { let d = sub(v, eye); [dot(right, d), dot(up, d), -dot(back, d)] };
    let shadow = Shadow::new(items);
    let mut tris: Vec<Tri> = vec![];
    let mut push = |p: [V3; 3], n: [V3; 3], c: V3, paint: Paint, mat: (f32, f32)| {
        let q = p.map(view);
        // Potong di bidang dekat kamera
        let mut poly: Vec<(V3, V3, V3)> = Vec::with_capacity(4);
        for i in 0..3 {
            let j = (i + 1) % 3; let (a, b) = (q[i][2] - near, q[j][2] - near);
            if a >= 0.0 { poly.push((q[i], p[i], n[i])); }
            if (a >= 0.0) != (b >= 0.0) { let t = a / (a - b); let mix = |u: V3, v: V3| add(u, mul(sub(v, u), t)); poly.push((mix(q[i], q[j]), mix(p[i], p[j]), mix(n[i], n[j]))); }
        }
        for k in 1..poly.len().saturating_sub(1) {
            let g = [poly[0], poly[k], poly[k + 1]];
            let t = Tri { x: g.map(|v| w as f32 / 2.0 + foc * v.0[0] / v.0[2]), y: g.map(|v| h as f32 / 2.0 - foc * v.0[1] / v.0[2]), iz: g.map(|v| 1.0 / v.0[2]), w: g.map(|v| v.1), n: g.map(|v| v.2), c, paint, mat };
            let lo = |a: [f32; 3]| a[0].min(a[1]).min(a[2]); let hi = |a: [f32; 3]| a[0].max(a[1]).max(a[2]);
            if hi(t.x) >= 0.0 && lo(t.x) <= w as f32 && hi(t.y) >= 0.0 && lo(t.y) <= h as f32 { tris.push(t); }
        }
    };
    for i in items { let c = lin(i.c); for t in i.t { push(t.map(|k| i.v[k as usize]), t.map(|k| i.n[k as usize]), c, i.paint, i.mat); } }
    for s in strokes {
        let c = lin(s.c);
        for g in s.p.windows(2) {
            let d = sub(g[1], g[0]); if len(d) < 1e-9 { continue; }
            let e = |p: V3| { let z = view(p)[2].max(near); mul(unit(cross(d, sub(eye, p))), 0.5 * s.w * z / foc) };
            let (a, b) = (e(g[0]), e(g[1])); let l = mul(unit(sub(eye, g[0])), cam.dist * 0.0015);
            let q = [add(sub(g[0], a), l), add(add(g[0], a), l), add(add(g[1], b), l), add(sub(g[1], b), l)];
            push([q[0], q[1], q[2]], [back; 3], c, Paint::Flat, (0.0, 0.0)); push([q[0], q[2], q[3]], [back; 3], c, Paint::Flat, (0.0, 0.0));
        }
    }
    let (sky, hor) = if dark { (lin([18, 27, 46]), lin([50, 66, 94])) } else { (lin([196, 212, 232]), lin([241, 245, 249])) };
    let sun = unit(SUN); let half = |v: V3| unit(add(sun, unit(sub(eye, v))));
    let shade = |t: &Tri, p: V3, n: V3| -> V3 {
        if t.paint == Paint::Flat { return t.c; }
        let mut n = unit(n); if dot(n, sub(eye, p)) < 0.0 { n = mul(n, -1.0); }
        let mut c = t.c; let dist = len(sub(eye, p));
        if let Paint::Grid(g) = t.paint {
            let px = dist * 0.9 / foc / ((dot(n, sub(eye, p)) / dist).max(0.15));
            let f = |v: f32| { let u = v / g; let d = (u - floor(u + 0.5)).abs() * g; (1.0 - (d / px - 0.4).clamp(0.0, 1.0)) * (g / px / 6.0).min(1.0) };
            let k = f(p[0]).max(f(p[1])) * 0.3; let to = if dark { 0.35 } else { 0.25 }; c = [c[0] + (to - c[0]) * k, c[1] + (to - c[1]) * k, c[2] + (to - c[2]) * k];
        }
        let ndl = dot(n, sun).max(0.0);
        let l = if ndl > 0.0 { shadow.as_ref().map_or(1.0, |s| s.lit(p, n)) } else { 0.0 };
        let amb = 0.30 + 0.14 * n[2]; let dif = 0.78 * ndl * l;
        if t.mat.0 > 0.0 {
            // Bahan mengilap: pantulan langit, cakrawala, dan lantai menurut arah pantul, menguat di tepi (Schlick)
            let (g, me) = t.mat; let v = unit(sub(eye, p)); let nv = dot(n, v).clamp(0.0, 1.0); let r = sub(mul(n, 2.0 * dot(n, v)), v);
            let f = (1.0 - nv).powi(5) * g; let blur = 0.08 + 0.5 * (1.0 - g); let up = ((r[2] + blur) / (2.0 * blur)).clamp(0.0, 1.0); let up = up * up * (3.0 - 2.0 * up);
            let gl = (dot(r, unit([-0.45, 0.35, 0.82])) - (0.93 - 0.25 * (1.0 - g))).max(0.0) * 6.0 * g; let top = r[2].max(0.0);
            let e = 2f32.powf(4.0 + 6.0 * g); let hi = dot(n, half(p)).max(0.0).powf(e) * (0.35 + 1.4 * g) * l;
            let mut o = [0.0; 3];
            for i in 0..3 {
                let below = if dark { 0.03 } else { 0.22 }; let above = hor[i] + (sky[i] - hor[i]) * top; let env = below + (above - below) * up + gl.min(1.2);
                let f0 = 0.04 + (c[i] - 0.04) * me; let fr = (f0 + (1.0 - f0) * f) * (0.35 + 0.65 * g);
                o[i] = c[i] * (amb + dif) * (1.0 - me * 0.75) + env * fr + hi * (f0 + (1.0 - me) * 0.25);
            }
            return o;
        }
        let sp = if matches!(t.paint, Paint::Grid(_)) { 0.0 } else { 0.22 * dot(n, half(p)).max(0.0).powi(48) * l };
        let k = amb + dif; let mut o = [c[0] * k + sp, c[1] * k + sp, c[2] * k + sp];
        if let Paint::Grid(_) = t.paint { let f = ((dist / cam.dist - 1.6) / 3.0).clamp(0.0, 1.0); for i in 0..3 { o[i] += (hor[i] - o[i]) * f; } }
        o
    };
    // Yang dekat digambar lebih dulu agar piksel tertutup tidak dihitung cahayanya
    tris.sort_by(|a, b| { let k = |t: &Tri| t.iz[0].max(t.iz[1]).max(t.iz[2]); k(b).total_cmp(&k(a)) });
    let band = 16;
    out.par_chunks_mut(w * 4 * band).enumerate().for_each_init(|| (vec![], vec![]), |(dep, col): &mut (Vec<f32>, Vec<[u8; 4]>), (bi, px)| {
        let (y0, rows) = (bi * band, px.len() / (w * 4));
        dep.clear(); dep.resize(w * rows * 4, 0.0); col.resize(w * rows * 4, [0; 4]);
        for y in 0..rows { let f = ((y0 + y) as f32 / h as f32).powf(0.8); let c = [0, 1, 2].map(|i| sky[i] + (hor[i] - sky[i]) * f); col[y * w * 4..(y + 1) * w * 4].fill(out8(c)); }
        for t in &tris {
            let (x, y) = (&t.x, &t.y);
            let ar = (x[1] - x[0]) * (y[2] - y[0]) - (y[1] - y[0]) * (x[2] - x[0]);
            if ar.abs() < 1e-7 { continue; }
            let ylo = y[0].min(y[1]).min(y[2]).floor().max(y0 as f32) as usize; let yhi = y[0].max(y[1]).max(y[2]).ceil().min((y0 + rows) as f32);
            if yhi <= ylo as f32 { continue; }
            let xlo = x[0].min(x[1]).min(x[2]).floor().max(0.0) as usize; let xhi = x[0].max(x[1]).max(x[2]).ceil().min(w as f32) as usize;
            let inv = 1.0 / ar;
            // bobot w_i(px, py) = a_i*px + b_i*py + c_i
            // Titik asal dipindah ke dekat segitiga: koordinat layar yang besar menghabiskan ketelitian f32
            let (ox, oy) = (xlo as f32, ylo as f32); let (x, y) = (x.map(|v| v - ox), y.map(|v| v - oy));
            let e = |i: usize| { let (j, k) = ((i + 1) % 3, (i + 2) % 3); let a = (y[j] - y[k]) * inv; let b = (x[k] - x[j]) * inv; (a, b, (x[j] * y[k] - x[k] * y[j]) * inv) };
            let e = [e(0), e(1), e(2)];
            let (d1, d2) = (t.iz[1] - t.iz[0], t.iz[2] - t.iz[0]);
            let off = S4.map(|(dx, dy)| { let q = e.map(|(a, b, _)| a * dx + b * dy); [q[0], q[1], q[2], q[1] * d1 + q[2] * d2] });
            let small = xhi.saturating_sub(xlo) < 6;
            for yy in ylo..yhi as usize {
                // Kolom yang mungkin tersentuh pada baris ini, dari ketiga sisi segitiga
                let (mut xa, mut xb) = (xlo as f32, xhi as f32);
                if !small { for (a, b, c) in e { let v = (b * (yy as f32 - oy)).max(b * (yy as f32 - oy + 1.0)) + c; if a > 1e-12 { xa = xa.max(ox - v / a - 1.0); } else if a < -1e-12 { xb = xb.min(ox - v / a + 1.0); } else if v < 0.0 { xb = xa; } } }
                for xx in xa.max(0.0) as usize..(xb.max(0.0).ceil() as usize).min(xhi) {
                    let base = e.map(|(a, b, c)| a * (xx as f32 - ox) + b * (yy as f32 - oy) + c);
                    let at = ((yy - y0) * w + xx) * 4;
                    let dp: &[f32; 4] = dep[at..at + 4].try_into().unwrap();
                    let iz0 = t.iz[0] + base[1] * d1 + base[2] * d2;
                    let mut hit = 0u8; let mut z = [0f32; 4]; let mut m = [0f32; 3]; let mut cnt = 0.0;
                    for s in 0..4 {
                        let (q0, q1, q2) = (base[0] + off[s][0], base[1] + off[s][1], base[2] + off[s][2]);
                        let iz = iz0 + off[s][3];
                        if q0 >= 0.0 && q1 >= 0.0 && q2 >= 0.0 && iz > dp[s] { hit |= 1 << s; z[s] = iz; cnt += 1.0; m[0] += q0; m[1] += q1; m[2] += q2; }
                    }
                    if hit == 0 { continue; }
                    let q = [0, 1, 2].map(|i| m[i] / cnt * t.iz[i]); let k = 1.0 / (q[0] + q[1] + q[2]);
                    let mix = |v: &[V3; 3]| [0, 1, 2].map(|i| (q[0] * v[0][i] + q[1] * v[1][i] + q[2] * v[2][i]) * k);
                    let c = out8(shade(t, mix(&t.w), mix(&t.n)));
                    for s in 0..4 { if hit & (1 << s) != 0 { dep[at + s] = z[s]; col[at + s] = c; } }
                }
            }
        }
        for (i, p) in px.chunks_exact_mut(4).enumerate() {
            let c = &col[i * 4..i * 4 + 4];
            for k in 0..3 { p[k] = ((c[0][k] as u16 + c[1][k] as u16 + c[2][k] as u16 + c[3][k] as u16 + 2) / 4) as u8; }
            p[3] = 255;
        }
    });
}
