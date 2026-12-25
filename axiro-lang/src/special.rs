//! Fungsi khusus dan distribusi normal.
use std::f64::consts::PI;

pub fn sigmoid(x: f64) -> f64 { if x >= 0.0 { 1.0 / (1.0 + (-x).exp()) } else { let e = x.exp(); e / (1.0 + e) } }
pub fn softplus(x: f64) -> f64 { x.max(0.0) + (-x.abs()).exp().ln_1p() }

pub fn erf(x: f64) -> f64 {
    let a = x.abs();
    if x.is_nan() { return x; }
    if a < 2.5 {
        let (mut t, mut s) = (a, a);
        for k in 1..200 { t *= 2.0 * a * a / (2.0 * k as f64 + 1.0); s += t; if t < 1e-17 * s { break; } }
        x.signum() * (2.0 / PI.sqrt() * (-a * a).exp() * s) * if a == 0.0 { 0.0 } else { 1.0 }
    } else { x.signum() * (1.0 - erfc_big(a)) }
}
pub fn erfc(x: f64) -> f64 { if x > 2.5 { erfc_big(x) } else { 1.0 - erf(x) } }
/// Pecahan berlanjut untuk x >= 2.5.
fn erfc_big(x: f64) -> f64 {
    if x > 27.3 { return 0.0; }
    let mut f = x;
    for k in (1..=120).rev() { f = x + 0.5 * k as f64 / f; }
    (-x * x).exp() / (PI.sqrt() * f)
}
const LG: [f64; 9] = [0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7];
pub fn lgamma(x: f64) -> f64 {
    if x <= 0.0 && x.fract() == 0.0 { return f64::INFINITY; }
    if x < 0.5 { return (PI / (PI * x).sin().abs()).ln() - lgamma(1.0 - x); }
    if x == 1.0 || x == 2.0 { return 0.0; }
    let y = x - 1.0;
    let t = y + 7.5;
    0.5 * (2.0 * PI).ln() + (y + 0.5) * t.ln() - t + (1..9).fold(LG[0], |s, i| s + LG[i] / (y + i as f64)).ln()
}
pub fn gamma(x: f64) -> f64 {
    if x <= 0.0 && x.fract() == 0.0 { return f64::NAN; }
    if x.fract() == 0.0 && x <= 171.0 { return (1..x as u64).fold(1.0, |p, k| p * k as f64); }
    if x < 0.5 { return PI / ((PI * x).sin() * gamma(1.0 - x)); }
    if x > 171.7 { return f64::INFINITY; }
    lgamma(x).exp()
}
pub fn digamma(mut x: f64) -> f64 {
    if x <= 0.0 { if x.fract() == 0.0 { return f64::NAN; } return digamma(1.0 - x) - PI / (PI * x).tan(); }
    let mut s = 0.0;
    while x < 10.0 { s -= 1.0 / x; x += 1.0; }
    let y = 1.0 / (x * x);
    s + x.ln() - 0.5 / x - y * (1.0 / 12.0 - y * (1.0 / 120.0 - y * (1.0 / 252.0 - y * (1.0 / 240.0 - y * (1.0 / 132.0 - y * 691.0 / 32760.0)))))
}
pub fn trigamma(mut x: f64) -> f64 {
    if x <= 0.0 { if x.fract() == 0.0 { return f64::INFINITY; } return (PI / (PI * x).sin()).powi(2) - trigamma(1.0 - x); }
    let mut s = 0.0;
    while x < 10.0 { s += 1.0 / (x * x); x += 1.0; }
    let y = 1.0 / (x * x);
    s + 1.0 / x + 0.5 * y + y / x * (1.0 / 6.0 - y * (1.0 / 30.0 - y * (1.0 / 42.0 - y * (1.0 / 30.0 - y * 5.0 / 66.0))))
}
/// J_n(x) orde bulat lewat integral Bessel (aturan trapesium periodik, konvergen eksponensial).
pub fn besselj(n: i32, x: f64) -> f64 {
    let m = (2.0 * x.abs() + 2.0 * n.abs() as f64 + 60.0) as usize;
    (0..m).map(|k| { let t = 2.0 * PI * k as f64 / m as f64; (n as f64 * t - x * t.sin()).cos() }).sum::<f64>() / m as f64
}
pub fn normal_cdf(z: f64) -> f64 { let y = z / std::f64::consts::SQRT_2; if y < 0.0 { 0.5 * erfc(-y) } else { 1.0 - 0.5 * erfc(y) } }
pub fn normal_inv(p: f64) -> f64 {
    if !(p > 0.0 && p < 1.0) { return if p == 0.0 { f64::NEG_INFINITY } else if p == 1.0 { f64::INFINITY } else { f64::NAN }; }
    if p > 0.5 { return -normal_inv(1.0 - p); }
    // tebakan awal ekor, lalu Newton pada log(cdf)
    let mut z = { let t = (-2.0 * p.ln()).sqrt(); -(t - (2.515517 + 0.802853 * t + 0.010328 * t * t) / (1.0 + 1.432788 * t + 0.189269 * t * t + 0.001308 * t * t * t)) };
    for _ in 0..8 {
        let c = normal_cdf(z);
        let g = (-0.5 * z * z).exp() / (2.0 * PI).sqrt();
        let s = (c.ln() - p.ln()) * c / g;
        z -= s;
        if s.abs() < 1e-15 * z.abs().max(1.0) { break; }
    }
    z
}
/// Pembangkit acak SplitMix64 dengan normal Box-Muller.
pub struct Rng(pub u64);
impl Rng {
    pub fn u(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }
    pub fn normal(&mut self) -> f64 { (-2.0 * (1.0 - self.u()).ln()).sqrt() * (2.0 * PI * self.u()).cos() }
}
