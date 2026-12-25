//! Fungsi satu variabel di blok model: nilai, turunan, rentang, dan garis batas (relaksasi) yang sah.
//!
//! Untuk kemiringan m apa pun, `min(f(x) - m x) <= f(x) - m x <= max(f(x) - m x)` pada selang [l, h].
//! Ekstremnya berada di ujung selang atau di titik f'(x) = m yang rumusnya diketahui, jadi garis
//! batasnya sah untuk fungsi cembung, cekung, maupun campuran seperti sin.

use std::f64::consts::PI;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Fun { Exp, Log, Sqrt, Sin, Cos, Tan, Tanh, Atan, Pow(f64) }
const INF: f64 = f64::INFINITY;

impl Fun {
    pub fn of(s: &str) -> Option<Fun> { Some(match s { "exp" => Fun::Exp, "log" => Fun::Log, "sqrt" => Fun::Sqrt, "sin" => Fun::Sin, "cos" => Fun::Cos, "tan" => Fun::Tan, "tanh" => Fun::Tanh, "atan" => Fun::Atan, _ => return None }) }
    pub fn name(self) -> &'static str { match self { Fun::Exp => "exp", Fun::Log => "log", Fun::Sqrt => "sqrt", Fun::Sin => "sin", Fun::Cos => "cos", Fun::Tan => "tan", Fun::Tanh => "tanh", Fun::Atan => "atan", Fun::Pow(_) => "^" } }
    pub fn eval(self, x: f64) -> f64 {
        match self {
            Fun::Exp => x.exp(), Fun::Log => x.ln(), Fun::Sqrt => x.sqrt(), Fun::Sin => x.sin(), Fun::Cos => x.cos(), Fun::Tan => x.tan(), Fun::Tanh => x.tanh(), Fun::Atan => x.atan(),
            Fun::Pow(p) => if p.fract() == 0.0 { x.powi(p as i32) } else { x.powf(p) },
        }
    }
    pub fn d(self, x: f64) -> f64 {
        match self {
            Fun::Exp => x.exp(), Fun::Log => 1.0 / x, Fun::Sqrt => 0.5 / x.sqrt(), Fun::Sin => x.cos(), Fun::Cos => -x.sin(), Fun::Tan => 1.0 + x.tan().powi(2), Fun::Tanh => 1.0 - x.tanh().powi(2), Fun::Atan => 1.0 / (1.0 + x * x),
            Fun::Pow(p) => p * Fun::Pow(p - 1.0).eval(x),
        }
    }
    /// Selang tempat fungsi terdefinisi.
    pub fn domain(self) -> (f64, f64) { match self { Fun::Log => (1e-9, INF), Fun::Sqrt => (0.0, INF), Fun::Tan => (-PI / 2.0 + 1e-6, PI / 2.0 - 1e-6), Fun::Pow(p) if p.fract() != 0.0 => (if p < 0.0 { 1e-9 } else { 0.0 }, INF), _ => (-INF, INF) } }
    /// Titik f'(x) = m di dalam [l, h].
    fn stationary(self, m: f64, l: f64, h: f64, out: &mut Vec<f64>) {
        let mut put = |x: f64| if x > l && x < h { out.push(x) };
        let mut wave = |a: f64| { // a + 2 k pi
            if !(l.is_finite() && h.is_finite()) { return; }
            let mut k = ((l - a) / (2.0 * PI)).ceil();
            let mut c = 0;
            while a + 2.0 * PI * k < h && c < 1000 { put(a + 2.0 * PI * k); k += 1.0; c += 1; }
        };
        match self {
            Fun::Sin => if m.abs() <= 1.0 { let a = m.acos(); wave(a); wave(-a); },
            Fun::Cos => if m.abs() <= 1.0 { let a = (-m).asin(); wave(a); wave(PI - a); },
            Fun::Exp => if m > 0.0 { put(m.ln()) },
            Fun::Log => if m > 0.0 { put(1.0 / m) },
            Fun::Sqrt => if m > 0.0 { put(0.25 / (m * m)) },
            Fun::Tan => if m >= 1.0 { let a = (m - 1.0).sqrt().atan(); put(a); put(-a); },
            Fun::Tanh => if m > 0.0 && m <= 1.0 { let a = (1.0 - m).sqrt().atanh(); put(a); put(-a); },
            Fun::Atan => if m > 0.0 && m <= 1.0 { let a = (1.0 / m - 1.0).sqrt(); put(a); put(-a); },
            Fun::Pow(p) => {
                let r = m / p;
                let q = p - 1.0;
                if p.fract() != 0.0 { if r > 0.0 { put(r.powf(1.0 / q)); } }
                else if (q as i64) % 2 == 0 { if r > 0.0 { let a = r.powf(1.0 / q); put(a); put(-a); } }
                else if r != 0.0 { put(r.signum() * r.abs().powf(1.0 / q)); } else if q > 0.0 { put(0.0); }
            }
        }
        if m == 0.0 { if let Fun::Pow(p) = self { if p > 1.0 { put(0.0); } } }
    }
    pub fn range(self, l: f64, h: f64) -> (f64, f64) {
        let d = self.domain();
        let (l, h) = (l.max(d.0), h.min(d.1));
        let mut c = vec![];
        self.stationary(0.0, l, h, &mut c);
        if matches!(self, Fun::Sin | Fun::Cos) && !(h - l < 2.0 * PI) { return (-1.0, 1.0); }
        let lim = |x: f64| match self { Fun::Exp if x == -INF => 0.0, Fun::Pow(p) if p < 0.0 && x.is_infinite() => 0.0, _ => self.eval(x) };
        // Pangkat negatif melewati nol: tak terbatas
        if let Fun::Pow(p) = self { if p < 0.0 && l <= 0.0 && h >= 0.0 { return (-INF, INF); } }
        let v = c.iter().map(|x| self.eval(*x)).chain([lim(l), lim(h)]).filter(|v| !v.is_nan());
        v.fold((INF, -INF), |a, v| (a.0.min(v), a.1.max(v)))
    }
    /// (m, c, bawah): t >= m x + c bila `bawah`, selain itu t <= m x + c. Kosong bila selang tak hingga.
    pub fn cuts(self, l: f64, h: f64) -> Vec<(f64, f64, bool)> {
        let d = self.domain();
        let (l, h) = (l.max(d.0), h.min(d.1));
        if !(l.is_finite() && h.is_finite()) || l > h { return vec![]; }
        if let Fun::Pow(p) = self { if p < 0.0 && l <= 0.0 && h >= 0.0 { return vec![]; } }
        let w = h - l;
        if w < 1e-9 * (1.0 + l.abs()) { let v = self.eval(0.5 * (l + h)); return vec![(0.0, v, true), (0.0, v, false)]; }
        let sec = (self.eval(h) - self.eval(l)) / w;
        let mut slopes = vec![sec];
        for x in [l + 1e-3 * w, l + 0.2 * w, l + 0.5 * w, l + 0.8 * w, h - 1e-3 * w] { slopes.push(self.d(x)); }
        let mut out = vec![];
        let mut c = vec![];
        for m in slopes {
            if !m.is_finite() || m.abs() > 1e7 { continue; }
            c.clear();
            self.stationary(m, l, h, &mut c);
            c.extend([l, h]);
            let (a, b) = c.iter().map(|x| self.eval(*x) - m * x).filter(|v| !v.is_nan()).fold((INF, -INF), |a, v| (a.0.min(v), a.1.max(v)));
            let pad = 1e-9 * (1.0 + a.abs().max(b.abs()).min(1e6));
            if a.is_finite() { out.push((m, a - pad, true)); }
            if b.is_finite() { out.push((m, b + pad, false)); }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cuts_hold_everywhere_and_touch() {
        for (f, l, h) in [(Fun::Sin, -4.0, 7.0), (Fun::Cos, 0.3, 2.9), (Fun::Exp, -2.0, 3.0), (Fun::Log, 0.1, 9.0), (Fun::Sqrt, 0.0, 9.0), (Fun::Tan, -1.2, 1.3), (Fun::Tanh, -2.0, 4.0), (Fun::Atan, -5.0, 2.0), (Fun::Pow(3.0), -2.0, 3.0), (Fun::Pow(4.0), -1.0, 2.0), (Fun::Pow(-1.0), 0.5, 4.0), (Fun::Pow(-1.0), -4.0, -0.5), (Fun::Pow(1.5), 0.0, 4.0), (Fun::Pow(-2.0), 0.5, 3.0), (Fun::Pow(0.4), 0.0, 3.0)] {
            let r = f.range(l, h);
            let c = f.cuts(l, h);
            assert!(c.len() >= 4, "{f:?}");
            for k in 0..=2000 {
                let x = l + (h - l) * k as f64 / 2000.0;
                let y = f.eval(x);
                assert!(y >= r.0 - 1e-9 && y <= r.1 + 1e-9, "{f:?} rentang {x}");
                for (m, b, low) in &c { let z = m * x + b; assert!(if *low { y >= z - 1e-9 } else { y <= z + 1e-9 }, "{f:?} di {x}: {y} vs {z} ({low})"); }
            }
        }
    }
}
