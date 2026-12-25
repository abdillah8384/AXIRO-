//! Pencarian global tanpa turunan pada kotak berbatas: evolusi diferensial dan kawanan partikel.
//! Heuristik: tidak pernah membuktikan optimum global.
//!
//! Rujukan: Storn & Price, J. Global Optim. 11 (1997); Zhang & Sanderson, IEEE Trans. Evol. Comput. 13 (2009);
//! Clerc & Kennedy, IEEE Trans. Evol. Comput. 6 (2002); Deb, Comput. Methods Appl. Mech. Eng. 186 (2000).

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Method { De, Pso }
#[derive(Clone, Copy, Debug)]
pub struct Opts { pub method: Method, pub pop: usize, pub iters: usize, pub seed: u64 }
impl Default for Opts { fn default() -> Self { Opts { method: Method::De, pop: 0, iters: 1000, seed: 1 } } }
#[derive(Clone, Debug)]
pub struct Solution { pub x: Vec<f64>, pub f: f64, pub viol: f64, pub history: Vec<f64>, pub evals: usize }

/// SplitMix64: hasil sama untuk benih yang sama, berapa pun jumlah utas.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 { self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15); let mut z = self.0; z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9); z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB); z ^ (z >> 31) }
    fn u(&mut self) -> f64 { (self.next() >> 11) as f64 / (1u64 << 53) as f64 }
    fn below(&mut self, n: usize) -> usize { (self.u() * n as f64) as usize % n }
    fn norm(&mut self) -> f64 { (-2.0 * (1.0 - self.u()).ln()).sqrt() * (std::f64::consts::TAU * self.u()).cos() }
    fn cauchy(&mut self) -> f64 { (std::f64::consts::PI * (self.u() - 0.5)).tan() }
}

fn eval_all(f: &(dyn Fn(&[f64]) -> (f64, f64) + Sync), xs: &[Vec<f64>]) -> Vec<(f64, f64)> {
    let g = |x: &Vec<f64>| { let (v, c) = f(x); (if v.is_finite() { v } else { f64::MAX }, if c.is_finite() { c.max(0.0) } else { f64::MAX }) };
    #[cfg(feature = "parallel")]
    { use rayon::prelude::*; return xs.par_iter().map(g).collect(); }
    #[cfg(not(feature = "parallel"))]
    xs.iter().map(g).collect()
}
/// Aturan Deb: titik layak mengalahkan yang tak layak; sesama tak layak dibandingkan pelanggarannya.
fn better(a: (f64, f64), b: (f64, f64)) -> bool {
    let t = 1e-9;
    match (a.1 <= t, b.1 <= t) { (true, true) => a.0 <= b.0, (true, false) => true, (false, true) => false, _ => a.1 <= b.1 }
}

/// `f(x)` mengembalikan (nilai tujuan, pelanggaran kendala >= 0). Semua batas harus hingga.
pub fn minimize(f: &(dyn Fn(&[f64]) -> (f64, f64) + Sync), lo: &[f64], hi: &[f64], o: &Opts) -> Result<Solution, String> {
    let n = lo.len();
    if n == 0 || lo.iter().zip(hi).any(|(a, b)| !(a.is_finite() && b.is_finite() && a <= b)) { return Err("pencarian global butuh batas bawah dan atas yang hingga untuk semua variabel".into()); }
    let np = if o.pop > 0 { o.pop.max(5) } else { (10 * n).clamp(30, 200) };
    let mut r = Rng(o.seed);
    let mut x: Vec<Vec<f64>> = (0..np).map(|_| (0..n).map(|j| lo[j] + r.u() * (hi[j] - lo[j])).collect()).collect();
    let mut v = eval_all(f, &x);
    let mut evals = np;
    let mut ib = (1..np).fold(0, |b, i| if better(v[i], v[b]) { i } else { b });
    let mut hist = vec![v[ib].0];
    match o.method {
        Method::De => {
            // current-to-pbest/1 dengan F dan CR yang menyesuaikan diri, serta arsip
            let (mut mf, mut mcr) = (0.5, 0.5);
            let mut arch: Vec<Vec<f64>> = vec![];
            for _ in 0..o.iters {
                let mut ord: Vec<usize> = (0..np).collect();
                ord.sort_by(|&a, &b| if better(v[a], v[b]) { if better(v[b], v[a]) { std::cmp::Ordering::Equal } else { std::cmp::Ordering::Less } } else { std::cmp::Ordering::Greater });
                let top = (np / 10).max(2);
                let mut par = Vec::with_capacity(np);
                let tr: Vec<Vec<f64>> = (0..np).map(|i| {
                    let cr = (mcr + 0.1 * r.norm()).clamp(0.0, 1.0);
                    let fs = loop { let q = mf + 0.1 * r.cauchy(); if q > 0.0 { break q.min(1.0); } };
                    par.push((fs, cr));
                    let pb = ord[r.below(top)];
                    let a = loop { let a = r.below(np); if a != i { break a; } };
                    let b = loop { let b = r.below(np + arch.len()); if b != i && b != a { break b; } };
                    let xb = if b < np { &x[b] } else { &arch[b - np] };
                    let jr = r.below(n);
                    (0..n).map(|j| if j == jr || r.u() < cr {
                        let t = x[i][j] + fs * (x[pb][j] - x[i][j]) + fs * (x[a][j] - xb[j]);
                        if t < lo[j] { 0.5 * (lo[j] + x[i][j]) } else if t > hi[j] { 0.5 * (hi[j] + x[i][j]) } else { t }
                    } else { x[i][j] }).collect()
                }).collect();
                let w = eval_all(f, &tr);
                evals += np;
                let (mut sf, mut sf2, mut sc, mut k) = (0.0, 0.0, 0.0, 0.0);
                for (i, t) in tr.into_iter().enumerate() {
                    if better(w[i], v[i]) {
                        if w[i] != v[i] { sf += par[i].0; sf2 += par[i].0 * par[i].0; sc += par[i].1; k += 1.0; if arch.len() < np { arch.push(x[i].clone()); } else { let q = r.below(np); arch[q] = x[i].clone(); } }
                        x[i] = t; v[i] = w[i];
                        if better(v[i], v[ib]) { ib = i; }
                    }
                }
                if k > 0.0 { mf = 0.9 * mf + 0.1 * sf2 / sf; mcr = 0.9 * mcr + 0.1 * sc / k; }
                hist.push(v[ib].0);
                let (a, b) = v.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |m, q| (m.0.min(q.0), m.1.max(q.0)));
                if v.iter().all(|q| q.1 <= 1e-9) && b - a <= 1e-14 * (1.0 + a.abs()) { break; }
            }
            Ok(Solution { x: x[ib].clone(), f: v[ib].0, viol: v[ib].1, history: hist, evals })
        }
        Method::Pso => {
            let (w, c) = (0.7298, 1.49618);
            let mut vel: Vec<Vec<f64>> = (0..np).map(|_| (0..n).map(|j| (r.u() - 0.5) * 0.2 * (hi[j] - lo[j])).collect()).collect();
            let (mut p, mut pv) = (x.clone(), v.clone());
            for _ in 0..o.iters {
                for i in 0..np {
                    // Tetangga cincin: lebih lambat menyempit daripada satu pemimpin global
                    let g = [(i + np - 1) % np, i, (i + 1) % np].into_iter().fold(i, |b, k| if better(pv[k], pv[b]) { k } else { b });
                    for j in 0..n {
                        vel[i][j] = w * vel[i][j] + c * r.u() * (p[i][j] - x[i][j]) + c * r.u() * (p[g][j] - x[i][j]);
                        x[i][j] += vel[i][j];
                        if x[i][j] < lo[j] { x[i][j] = lo[j]; vel[i][j] *= -0.5; } else if x[i][j] > hi[j] { x[i][j] = hi[j]; vel[i][j] *= -0.5; }
                    }
                }
                v = eval_all(f, &x);
                evals += np;
                for i in 0..np { if better(v[i], pv[i]) { pv[i] = v[i]; p[i] = x[i].clone(); } if better(pv[i], pv[ib]) { ib = i; } }
                hist.push(pv[ib].0);
            }
            Ok(Solution { x: p[ib].clone(), f: pv[ib].0, viol: pv[ib].1, history: hist, evals })
        }
    }
}
