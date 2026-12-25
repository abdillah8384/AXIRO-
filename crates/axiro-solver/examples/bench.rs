//! Kecepatan dan ketepatan pada masalah acak: `cargo run --release --example bench`
use axiro_solver::{ipm::*, sparse::Csc, *};
use std::time::Instant;
struct R(u64);
impl R { fn u(&mut self) -> f64 { self.0 ^= self.0 << 13; self.0 ^= self.0 >> 7; self.0 ^= self.0 << 17; (self.0 >> 11) as f64 / (1u64 << 53) as f64 } fn i(&mut self, a: i64, b: i64) -> f64 { (a + (self.u() * (b - a + 1) as f64) as i64) as f64 } }
fn lp(n: usize, m: usize, k: usize, seed: u64) -> Problem {
    let mut r = R(seed);
    let mut t = vec![]; for i in 0..m { for _ in 0..k { t.push((i, (r.u() * n as f64) as usize, r.u() * 9.0 + 1.0)); } }
    Problem { c: (0..n).map(|_| -r.u() - 0.1).collect(), a: Csc::from_triplets(m, n, &t), b: (0..m).map(|_| 50.0 + 100.0 * r.u()).collect(), eq: vec![false; m], lo: vec![0.0; n], hi: vec![20.0; n], int: vec![] }
}
fn main() {
    for (n, m) in [(200, 150), (1000, 700), (3000, 2000), (10_000, 6_000)] {
        let p = lp(n, m, 8, 3);
        for e in ["simplex", "ipm", "pdhg"] { let t = Instant::now(); let s = engine(e).unwrap().solve(&p, 60.0).unwrap(); println!("LP {n}x{m} {e:8} {:?} obj={:.6} iter={} {:.3}s viol={:.1e}", s.status, s.obj, s.iters, t.elapsed().as_secs_f64(), p.violation(&s.x)); }
    }
    let mut r = R(9);
    for (n, m) in [(30, 1), (50, 5), (60, 20)] { // knapsack multidimensi
        let mut t = vec![]; for i in 0..m { for j in 0..n { t.push((i, j, r.i(5, 60))); } }
        let p = Problem { c: (0..n).map(|_| -r.i(10, 80)).collect(), a: Csc::from_triplets(m, n, &t), b: vec![n as f64 * 10.0; m], eq: vec![false; m], lo: vec![0.0; n], hi: vec![1.0; n], int: vec![true; n] };
        let t = Instant::now(); let s = BranchAndCut.solve(&p, 60.0).unwrap(); println!("MKP {n}x{m} {:?} obj={} bound={:.4} node={} cut={} {:.2}s", s.status, s.obj, s.bound, s.nodes, s.cuts, t.elapsed().as_secs_f64());
    }
    // Lokasi fasilitas berkapasitas
    let (f, c) = (15, 40); let id = |i: usize, j: usize| f + i * c + j; let n = f + f * c;
    let mut t = vec![]; let mut b = vec![]; let mut eq = vec![]; let mut cost = vec![0.0; n];
    let dem: Vec<f64> = (0..c).map(|_| r.i(5, 35)).collect();
    for i in 0..f { cost[i] = r.i(200, 500); for j in 0..c { cost[id(i, j)] = dem[j] * r.i(1, 20) * 0.5; } }
    for j in 0..c { for i in 0..f { t.push((b.len(), id(i, j), 1.0)); } b.push(1.0); eq.push(true); }
    for i in 0..f { for j in 0..c { t.push((b.len(), id(i, j), dem[j])); } t.push((b.len(), i, -160.0)); b.push(0.0); eq.push(false); }
    for i in 0..f { for j in 0..c { t.push((b.len(), id(i, j), 1.0)); t.push((b.len(), i, -1.0)); b.push(0.0); eq.push(false); } }
    let p = Problem { c: cost, a: Csc::from_triplets(b.len(), n, &t), b, eq, lo: vec![0.0; n], hi: vec![1.0; n], int: (0..n).map(|j| j < f).collect() };
    let t = Instant::now(); let s = BranchAndCut.solve(&p, 60.0).unwrap(); println!("CFL {f}x{c} {:?} obj={:.4} bound={:.4} node={} cut={} {:.2}s", s.status, s.obj, s.bound, s.nodes, s.cuts, t.elapsed().as_secs_f64());
    // QP portofolio padat
    for n in [100usize, 400] {
        let k = 20; let fmat: Vec<f64> = (0..n * k).map(|_| r.u() - 0.5).collect();
        let mut pt = vec![]; for j in 0..n { for i in 0..=j { let v: f64 = (0..k).map(|q| fmat[i * k + q] * fmat[j * k + q]).sum(); pt.push((i, j, v + if i == j { 0.1 } else { 0.0 })); } }
        let mut t: Vec<_> = (0..n).map(|j| (0, j, 1.0)).collect(); t.extend((0..n).map(|j| (1 + j, j, -1.0)));
        let mut b = vec![0.0; n + 1]; b[0] = 1.0; let q: Vec<f64> = (0..n).map(|_| -0.1 * r.u()).collect();
        let (pm, a) = (Csc::from_triplets(n, n, &pt), Csc::from_triplets(n + 1, n, &t));
        let t = Instant::now(); let s = solve(&ConicQp { p: &pm, q: &q, a: &a, b: &b, cones: &[Cone::Zero(1), Cone::Nonneg(n)] }, &Settings::default());
        println!("QP {n} {:?} obj={:.8} iter={} {:.3}s", s.status, s.obj, s.iters, t.elapsed().as_secs_f64());
    }
}
