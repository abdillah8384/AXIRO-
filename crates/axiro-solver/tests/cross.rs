//! Uji silang: tiap mesin dibandingkan dengan mesin lain, dengan enumerasi, dan dengan Clarabel
//! (pembanding luar yang hanya dipakai di sini).
use axiro_solver::ipm::{self, Cone, ConicQp, Settings};
use axiro_solver::sparse::Csc;
use axiro_solver::*;

struct R(u64);
impl R {
    fn n(&mut self) -> u64 { self.0 ^= self.0 << 13; self.0 ^= self.0 >> 7; self.0 ^= self.0 << 17; self.0 }
    fn u(&mut self) -> f64 { (self.n() >> 11) as f64 / (1u64 << 53) as f64 }
    fn r(&mut self, a: f64, b: f64) -> f64 { a + (b - a) * self.u() }
    fn i(&mut self, a: i64, b: i64) -> f64 { (a + (self.n() % (b - a + 1) as u64) as i64) as f64 }
}
/// LP acak yang pasti layak; terbatas karena c dibentuk dari titik dual.
fn lp(r: &mut R, n: usize, m: usize, dens: f64) -> Problem {
    let mut t = vec![];
    for i in 0..m { let mut any = false; for j in 0..n { if r.u() < dens { t.push((i, j, r.r(-5.0, 5.0))); any = true; } } if !any { t.push((i, r.n() as usize % n, 1.0)); } }
    let a = Csc::from_triplets(m, n, &t);
    let lo: Vec<f64> = (0..n).map(|_| match r.n() % 4 { 0 => -INF, _ => r.i(-3, 0) }).collect();
    let hi: Vec<f64> = (0..n).map(|j| match r.n() % 3 { 0 => INF, _ => lo[j].max(-3.0) + r.i(1, 6) }).collect();
    let x: Vec<f64> = (0..n).map(|j| if r.u() < 0.5 && lo[j].is_finite() { lo[j] } else { r.r(lo[j].max(-3.0), hi[j].min(6.0)) }).collect();
    let eq: Vec<bool> = (0..m).map(|_| r.u() < 0.3).collect();
    let mut b = vec![0.0; m]; a.mul_add(1.0, &x, &mut b);
    let y: Vec<f64> = (0..m).map(|i| if eq[i] { r.r(-2.0, 2.0) } else if r.u() < 0.5 { b[i] += r.r(0.0, 4.0); 0.0 } else { r.r(0.0, 2.0) }).collect();
    let mut c = vec![0.0; n]; a.tmul_add(-1.0, &y, &mut c);
    for j in 0..n { if x[j] == lo[j] { c[j] += r.r(0.0, 2.0); } }
    Problem { c, a, b, eq, lo, hi, int: vec![] }
}
fn clarabel_obj(p: &Csc, q: &[f64], a: &Csc, b: &[f64], cones: &[Cone]) -> (clarabel::solver::SolverStatus, f64) {
    use clarabel::{algebra::*, solver::*};
    let k = |m: &Csc| CscMatrix::new(m.m, m.n, m.p.clone(), m.i.clone(), m.x.clone());
    let c: Vec<SupportedConeT<f64>> = cones.iter().map(|c| match c { Cone::Psd(_) => unreachable!(), Cone::Zero(k) => ZeroConeT(*k), Cone::Nonneg(k) => NonnegativeConeT(*k), Cone::Soc(k) => SecondOrderConeT(*k) }).collect();
    let mut s = DefaultSolver::new(&k(p), q, &k(a), b, &c, DefaultSettings { verbose: false, ..Default::default() }).unwrap();
    s.solve();
    (s.solution.status, s.solution.obj_val)
}
fn near(a: f64, b: f64, t: f64) -> bool { (a - b).abs() <= t * (1.0 + a.abs().max(b.abs())) }

#[test]
fn lp_engines_agree() {
    let mut r = R(11);
    for k in 0..400 {
        let (n, m) = (1 + r.n() as usize % 25, 1 + r.n() as usize % 20);
        let d = if k % 2 == 0 { 0.3 } else { 0.9 };
        let p = lp(&mut r, n, m, d);
        let a = Simplex.solve(&p, 60.0).unwrap();
        let b = InteriorPoint.solve(&p, 60.0).unwrap();
        assert_eq!(a.status, Status::Optimal, "simplex kasus {k} n={n} m={m}");
        assert_eq!(b.status, Status::Optimal, "ipm kasus {k}");
        assert!(near(a.obj, b.obj, 1e-6), "kasus {k}: {} vs {}", a.obj, b.obj);
        assert!(p.violation(&a.x) < 1e-7, "kasus {k}: {}", p.violation(&a.x));
    }
}
#[test]
fn simplex_satisfies_kkt_on_larger_lps() {
    let mut r = R(5);
    for &(n, m, d) in &[(300, 200, 0.05), (400, 400, 0.02), (150, 300, 0.2), (1000, 600, 0.008)] {
        let p = lp(&mut r, n, m, d);
        let l = simplex::Lp::new(p.c.clone(), p.a.clone(), p.b.clone(), &p.eq, &p.lo, &p.hi);
        let s = simplex::solve(&l, None, &Default::default());
        assert_eq!(s.status, Status::Optimal, "{n}x{m}");
        let e = simplex::kkt_error(&l, &s);
        assert!(e < 1e-6, "{n}x{m}: {e}");
        assert!(near(s.obj, InteriorPoint.solve(&p, 60.0).unwrap().obj, 1e-6));
    }
}
#[test]
fn degenerate_transport_and_assignment() {
    let mut r = R(9);
    for _ in 0..20 {
        let n = 8;
        let mut t = vec![]; let mut c = vec![];
        for i in 0..n { for j in 0..n { t.push((i, i * n + j, 1.0)); t.push((n + j, i * n + j, 1.0)); c.push(r.i(1, 20)); } }
        let p = Problem { c, a: Csc::from_triplets(2 * n, n * n, &t), b: vec![1.0; 2 * n], eq: vec![true; 2 * n], lo: vec![0.0; n * n], hi: vec![INF; n * n], int: vec![] };
        let s = Simplex.solve(&p, 10.0).unwrap();
        assert_eq!(s.status, Status::Optimal);
        assert!(s.x.iter().all(|v| (v - v.round()).abs() < 1e-7), "titik sudut penugasan harus bulat");
        assert!(near(s.obj, InteriorPoint.solve(&p, 10.0).unwrap().obj, 1e-6));
    }
}
#[test]
fn infeasible_and_unbounded_are_reported() {
    let a = Csc::from_triplets(2, 1, &[(0, 0, 1.0), (1, 0, -1.0)]);
    let bad = Problem { c: vec![1.0], a: a.clone(), b: vec![1.0, -3.0], eq: vec![false; 2], lo: vec![-INF], hi: vec![INF], int: vec![] };
    let un = Problem { c: vec![-1.0, 0.0], a: Csc::from_triplets(1, 2, &[(0, 0, 1.0), (0, 1, -1.0)]), b: vec![1.0], eq: vec![false], lo: vec![0.0; 2], hi: vec![INF; 2], int: vec![] };
    for s in [&Simplex as &dyn AxiroSolver, &InteriorPoint, &BranchAndCut] {
        assert_eq!(s.solve(&bad, 5.0).unwrap().status, Status::Infeasible, "{}", s.name());
        assert_eq!(s.solve(&un, 5.0).unwrap().status, Status::Unbounded, "{}", s.name());
    }
    let mut r = R(21);
    for k in 0..60 { // baris yang saling bertentangan disisipkan ke LP acak
        let mut p = lp(&mut r, 10, 6, 0.6);
        let mut t = vec![]; for j in 0..10 { for (i, v) in p.a.col(j) { t.push((i, j, v)); } }
        for j in 0..10 { let v = r.r(-2.0, 2.0); t.push((6, j, v)); t.push((7, j, -v)); }
        p.a = Csc::from_triplets(8, 10, &t); p.b.extend([1.0, -1.5]); p.eq.extend([false; 2]);
        for s in [&Simplex as &dyn AxiroSolver, &InteriorPoint] { assert_eq!(s.solve(&p, 5.0).unwrap().status, Status::Infeasible, "{} {k}", s.name()); }
    }
}
#[test]
fn conic_qp_matches_clarabel() {
    let mut r = R(33);
    let mut seen = 0;
    for k in 0..600 {
        let n = 2 + r.n() as usize % 12;
        let (ne, ni, ns) = (r.n() as usize % (n / 2 + 1), r.n() as usize % 15, r.n() as usize % 4);
        let mut cones = vec![Cone::Zero(ne), Cone::Nonneg(ni)];
        let dims: Vec<usize> = (0..ns).map(|_| 1 + r.n() as usize % 5).collect();
        cones.extend(dims.iter().map(|d| Cone::Soc(*d)));
        let m = ne + ni + dims.iter().sum::<usize>();
        let mut t = vec![]; for i in 0..m { for j in 0..n { if r.u() < 0.6 { t.push((i, j, r.r(-3.0, 3.0))); } } }
        let a = Csc::from_triplets(m, n, &t);
        let x: Vec<f64> = (0..n).map(|_| r.r(-2.0, 2.0)).collect();
        // s layak
        let mut s = vec![0.0; ne]; for _ in 0..ni { s.push(r.r(0.0, 3.0)); }
        for d in &dims { let v: Vec<f64> = (1..*d).map(|_| r.r(-1.0, 1.0)).collect(); s.push(v.iter().map(|v| v * v).sum::<f64>().sqrt() + r.r(0.0, 1.0)); s.extend(v); }
        let mut b = s; a.mul_add(1.0, &x, &mut b);
        let rk = r.n() as usize % (n + 1);
        let mut pd = vec![0.0; n * n];
        for _ in 0..rk { let v: Vec<f64> = (0..n).map(|_| r.r(-1.0, 1.0)).collect(); for i in 0..n { for j in 0..n { pd[i * n + j] += v[i] * v[j]; } } }
        let mut pt = vec![]; for j in 0..n { for i in 0..=j { if pd[i * n + j] != 0.0 { pt.push((i, j, pd[i * n + j])); } } }
        let p = Csc::from_triplets(n, n, &pt);
        let q: Vec<f64> = (0..n).map(|_| r.r(-2.0, 2.0)).collect();
        let (st, obj) = clarabel_obj(&p, &q, &a, &b, &cones);

        let s = ipm::solve(&ConicQp { p: &p, q: &q, a: &a, b: &b, cones: &cones }, &Settings::default());
        use clarabel::solver::SolverStatus as C;
        match st {
            C::Solved => { seen += 1; assert_eq!(s.status, Status::Optimal, "kasus {k}"); assert!(near(s.obj, obj, 1e-5), "kasus {k}: {} vs {}", s.obj, obj); }
            C::DualInfeasible => assert_eq!(s.status, Status::Unbounded, "kasus {k}"),
            // Soal dibentuk dari titik layak, jadi "infeasible" dari pihak mana pun pasti salah
            _ if s.status == Status::Infeasible => panic!("kasus {k}: dinyatakan tak layak padahal layak"),
            _ => {}
        }
    }
    assert!(seen > 100, "{seen}");
}
#[test]
fn milp_matches_enumeration() {
    let mut r = R(77);
    for k in 0..400 {
        let (n, m) = (2 + r.n() as usize % 5, 1 + r.n() as usize % 5);
        let mut t = vec![]; for i in 0..m { for j in 0..n { let v = r.i(-6, 9); if v != 0.0 { t.push((i, j, v)); } } }
        let a = Csc::from_triplets(m, n, &t);
        let eq: Vec<bool> = (0..m).map(|i| i == 0 && k % 5 == 0).collect();
        let b: Vec<f64> = (0..m).map(|_| r.i(0, 18)).collect();
        let hi: Vec<f64> = (0..n).map(|_| r.i(1, 4)).collect();
        let c: Vec<f64> = (0..n).map(|_| if k % 3 == 0 { r.r(-9.0, 5.0) } else { r.i(-9, 5) }).collect();
        let p = Problem { c, a, b, eq, lo: vec![0.0; n], hi: hi.clone(), int: vec![true; n] };
        let mut best = INF;
        let mut x = vec![0.0; n];
        'e: loop {
            if p.violation(&x) < 1e-9 { best = best.min(p.objective(&x)); }
            for j in 0..n { if x[j] < hi[j] { x[j] += 1.0; continue 'e; } x[j] = 0.0; }
            break;
        }
        let s = BranchAndCut.solve(&p, 30.0).unwrap();
        if best == INF { assert_eq!(s.status, Status::Infeasible, "kasus {k}"); } else { assert_eq!(s.status, Status::Optimal, "kasus {k}"); assert!(near(s.obj, best, 1e-7), "kasus {k}: {} vs {best} (potongan {})", s.obj, s.cuts); }
    }
}
/// Campuran bulat-kontinu: enumerasi bagian bulat, LP untuk sisanya. Menangkap potongan yang keliru.
#[test]
fn mixed_milp_matches_enumeration() {
    let mut r = R(123);
    for k in 0..200 {
        let (ni, nc, m) = (3 + r.n() as usize % 3, 1 + r.n() as usize % 4, 2 + r.n() as usize % 4);
        let n = ni + nc;
        let mut t = vec![]; for i in 0..m { for j in 0..n { t.push((i, j, r.r(-4.0, 7.0))); } }
        let mut p = Problem { c: (0..n).map(|_| r.r(-8.0, 4.0)).collect(), a: Csc::from_triplets(m, n, &t), b: (0..m).map(|_| r.r(1.0, 15.0)).collect(), eq: vec![false; m],
            lo: (0..n).map(|_| r.i(-1, 0)).collect(), hi: (0..n).map(|_| r.i(1, 3)).collect(), int: (0..n).map(|j| j < ni).collect() };
        p.eq[0] = k % 4 == 0;
        let mut q = p.clone(); q.int = vec![];
        let mut best = INF;
        let mut x: Vec<f64> = p.lo[..ni].to_vec();
        'e: loop {
            q.lo[..ni].copy_from_slice(&x); q.hi[..ni].copy_from_slice(&x);
            let s = Simplex.solve(&q, 5.0).unwrap();
            if s.status == Status::Optimal { best = best.min(s.obj); }
            for j in 0..ni { if x[j] < p.hi[j] { x[j] += 1.0; continue 'e; } x[j] = p.lo[j]; }
            break;
        }
        let s = BranchAndCut.solve(&p, 30.0).unwrap();
        if best == INF { assert_eq!(s.status, Status::Infeasible, "kasus {k}"); } else { assert_eq!(s.status, Status::Optimal, "kasus {k}"); assert!(near(s.obj, best, 1e-6), "kasus {k}: {} vs {best}, potongan {}", s.obj, s.cuts); }
    }
}
#[test]
fn pdhg_reaches_moderate_accuracy() {
    let mut r = R(4);
    for k in 0..15 {
        let p = lp(&mut r, 40, 25, 0.3);
        let s = Pdhg.solve(&p, 20.0).unwrap();
        assert_eq!(s.status, Status::Optimal, "kasus {k} iterasi {}", s.iters);
        assert!(near(s.obj, Simplex.solve(&p, 5.0).unwrap().obj, 1e-4), "kasus {k}");
    }
}
#[test]
fn sqp_solves_classic_problems() {
    // Hock-Schittkowski 71: optimum 17.0140173
    let f = |x: &[f64], _: bool| nlp::Eval {
        f: x[0] * x[3] * (x[0] + x[1] + x[2]) + x[2],
        g: vec![x[3] * (2.0 * x[0] + x[1] + x[2]), x[0] * x[3], x[0] * x[3] + 1.0, x[0] * (x[0] + x[1] + x[2])],
        c: vec![25.0 - x[0] * x[1] * x[2] * x[3], x.iter().map(|v| v * v).sum::<f64>() - 40.0],
        j: vec![-x[1] * x[2] * x[3], -x[0] * x[2] * x[3], -x[0] * x[1] * x[3], -x[0] * x[1] * x[2], 2.0 * x[0], 2.0 * x[1], 2.0 * x[2], 2.0 * x[3]],
    };
    let s = nlp::sqp(&f, &[false, true], &[1.0, 5.0, 5.0, 1.0], &[1.0; 4], &[5.0; 4], &Default::default());
    assert_eq!(s.status, Status::Optimal);
    assert!((s.f - 17.0140173).abs() < 1e-6 && s.viol < 1e-7, "{s:?}");
    // Rosenbrock berbatas: x <= 0.5 -> optimum (0.5, 0.25)
    let g = |x: &[f64]| { let t = x[1] - x[0] * x[0]; ((1.0 - x[0]).powi(2) + 100.0 * t * t, vec![-2.0 * (1.0 - x[0]) - 400.0 * x[0] * t, 200.0 * t]) };
    let s = nlp::lbfgsb(&g, &[-1.2, 1.0], &[-INF, -INF], &[0.5, INF], &Default::default());
    assert!((s.x[0] - 0.5).abs() < 1e-7 && (s.x[1] - 0.25).abs() < 1e-5, "{s:?}");
}
#[test]
fn metaheuristics_find_known_optima() {
    let ras = |x: &[f64]| (x.iter().map(|v| v * v - 10.0 * (std::f64::consts::TAU * v).cos() + 10.0).sum::<f64>(), 0.0);
    let s = meta::minimize(&ras, &[-5.12; 6], &[5.12; 6], &meta::Opts { iters: 1500, ..Default::default() }).unwrap();
    assert!(s.f < 1e-8, "{}", s.f);
    // min x+y dengan x*y >= 4 di [0,10]^2 -> 4
    let c = |x: &[f64]| (x[0] + x[1], (4.0 - x[0] * x[1]).max(0.0));
    for m in [meta::Method::De, meta::Method::Pso] {
        let s = meta::minimize(&c, &[0.0; 2], &[10.0; 2], &meta::Opts { method: m, iters: 800, ..Default::default() }).unwrap();
        assert!((s.f - 4.0).abs() < 1e-4 && s.viol < 1e-8, "{m:?} {s:?}");
    }
}
#[test]
fn router_picks_expected_engine() {
    use route::Signature as S;
    let b = S { levels: 1, n: 100, m: 50, nnz: 500, ..Default::default() };
    assert_eq!(b.route().0, "simplex");
    assert_eq!(S { quad: 3, ..b.clone() }.route().0, "ipm");
    assert_eq!(S { n_int: 5, ..b.clone() }.route().0, "bnc");
    assert_eq!(S { n_int: 5, quad: 1, ..b.clone() }.route().0, "exact");
    assert_eq!(S { nnz: 9_000_000, n: 1_000_000, m: 500_000, ..b.clone() }.route().0, "pdhg");
    assert_eq!(S { bilinear: 2, ..b }.class(), "NLP bilinear (tak cembung)");
}
