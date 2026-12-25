//! Mesin optimasi AXIRO. Seluruh algoritme ditulis dari nol dari rumus di buku teks dan makalah
//! yang disebut di kepala tiap modul; tidak ada kode solver lain yang disalin atau ditautkan.
//!
//! | Masalah | Modul |
//! |---|---|
//! | LP kecil-menengah | [`simplex`] |
//! | LP, QP, SOCP cembung | [`ipm`] |
//! | LP sangat besar, akurasi sedang | [`pdhg`] |
//! | MILP | [`bnc`] |
//! | NLP mulus | [`nlp`] |
//! | Tak cembung tanpa turunan | [`meta`] |

pub mod sparse;
pub mod lu;
pub mod ipm;
pub mod psd;
pub mod simplex;
pub mod pdhg;
pub mod bnc;
pub mod complement;
pub mod nlp;
pub mod meta;
pub mod route;

pub const INF: f64 = f64::INFINITY;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status { Optimal, Feasible, Inaccurate, Infeasible, Unbounded, IterLimit, TimeLimit, Cutoff, Numerical }

/// min c'x  s.t.  A x <= b (atau == b bila `eq`),  lo <= x <= hi,  x_i bulat bila `int`.
#[derive(Clone, Debug, Default)]
pub struct Problem { pub c: Vec<f64>, pub a: sparse::Csc, pub b: Vec<f64>, pub eq: Vec<bool>, pub lo: Vec<f64>, pub hi: Vec<f64>, pub int: Vec<bool> }

impl Problem {
    pub fn n(&self) -> usize { self.c.len() }
    pub fn m(&self) -> usize { self.b.len() }
    pub fn objective(&self, x: &[f64]) -> f64 { sparse::dot(&self.c, x) }
    /// Pelanggaran kendala terbesar, relatif terhadap skala baris.
    pub fn violation(&self, x: &[f64]) -> f64 {
        let (mut r, mut sc) = (vec![0.0; self.m()], vec![1.0f64; self.m()]);
        for j in 0..self.n() { for (i, a) in self.a.col(j) { r[i] += a * x[j]; sc[i] = sc[i].max((a * x[j]).abs()); } }
        let mut v = 0.0f64;
        for i in 0..self.m() { let e = (r[i] - self.b[i]) / sc[i].max(self.b[i].abs()); v = v.max(if self.eq[i] { e.abs() } else { e }); }
        for j in 0..self.n() { let s = 1.0 + x[j].abs(); v = v.max((self.lo[j] - x[j]) / s).max((x[j] - self.hi[j]) / s); if self.int.get(j) == Some(&true) { v = v.max((x[j] - x[j].round()).abs()); } }
        v
    }
}

#[derive(Clone, Debug)]
pub struct Report { pub status: Status, pub obj: f64, pub bound: f64, pub x: Vec<f64>, pub iters: usize, pub nodes: usize, pub cuts: usize, pub engine: &'static str }

/// Antarmuka tunggal untuk semua mesin linear.
pub trait AxiroSolver {
    fn name(&self) -> &'static str;
    fn solve(&self, p: &Problem, time_limit: f64) -> Result<Report, String>;
}
pub struct Simplex;
pub struct InteriorPoint;
pub struct Pdhg;
pub struct BranchAndCut;

fn continuous(p: &Problem, who: &str) -> Result<(), String> {
    if p.int.iter().any(|b| *b) { Err(format!("mesin '{}' hanya untuk variabel kontinu; pakai 'bnc' untuk variabel bulat", who)) } else { Ok(()) }
}
impl AxiroSolver for Simplex {
    fn name(&self) -> &'static str { "axiro-simplex" }
    fn solve(&self, p: &Problem, tl: f64) -> Result<Report, String> {
        continuous(p, "simplex")?;
        let lp = simplex::Lp::new(p.c.clone(), p.a.clone(), p.b.clone(), &p.eq, &p.lo, &p.hi);
        let s = simplex::solve(&lp, None, &simplex::LpOpts { time_limit: tl, ..Default::default() });
        let mut x = s.x; x.truncate(p.n());
        Ok(Report { status: s.status, obj: s.obj, bound: s.obj, x, iters: s.iters, nodes: 0, cuts: 0, engine: self.name() })
    }
}
impl AxiroSolver for InteriorPoint {
    fn name(&self) -> &'static str { "axiro-ipm" }
    fn solve(&self, p: &Problem, tl: f64) -> Result<Report, String> {
        continuous(p, "ipm")?;
        let (mut t, mut b, n) = (vec![], vec![], p.n());
        let at = p.a.transpose();
        for want in [true, false] { for i in 0..p.m() { if p.eq[i] == want { for (j, v) in at.col(i) { t.push((b.len(), j, v)); } b.push(p.b[i]); } } }
        let ne = p.eq.iter().filter(|e| **e).count();
        for j in 0..n { if p.lo[j] > -1e20 { t.push((b.len(), j, -1.0)); b.push(-p.lo[j]); } if p.hi[j] < 1e20 { t.push((b.len(), j, 1.0)); b.push(p.hi[j]); } }
        let a = sparse::Csc::from_triplets(b.len(), n, &t);
        let cones = [ipm::Cone::Zero(ne), ipm::Cone::Nonneg(b.len() - ne)];
        let s = ipm::solve(&ipm::ConicQp { p: &sparse::Csc::zeros(n, n), q: &p.c, a: &a, b: &b, cones: &cones }, &ipm::Settings { time_limit: tl, ..Default::default() });
        Ok(Report { status: s.status, obj: s.obj, bound: s.obj_dual, x: s.x, iters: s.iters, nodes: 0, cuts: 0, engine: self.name() })
    }
}
impl AxiroSolver for Pdhg {
    fn name(&self) -> &'static str { "axiro-pdhg" }
    fn solve(&self, p: &Problem, tl: f64) -> Result<Report, String> {
        continuous(p, "pdhg")?;
        let s = pdhg::solve(p, &pdhg::Opts { time_limit: tl, ..Default::default() });
        Ok(Report { status: s.status, obj: s.obj, bound: s.obj_dual, x: s.x, iters: s.iters, nodes: 0, cuts: 0, engine: self.name() })
    }
}
impl AxiroSolver for BranchAndCut {
    fn name(&self) -> &'static str { "axiro-bnc" }
    fn solve(&self, p: &Problem, tl: f64) -> Result<Report, String> { Ok(bnc::solve(p, &bnc::Opts { time_limit: tl, ..Default::default() })) }
}

/// Pilih mesin dengan nama: `simplex`, `ipm`, `pdhg`, atau `bnc`.
pub fn engine(name: &str) -> Option<Box<dyn AxiroSolver>> {
    Some(match name { "simplex" => Box::new(Simplex), "ipm" => Box::new(InteriorPoint), "pdhg" => Box::new(Pdhg), "bnc" => Box::new(BranchAndCut), _ => return None })
}
