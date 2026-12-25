//! Branch-and-bound global terpadu: integer + komplementaritas (tanpa Big-M) + spasial McCormick.
//!
//! Pemilihan cabang komplementaritas memakai aturan `axiro_solver::complement::select_branch_pair`.

use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::time::Instant;

use axiro_solver::complement::{select_branch_pair, PairStatus};

use super::nlp;
use super::program::{Program, St, INF};

#[derive(Clone, Debug)]
pub struct Opts {
    pub time_limit: f64,
    pub max_nodes: usize,
    pub rel_gap: f64,
    pub abs_gap: f64,
    /// Selisih relatif yang diminta dari solver terpasang
    pub gap: f64,
    /// Titik awal; NaN berarti tidak diketahui
    pub start: Vec<f64>,
}

impl Default for Opts {
    fn default() -> Self { Self { time_limit: 60.0, max_nodes: 200_000, rel_gap: 1e-6, abs_gap: 1e-7, gap: 1e-4, start: vec![] } }
}

#[derive(Clone)]
pub struct Sol { pub st: St, pub obj: f64, pub bound: f64, pub x: Vec<f64>, pub nodes: usize }

struct Node { lo: Vec<f64>, hi: Vec<f64>, st: Vec<PairStatus>, lb: f64, depth: usize }

impl PartialEq for Node { fn eq(&self, o: &Self) -> bool { self.cmp(o) == Ordering::Equal } }
impl Eq for Node {}
impl PartialOrd for Node { fn partial_cmp(&self, o: &Self) -> Option<Ordering> { Some(self.cmp(o)) } }
impl Ord for Node {
    fn cmp(&self, o: &Self) -> Ordering {
        o.lb.total_cmp(&self.lb).then_with(|| self.depth.cmp(&o.depth))
    }
}

const INT_TOL: f64 = 1e-6;
const FEAS_TOL: f64 = 1e-6;

/// Bulatkan titik relaksasi ke pola diskret terdekat lalu selesaikan ulang bagian kontinunya.
fn repair(p: &Program, nd: &Node, x: &[f64], tlim: f64) -> Option<(f64, Vec<f64>)> {
    if !p.nls.is_empty() { return nlp::local(p, x, &nd.lo, &nd.hi, 200); }
    let (mut lo, mut hi, mut st) = (nd.lo.clone(), nd.hi.clone(), nd.st.clone());
    for i in 0..p.n() {
        if p.int[i] { let v = x[i].round().clamp(lo[i], hi[i]); lo[i] = v; hi[i] = v; }
    }
    for b in p.bilins.iter().filter(|b| b.branch) {
        // Tetapkan salah satu operan -> w = x*y menjadi linear dan McCormick eksak.
        // Integer didahulukan karena sudah dibulatkan di atas.
        if hi[b.x] - lo[b.x] > 1e-11 && hi[b.y] - lo[b.y] > 1e-11 {
            let v = x[b.x].clamp(lo[b.x], hi[b.x]);
            lo[b.x] = v;
            hi[b.x] = v;
        }
    }
    for (k, pr) in p.pairs.iter().enumerate() {
        if st[k] == PairStatus::Active {
            st[k] = if pr.p.eval(x) <= pr.q.eval(x) { PairStatus::PrimalZero } else { PairStatus::DualZero };
        }
    }
    let s = p.solve_node(&lo, &hi, &st, tlim);
    if s.st != St::Optimal { return None; }
    let mut z = s.x;
    for i in 0..p.n() { if p.int[i] { z[i] = z[i].round(); } }
    if p.violation(&z) > FEAS_TOL * 10.0 { return None; }
    Some((p.eval_obj(&z), z))
}

pub fn solve(p: &Program, pre: &[PairStatus], o: &Opts) -> Result<Sol, String> {
    let t0 = Instant::now();
    let left = || o.time_limit - t0.elapsed().as_secs_f64();
    let curved = !p.nls.is_empty() || p.bilins.iter().any(|b| b.branch);
    let (mut lo0, mut hi0) = (p.lo.clone(), p.hi.clone());
    if curved && !nlp::tighten(p, &mut lo0, &mut hi0, 30) { return Ok(Sol { st: St::Infeasible, obj: INF, bound: INF, x: vec![], nodes: 1 }); }
    let mut st0 = pre.to_vec();
    st0.resize(p.pairs.len(), PairStatus::Active);

    let (mut inc, mut best): (f64, Vec<f64>) = (INF, Vec::new());
    let mut heap = BinaryHeap::new();
    // Titik awal pengguna, lalu beberapa pencarian lokal dari titik yang tersebar
    let mut found = false;
    if curved || o.start.iter().any(|v| v.is_finite()) {
        let mid = |i: usize, u: f64| { let (l, h) = (lo0[i], hi0[i]); if l.is_finite() && h.is_finite() { l + u * (h - l) } else if l.is_finite() { l + 2.0 * u } else if h.is_finite() { h - 2.0 * u } else { 4.0 * u - 2.0 } };
        let mut starts: Vec<Vec<f64>> = vec![];
        if o.start.len() <= p.n() && o.start.iter().any(|v| v.is_finite()) { starts.push((0..p.n()).map(|i| o.start.get(i).copied().filter(|v| v.is_finite()).unwrap_or_else(|| mid(i, 0.5))).collect()); }
        if curved {
            starts.push((0..p.n()).map(|i| 0f64.clamp(lo0[i], hi0[i]) + if lo0[i] < 0.0 && hi0[i] > 0.0 { 1e-3 } else { 0.0 }).collect());
            starts.push((0..p.n()).map(|i| mid(i, 0.5)).collect());
            for k in 1..=6u64 { starts.push((0..p.n()).map(|i| { let mut r = (i as u64 + 1).wrapping_mul(0x9E3779B97F4A7C15).wrapping_add(k.wrapping_mul(0xD1B54A32D192ED03)); r ^= r >> 31; r = r.wrapping_mul(0xBF58476D1CE4E5B9); r ^= r >> 29; mid(i, (r % 10_000) as f64 / 1e4) }).collect()); }
        }
        for (k, s) in starts.iter().enumerate() {
            if k > 1 && left() < 0.7 * o.time_limit { break; }
            if let Some((v, z)) = nlp::local(p, s, &lo0, &hi0, 300) { found = true; if v < inc { inc = v; best = z; } }
        }
        // Tanpa batas: bila tujuan terus turun ketika kotak diperbesar, masalahnya memang tak terbatas
        if curved && (0..p.n()).any(|i| !lo0[i].is_finite() || !hi0[i].is_finite()) {
            let boxed = |r: f64| -> f64 {
                let (l, h): (Vec<f64>, Vec<f64>) = (0..p.n()).map(|i| (lo0[i].max(-r).min(hi0[i]), hi0[i].min(r).max(lo0[i]))).unzip();
                let mut v = INF;
                for k in 0..3u64 { let s: Vec<f64> = (0..p.n()).map(|i| { let q = (((i as u64 * 7 + k * 13 + 3) % 10) as f64 + 0.5) / 10.0; l[i] + q * (h[i] - l[i]) }).collect(); if let Some((f, _)) = nlp::local(p, &s, &l, &h, 200) { v = v.min(f); } }
                v
            };
            let (a, b) = (boxed(1e2), boxed(1e4));
            if b < -1e3 && b < 10.0 * a.min(0.0) - 1.0 && (inc == INF || b < inc - 1e2 * (1.0 + inc.abs())) { return Ok(Sol { st: St::Unbounded, obj: -INF, bound: -INF, x: vec![], nodes: 1 }); }
        }
        if inc < -1e13 { return Ok(Sol { st: St::Unbounded, obj: -INF, bound: -INF, x: vec![], nodes: 1 }); }
    }
    heap.push(Node { lo: lo0.clone(), hi: hi0.clone(), st: st0, lb: -INF, depth: 0 });
    let mut nodes = 0usize;
    let mut lost = INF; // batas bawah node yang gagal diselesaikan secara numerik
    let mut open_lb = INF;
    let mut stopped = false;
    let tol = |inc: f64| o.abs_gap.max(o.rel_gap * inc.abs());

    while let Some(mut nd) = heap.pop() {
        if inc.is_finite() && nd.lb >= inc - tol(inc) { break; }
        if nodes >= o.max_nodes || left() <= 0.0 {
            open_lb = nd.lb;
            stopped = true;
            break;
        }
        nodes += 1;
        if curved && nd.depth > 0 && !nlp::tighten(p, &mut nd.lo, &mut nd.hi, 4) { continue; }
        let r = p.solve_node(&nd.lo, &nd.hi, &nd.st, left());
        let discrete_left = p.is_discrete();
        let (lb, x) = match r.st {
            St::Infeasible => continue,
            St::Optimal => (r.obj.max(nd.lb), Some(r.x)),
            St::Unbounded => {
                // Sertifikat dual tidak menjamin kelayakan primal; periksa dulu.
                let mut z = p.clone();
                z.obj = Default::default();
                z.quad.clear();
                if z.solve_node(&nd.lo, &nd.hi, &nd.st, left()).st == St::Infeasible { continue; }
                if !discrete_left {
                    return Ok(Sol { st: St::Unbounded, obj: -INF, bound: -INF, x: vec![], nodes });
                }
                (nd.lb, None)
            }
            _ => (nd.lb, None),
        };
        if inc.is_finite() && lb >= inc - tol(inc) { continue; }

        // --- pilih cabang ---
        enum Br { Int(usize, f64), Pair(usize), Spat(usize, f64) }
        let mut br: Option<Br> = None;
        if let Some(x) = &x {
            let mut worst = INT_TOL;
            for i in 0..p.n() {
                if p.int[i] && nd.hi[i] - nd.lo[i] > 0.5 {
                    let f = (x[i] - x[i].round()).abs();
                    if f > worst { worst = f; br = Some(Br::Int(i, x[i])); }
                }
            }
            if br.is_none() && !p.pairs.is_empty() {
                let primal_slacks: Vec<f64> = p.pairs.iter().map(|q| q.p.eval(x).max(0.0)).collect();
                let dual_lambdas: Vec<f64> = p.pairs.iter().map(|q| q.q.eval(x).max(0.0)).collect();
                br = select_branch_pair(&nd.st, &primal_slacks, &dual_lambdas, 1e-9).map(Br::Pair);
            }
            if br.is_none() {
                let mut worst = FEAS_TOL * 0.1;
                for q in &p.nls {
                    let i = q.x;
                    let w = q.f.eval(x[i].clamp(nd.lo[i], nd.hi[i]));
                    let v = if w.is_finite() { (x[q.t] - w).abs() / (1.0 + w.abs()) } else { INF };
                    if v <= worst { continue; }
                    let (l, h) = (nd.lo[i], nd.hi[i]);
                    if h - l <= 1e-9 { continue; }
                    let at = if l.is_finite() && h.is_finite() { (0.7 * x[i] + 0.15 * (l + h)).clamp(l + 0.1 * (h - l), h - 0.1 * (h - l)) } else if l.is_finite() { x[i].max(l + 1.0) } else if h.is_finite() { x[i].min(h - 1.0) } else { x[i] };
                    worst = v;
                    br = Some(if p.int[i] { Br::Int(i, at) } else { Br::Spat(i, at) });
                }
                for b in p.bilins.iter().filter(|b| b.branch) {
                    let w = x[b.x] * x[b.y];
                    let v = (x[b.w] - w).abs() / (1.0 + w.abs());
                    if v <= worst { continue; }
                    let rel = |i: usize| { let w = nd.hi[i] - nd.lo[i]; if w.is_finite() { w / (hi0[i] - lo0[i]).max(1e-12) } else { 2.0 } };
                    let i = if rel(b.x) >= rel(b.y) { b.x } else { b.y };
                    let wd = nd.hi[i] - nd.lo[i];
                    if wd <= 1e-9 { continue; }
                    worst = v;
                    if !wd.is_finite() { let at = if nd.lo[i].is_finite() { x[i].max(nd.lo[i] + 1.0) } else if nd.hi[i].is_finite() { x[i].min(nd.hi[i] - 1.0) } else { x[i] }; br = Some(if p.int[i] { Br::Int(i, at) } else { Br::Spat(i, at) }); continue; }
                    let mid = 0.5 * (nd.lo[i] + nd.hi[i]);
                    let at = (0.7 * x[i] + 0.3 * mid).clamp(nd.lo[i] + 0.1 * wd, nd.hi[i] - 0.1 * wd);
                    br = Some(if p.int[i] { Br::Int(i, at) } else { Br::Spat(i, at) });
                }
            }
            // Titik kandidat: perbaiki lalu verifikasi terhadap kendala asli.
            if br.is_none() || nodes <= 20 || nodes % 8 == 0 {
                let mut val = INF;
                let mut cand: Vec<(f64, Vec<f64>)> = Vec::new();
                if !p.is_discrete() {
                    cand.push((lb, x.clone()));
                } else {
                    cand.extend(repair(p, &nd, x, left()));
                    if cand.iter().all(|c| c.0 > lb + tol(lb)) && p.violation(x) <= FEAS_TOL { cand.push((p.eval_obj(x), x.clone())); }
                }
                for (v, z) in cand {
                    val = val.min(v);
                    if v < inc { inc = v; best = z; found = true; }
                }
                // Node daun yang nilainya tidak mencapai batas bawahnya tidak boleh hilang diam-diam.
                if br.is_none() && val > lb + tol(lb) { lost = lost.min(lb); }
            }
            if br.is_none() { continue; }
        } else {
            // Relaksasi tak terbatas / gagal numerik: tetap bercabang pada pasangan/integer pertama yang bebas.
            if let Some(k) = nd.st.iter().position(|s| *s == PairStatus::Active) { br = Some(Br::Pair(k)); }
            else if let Some(i) = (0..p.n()).find(|&i| p.int[i] && nd.hi[i] - nd.lo[i] > 0.5 && nd.hi[i].is_finite() && nd.lo[i].is_finite()) {
                br = Some(Br::Int(i, 0.5 * (nd.lo[i] + nd.hi[i])));
            }
            if br.is_none() && curved {
                // Relaksasi tak terbatas: belah variabel nonlinear dengan selang terlebar
                let wide = p.nls.iter().map(|q| q.x).chain(p.bilins.iter().filter(|b| b.branch).flat_map(|b| [b.x, b.y])).filter(|&i| nd.hi[i] - nd.lo[i] > 1e-3 && nd.depth < 40).max_by(|a, b| (nd.hi[*a] - nd.lo[*a]).total_cmp(&(nd.hi[*b] - nd.lo[*b])));
                match wide { Some(i) => { let (l, h) = (nd.lo[i], nd.hi[i]); br = Some(Br::Spat(i, if l.is_finite() && h.is_finite() { 0.5 * (l + h) } else if l.is_finite() { l.max(0.0) * 2.0 + 1.0 } else if h.is_finite() { h.min(0.0) * 2.0 - 1.0 } else { 0.0 })); } None => { lost = -INF; continue; } }
                if lost == -INF { continue; }
            }
            if br.is_none() {
                if r.st == St::Unbounded {
                    return Ok(Sol { st: St::Unbounded, obj: -INF, bound: -INF, x: vec![], nodes });
                }
                lost = lost.min(nd.lb);
                continue;
            }
        }

        let mut child = |f: &dyn Fn(&mut Node)| {
            let mut c = Node { lo: nd.lo.clone(), hi: nd.hi.clone(), st: nd.st.clone(), lb, depth: nd.depth + 1 };
            f(&mut c);
            heap.push(c);
        };
        match br.unwrap() {
            Br::Int(i, v) => {
                let f = v.floor().clamp(nd.lo[i], nd.hi[i] - 1.0);
                child(&|c| c.hi[i] = f);
                child(&|c| c.lo[i] = f + 1.0);
            }
            Br::Spat(i, v) => {
                child(&|c| c.hi[i] = v);
                child(&|c| c.lo[i] = v);
            }
            Br::Pair(k) => {
                child(&|c| c.st[k] = PairStatus::PrimalZero);
                child(&|c| c.st[k] = PairStatus::DualZero);
            }
        }
    }

    if !stopped { open_lb = INF; }
    let bound = inc.min(open_lb).min(lost);
    let st = if inc.is_finite() {
        if inc - bound <= tol(inc) * 1.01 { St::Optimal } else if curved && found { St::LocalOptimal } else { St::Feasible }
    } else if stopped || lost.is_finite() || lost == -INF {
        St::Failed
    } else {
        St::Infeasible
    };
    Ok(Sol { st, obj: inc, bound, x: best, nodes })
}
