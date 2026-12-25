//! Branch-and-cut untuk MILP: potongan Gomory campuran dan MIR di akar, dual simplex mulai-hangat di pohon.
//!
//! Rujukan: Land & Doig, Econometrica 28 (1960); Gomory (1960); Nemhauser & Wolsey, Math. Program. 46 (1990);
//! Marchand & Wolsey, Oper. Res. 49 (2001); Achterberg, Koch & Martin, Oper. Res. Lett. 33 (2005);
//! Savelsbergh, ORSA J. Comput. 6 (1994).

use crate::simplex::{self, At, Basis, Lp, LpOpts, LpSolution, Tableau};
use crate::sparse::Csc;
use crate::{Problem, Report, Status, INF};
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::rc::Rc;
use std::time::Instant;

#[derive(Clone, Copy, Debug)]
pub struct Opts { pub time_limit: f64, pub max_nodes: usize, pub rel_gap: f64, pub abs_gap: f64, pub cuts: bool }
impl Default for Opts { fn default() -> Self { Opts { time_limit: 60.0, max_nodes: 5_000_000, rel_gap: 1e-6, abs_gap: 1e-7, cuts: true } } }
const ITOL: f64 = 1e-6;

struct Node { lb: f64, depth: usize, ch: Vec<(u32, f64, f64)>, basis: Rc<Basis>, br: Option<(usize, bool, f64)> }
impl PartialEq for Node { fn eq(&self, o: &Self) -> bool { self.cmp(o) == Ordering::Equal } }
impl Eq for Node {}
impl PartialOrd for Node { fn partial_cmp(&self, o: &Self) -> Option<Ordering> { Some(self.cmp(o)) } }
impl Ord for Node { fn cmp(&self, o: &Self) -> Ordering { o.lb.total_cmp(&self.lb).then(self.depth.cmp(&o.depth)) } }

/// Perketat batas dari aktivitas baris. `false` bila terbukti tak layak.
fn propagate(rows: &Csc, b: &[f64], eq: &[bool], int: &[bool], lo: &mut [f64], hi: &mut [f64], passes: usize) -> bool {
    for _ in 0..passes {
        let mut changed = false;
        for i in 0..b.len() {
            for sg in [1.0, -1.0] {
                if sg < 0.0 && !eq[i] { continue; }
                // sg * a'x <= sg * b
                let (mut mn, mut ninf, mut jinf) = (0.0, 0, 0);
                for (j, a) in rows.col(i) { let a = sg * a; let v = if a > 0.0 { a * lo[j] } else { a * hi[j] }; if v < -1e19 || v.is_nan() { ninf += 1; jinf = j; } else { mn += v; } }
                let rhs = sg * b[i];
                let tol = 1e-7 * (1.0 + rhs.abs());
                if ninf == 0 && mn > rhs + tol { return false; }
                if ninf > 1 { continue; }
                for (j, a) in rows.col(i) {
                    if ninf == 1 && j != jinf { continue; }
                    let a = sg * a;
                    let rest = if ninf == 1 { mn } else { mn - if a > 0.0 { a * lo[j] } else { a * hi[j] } };
                    let v = (rhs - rest) / a;
                    if !v.is_finite() { continue; }
                    if a > 0.0 {
                        let v = if int[j] { (v + ITOL).floor() } else { v + 1e-7 * (1.0 + v.abs()) };
                        if v < hi[j] - if int[j] { 0.5 } else { 1e-3 * (hi[j] - lo[j]).min(1e6).max(1.0) } { hi[j] = v; changed = true; if v < lo[j] - 1e-7 * (1.0 + v.abs()) { return false; } if v < lo[j] { hi[j] = lo[j]; } }
                    } else {
                        let v = if int[j] { (v - ITOL).ceil() } else { v - 1e-7 * (1.0 + v.abs()) };
                        if v > lo[j] + if int[j] { 0.5 } else { 1e-3 * (hi[j] - lo[j]).min(1e6).max(1.0) } { lo[j] = v; changed = true; if v > hi[j] + 1e-7 * (1.0 + v.abs()) { return false; } if v > hi[j] { lo[j] = hi[j]; } }
                    }
                }
            }
        }
        if !changed { break; }
    }
    true
}

pub type Cut = (Vec<(usize, f64)>, f64); // a'x <= b

/// Bersihkan potongan: buang koefisien kecil secara aman, tolak rentang koefisien yang berbahaya.
fn polish(g: &mut [f64], mut rhs: f64, lo: &[f64], hi: &[f64], x: &[f64]) -> Option<(f64, Cut)> {
    let mx = g.iter().fold(0.0f64, |a, v| a.max(v.abs()));
    if !(mx > 1e-9) || !rhs.is_finite() { return None; }
    let mut t = vec![];
    for j in 0..g.len() {
        let v = g[j];
        if v == 0.0 { continue; }
        if v.abs() < 1e-7 * mx {
            // a_j x_j >= min; hilangkan suku dengan melonggarkan ruas kanan
            let q = if v > 0.0 { lo[j] } else { hi[j] };
            if q.abs() > 1e8 { return None; }
            rhs -= v * q;
            continue;
        }
        t.push((j, v));
    }
    if t.is_empty() || t.len() > 1000 + g.len() / 5 { return None; }
    let mn = t.iter().fold(INF, |a, v| a.min(v.1.abs()));
    if mx / mn > 1e6 { return None; }
    let nr = t.iter().map(|v| v.1 * v.1).sum::<f64>().sqrt();
    let act: f64 = t.iter().map(|v| v.1 * x[v.0]).sum();
    let rhs = rhs + 1e-9 * (1.0 + rhs.abs());
    let eff = (act - rhs) / nr;
    if eff < 1e-4 { return None; }
    for v in &mut t { v.1 /= mx; }
    Some((eff, (t, rhs / mx)))
}

/// Potongan Gomory campuran dari baris tableau.
fn gomory(lp: &Lp, s: &LpSolution, int: &[bool], out: &mut Vec<(f64, Cut)>) {
    let n = lp.n;
    let Some(tb) = Tableau::new(lp, &s.basis) else { return };
    let mut rows: Vec<(f64, usize)> = tb.basic().iter().enumerate().filter(|(_, &j)| j < n && int[j]).map(|(p, &j)| ((s.x[j] - s.x[j].round()).abs(), p)).filter(|v| v.0 > 5e-3).collect();
    rows.sort_by(|a, b| b.0.total_cmp(&a.0));
    'r: for &(_, p) in rows.iter().take(60) {
        let y = tb.multipliers(p);
        let jb = tb.basic()[p];
        let f0 = s.x[jb] - s.x[jb].floor();
        let (mut g, mut rhs) = (vec![0.0; n], 1.0); // sum g x >= rhs
        for j in 0..lp.nt {
            if s.basis.at[j] == At::Basic { continue; }
            let al = if j < n { lp.a.col(j).map(|(i, v)| v * y[i]).sum::<f64>() } else { y[j - n] };
            if al.abs() < 1e-11 { continue; }
            if lp.lo[j] == lp.hi[j] { continue; } // t_j selalu nol
            let up = match s.basis.at[j] { At::Lower => false, At::Upper => true, _ => continue 'r };
            let a = if up { -al } else { al };
            let bd = if up { lp.hi[j] } else { lp.lo[j] };
            let gam = if j < n && int[j] && (bd - bd.round()).abs() < 1e-9 {
                let f = a - a.floor();
                if f <= f0 { f / f0 } else { (1.0 - f) / (1.0 - f0) }
            } else if a > 0.0 { a / f0 } else { -a / (1.0 - f0) };
            if gam == 0.0 { continue; }
            // t = x - l  atau  u - x
            let sg = if up { -gam } else { gam };
            rhs += sg * bd;
            if j < n { g[j] += sg; } else { let i = j - n; rhs -= sg * lp.b[i]; slack_into(lp, i, -sg, &mut g); }
        }
        for v in g.iter_mut() { *v = -*v; }
        if let Some(c) = polish(&mut g, -rhs, &lp.lo[..n], &lp.hi[..n], &s.x) { out.push(c); }
    }
}
/// g += k * baris i
fn slack_into(lp: &Lp, i: usize, k: f64, g: &mut [f64]) { for (j, a) in lp.row(i) { g[j] += k * a; } }

/// Potongan MIR dari satu baris model.
fn mir(lp: &Lp, s: &LpSolution, int: &[bool], m0: usize, out: &mut Vec<(f64, Cut)>) {
    let n = lp.n;
    for i in 0..m0 {
        let sl = s.x[n + i];
        if sl > 1e-6 { continue; }
        for sg in [1.0, -1.0] {
            if sg < 0.0 && lp.hi[n + i] > 0.0 { continue; }
            let row: Vec<(usize, f64)> = lp.row(i).map(|(j, a)| (j, sg * a)).collect();
            if !row.iter().any(|v| int[v.0]) { continue; }
            // Komplemen ke batas terdekat
            let mut b = sg * lp.b[i];
            let mut t: Vec<(usize, f64, bool)> = vec![];
            let mut ok = true;
            for &(j, a) in &row {
                let (l, h) = (lp.lo[j], lp.hi[j]);
                let up = if l < -1e20 { true } else if h > 1e20 { false } else { h - s.x[j] < s.x[j] - l };
                let bd = if up { h } else { l };
                if bd.abs() > 1e20 { if !int[j] || a != 0.0 { ok = false; break; } }
                b -= a * bd;
                t.push((j, if up { -a } else { a }, up));
            }
            if !ok { continue; }
            let mut ds: Vec<f64> = t.iter().filter(|v| int[v.0] && (s.x[v.0] - s.x[v.0].round()).abs() > 1e-4).map(|v| v.1.abs()).collect();
            ds.push(1.0);
            ds.sort_by(f64::total_cmp); ds.dedup(); ds.truncate(8);
            let mut best: Option<(f64, Cut)> = None;
            for d in ds {
                if d < 1e-6 { continue; }
                let bb = b / d;
                let f0 = bb - bb.floor();
                if !(0.05..=0.95).contains(&f0) { continue; }
                let mut rhs = bb.floor();
                let mut g = vec![0.0; n];
                for &(j, a, up) in &t {
                    let a = a / d;
                    let k = if int[j] { a.floor() + ((a - a.floor() - f0).max(0.0)) / (1.0 - f0) } else { a.min(0.0) / (1.0 - f0) };
                    if up { g[j] -= k; rhs -= k * lp.hi[j]; } else { g[j] += k; rhs += k * lp.lo[j]; }
                }
                if let Some(c) = polish(&mut g, rhs, &lp.lo[..n], &lp.hi[..n], &s.x) { if best.as_ref().map_or(true, |b| c.0 > b.0) { best = Some(c); } }
            }
            out.extend(best);
        }
    }
}

struct Pseudo { s: Vec<[f64; 2]>, k: Vec<[u32; 2]> }
impl Pseudo {
    fn add(&mut self, j: usize, up: bool, gain: f64) { let u = up as usize; self.s[j][u] += gain; self.k[j][u] += 1; }
    fn mean(&self, u: usize) -> f64 { let (mut a, mut b) = (0.0, 0u32); for j in 0..self.s.len() { a += self.s[j][u]; b += self.k[j][u]; } if b > 0 { a / b as f64 } else { 1.0 } }
}

/// Jawaban atas satu calon solusi: kendala tambahan (a'x <= b) yang dilanggarnya, atau permintaan berhenti.
#[derive(Default)]
pub struct Reply { pub cuts: Vec<Cut>, pub stop: bool }
/// Titik awal (NaN = tidak diketahui) dan pemanggil balik untuk tiap calon solusi: (x, tujuan, batas, node).
#[derive(Default)]
pub struct Hook<'a> { pub start: Vec<f64>, pub lazy: Option<&'a mut dyn FnMut(&[f64], f64, f64, usize) -> Reply> }

pub fn solve(p: &Problem, o: &Opts) -> Report { solve_with(p, o, &mut Hook::default()) }

pub fn solve_with(p: &Problem, o: &Opts, hook: &mut Hook) -> Report {
    let t0 = Instant::now();
    let hook_start = std::mem::take(&mut hook.start);
    let n = p.n();
    let left = || (o.time_limit - t0.elapsed().as_secs_f64()).max(0.01);
    let mut int = p.int.clone(); int.resize(n, false);
    let fin = |st, obj, bound, x, it, nodes, cuts| Report { status: st, obj, bound, x, iters: it, nodes, cuts, engine: "axiro-bnc" };
    let (mut lo, mut hi) = (p.lo.clone(), p.hi.clone());
    for j in 0..n { if int[j] { lo[j] = (lo[j] - ITOL).ceil(); hi[j] = (hi[j] + ITOL).floor(); if lo[j] > hi[j] { return fin(Status::Infeasible, INF, INF, vec![], 0, 0, 0); } } }
    let rows = p.a.transpose();
    if !propagate(&rows, &p.b, &p.eq, &int, &mut lo, &mut hi, 10) { return fin(Status::Infeasible, INF, INF, vec![], 0, 0, 0); }
    // Tujuan bernilai bulat: batas bawah boleh dibulatkan ke atas
    let step = { let mut ok = true; let mut g = 0u64; for j in 0..n { if p.c[j] == 0.0 { continue; } if !int[j] || p.c[j].fract() != 0.0 || p.c[j].abs() > 1e9 { ok = false; break; } let (mut a, mut b) = (p.c[j].abs() as u64, g); while b > 0 { (a, b) = (b, a % b); } g = a; } if ok && g > 0 { g as f64 } else { 0.0 } };
    let lift = |z: f64| if step > 0.0 { ((z - 1e-6 * (1.0 + z.abs().min(1e3))) / step).ceil() * step } else { z };

    let mut lp = Lp::new(p.c.clone(), p.a.clone(), p.b.clone(), &p.eq, &lo, &hi);
    let mut iters = 0;
    let mut root = simplex::solve(&lp, None, &LpOpts { time_limit: left(), ..Default::default() });
    iters += root.iters;
    match root.status {
        Status::Optimal => {}
        Status::Infeasible => return fin(Status::Infeasible, INF, INF, vec![], iters, 1, 0),
        Status::Unbounded => {
            // Tak terbatas hanya bila memang ada titik bulat yang layak
            let q = Problem { c: vec![0.0; n], ..p.clone() };
            let r = solve(&q, &Opts { time_limit: left(), ..*o });
            let st = if r.status == Status::Infeasible { Status::Infeasible } else if r.x.is_empty() { Status::Numerical } else { Status::Unbounded };
            return fin(st, if st == Status::Unbounded { -INF } else { INF }, -INF, vec![], iters, 1 + r.nodes, 0);
        }
        s => return fin(s, INF, -INF, vec![], iters, 1, 0),
    }
    let frac = |x: &[f64]| (0..n).filter(|&j| int[j] && (x[j] - x[j].round()).abs() > ITOL).collect::<Vec<_>>();

    // --- potongan di akar ---
    let m0 = p.m();
    let mut ncut = 0;
    if o.cuts && int.iter().any(|b| *b) {
        let first = root.obj;
        let mut last = root.obj;
        let mut weak = 0;
        for _ in 0..20 {
            if frac(&root.x).is_empty() || t0.elapsed().as_secs_f64() > 0.2 * o.time_limit { break; }
            let mut c = vec![];
            gomory(&lp, &root, &int, &mut c);
            mir(&lp, &root, &int, m0, &mut c);
            c.sort_by(|a, b| b.0.total_cmp(&a.0));
            // Pilih potongan yang tidak hampir sejajar
            let mut keep: Vec<Cut> = vec![];
            let mut dense = vec![0.0; n];
            for (_, k) in c {
                if keep.len() >= 40 { break; }
                let nk = k.0.iter().map(|v| v.1 * v.1).sum::<f64>().sqrt();
                for v in &k.0 { dense[v.0] = v.1; }
                let par = keep.iter().any(|q| { let nq = q.0.iter().map(|v| v.1 * v.1).sum::<f64>().sqrt(); q.0.iter().map(|v| v.1 * dense[v.0]).sum::<f64>() > 0.9 * nk * nq });
                for v in &k.0 { dense[v.0] = 0.0; }
                if !par { keep.push(k); }
            }
            if keep.is_empty() { break; }
            let mut q = lp.clone();
            q.add_rows(&keep);
            let r = simplex::solve(&q, Some(&root.basis), &LpOpts { time_limit: left(), ..Default::default() });
            iters += r.iters;
            if r.status == Status::Infeasible { return fin(Status::Infeasible, INF, INF, vec![], iters, 1, ncut); }
            if r.status != Status::Optimal { break; }
            // Buang potongan yang longgar agar LP tetap kecil
            let used: Vec<usize> = (m0..q.m).filter(|&i| r.basis.at[n + i] != At::Basic).collect();
            if used.len() < q.m - m0 {
                let cuts: Vec<Cut> = used.iter().map(|&i| (q.row(i).collect(), q.b[i])).collect();
                let mut z = Lp::new(p.c.clone(), p.a.clone(), p.b.clone(), &p.eq, &lo, &hi);
                if !cuts.is_empty() { z.add_rows(&cuts); }
                let mut at = r.basis.at[..n + m0].to_vec();
                at.extend(used.iter().map(|&i| r.basis.at[n + i]));
                let r2 = simplex::solve(&z, Some(&Basis { at }), &LpOpts { time_limit: left(), ..Default::default() });
                iters += r2.iters;
                if r2.status == Status::Optimal && r2.obj >= r.obj - 1e-6 * (1.0 + r.obj.abs()) { lp = z; root = r2; } else { lp = q; root = r; }
            } else { lp = q; root = r; }
            ncut = lp.m - m0;
            if root.obj - last < 1e-3 * (root.obj - first).abs().max(1e-6 * (1.0 + root.obj.abs())) { weak += 1; if weak >= 3 { break; } } else { weak = 0; }
            last = root.obj;
        }
    }

    // --- pohon ---
    let (mut inc, mut best): (f64, Vec<f64>) = (INF, vec![]);
    let tol = |z: f64| o.abs_gap.max(o.rel_gap * z.abs());
    let mut heap = BinaryHeap::new();
    let mut pc = Pseudo { s: vec![[0.0; 2]; n], k: vec![[0; 2]; n] };
    let mut nodes = 0usize;
    let mut lost = INF;
    let prop = rows.nnz() < 400_000;
    let mut cur = Some(Node { lb: lift(root.obj), depth: 0, ch: vec![], basis: Rc::new(root.basis.clone()), br: None });
    let mut stop = false;
    let mut open = INF;
    // Uji calon titik bulat; bagian kontinu dihitung ulang dengan bilangan bulat dikunci.
    let try_point = |lp: &Lp, x: &[f64], l: &[f64], h: &[f64], bs: &Basis, inc: f64, it: &mut usize| -> Option<(f64, Vec<f64>)> {
        let (mut l2, mut h2) = (l.to_vec(), h.to_vec());
        let mut z = x[..n].to_vec();
        for j in 0..n { if int[j] { let v = x[j].round().clamp(l[j], h[j]); l2[j] = v; h2[j] = v; z[j] = v; } }
        if int.iter().all(|b| *b) || p.violation(&z) <= 1e-9 { return if p.violation(&z) <= 1e-6 { Some((p.objective(&z), z)) } else { None }; }
        if prop && !propagate(&rows, &p.b, &p.eq, &int, &mut l2[..n], &mut h2[..n], 3) { return None; }
        let r = simplex::solve_bounds(lp, &l2, &h2, Some(bs), &LpOpts { time_limit: left(), cutoff: inc, max_iter: 5000 });
        *it += r.iters;
        if r.status != Status::Optimal { return None; }
        let mut z = r.x[..n].to_vec();
        for j in 0..n { if int[j] { z[j] = z[j].round(); } }
        if p.violation(&z) <= 1e-6 { Some((p.objective(&z), z)) } else { None }
    };

    // Calon solusi diterima, atau ditolak dengan kendala tambahan yang berlaku di seluruh pohon
    let mut judge = |lp: &mut Lp, c: Option<(f64, Vec<f64>)>, lb: f64, nodes: usize, inc: &mut f64, best: &mut Vec<f64>, stop: &mut bool| -> bool {
        let Some((v, z)) = c else { return true };
        if v >= *inc { return true; }
        if let Some(f) = hook.lazy.as_deref_mut() {
            let r = f(&z, v, lb, nodes);
            if r.stop { *stop = true; }
            let bad: Vec<Cut> = r.cuts.into_iter().filter(|(t, b)| t.iter().map(|(j, a)| a * z[*j]).sum::<f64>() > b + 1e-7 * (1.0 + b.abs())).collect();
            if !bad.is_empty() { lp.add_rows(&bad); return false; }
        }
        *inc = v;
        *best = z;
        true
    };
    if hook_start.iter().any(|v| v.is_finite()) {
        let known = |j: usize| hook_start.get(j).copied().filter(|v| v.is_finite());
        let mut q = p.clone();
        q.int = int.clone();
        for j in 0..n { if let (true, Some(v)) = (int[j], known(j)) { let v = v.round().clamp(lo[j], hi[j]); q.lo[j] = v; q.hi[j] = v; } }
        let r = solve(&q, &Opts { time_limit: 0.2 * o.time_limit, cuts: false, ..*o });
        iters += r.iters;
        if !r.x.is_empty() && p.violation(&r.x) <= 1e-6 { judge(&mut lp, Some((p.objective(&r.x), r.x)), root.obj, 0, &mut inc, &mut best, &mut stop); }
    }
    while let Some(nd) = if stop { None } else { cur.take().or_else(|| heap.pop()) } {
        if inc < INF && nd.lb >= inc - tol(inc) { continue; }
        if nodes >= o.max_nodes || t0.elapsed().as_secs_f64() > o.time_limit { open = open.min(nd.lb); stop = true; break; }
        nodes += 1;
        let (mut l, mut h) = (lp.lo.clone(), lp.hi.clone());
        for &(j, a, b) in &nd.ch { l[j as usize] = l[j as usize].max(a); h[j as usize] = h[j as usize].min(b); }
        if prop && nd.depth > 0 && !propagate(&rows, &p.b, &p.eq, &int, &mut l[..n], &mut h[..n], 3) { continue; }
        let mut r = simplex::solve_bounds(&lp, &l, &h, Some(&nd.basis), &LpOpts { time_limit: left(), cutoff: if inc < INF { inc - tol(inc) } else { INF }, ..Default::default() });
        iters += r.iters;
        if r.status == Status::Numerical { r = simplex::solve_bounds(&lp, &l, &h, None, &LpOpts { time_limit: left(), ..Default::default() }); iters += r.iters; }
        match r.status {
            Status::Optimal => {}
            Status::Infeasible | Status::Cutoff => continue,
            Status::TimeLimit => { open = open.min(nd.lb); stop = true; break; }
            _ => { lost = lost.min(nd.lb); continue; }
        }
        if let Some((j, up, f)) = nd.br { if f > 1e-9 { pc.add(j, up, (r.obj - nd.lb).max(0.0) / f); } }
        let lb = lift(r.obj).max(nd.lb);
        if inc < INF && lb >= inc - tol(inc) { continue; }
        let fr = frac(&r.x);
        if fr.is_empty() {
            let c = try_point(&lp, &r.x, &l, &h, &r.basis, inc, &mut iters);
            if c.is_none() { lost = lost.min(lb); }
            if !judge(&mut lp, c, lb, nodes, &mut inc, &mut best, &mut stop) { cur = Some(Node { lb, depth: nd.depth, ch: nd.ch, basis: Rc::new(r.basis), br: None }); }
            continue;
        }
        if nodes == 1 || (nodes < 100 && nodes % 10 == 0) || nodes % 200 == 0 { let c = try_point(&lp, &r.x, &l, &h, &r.basis, inc, &mut iters); if !judge(&mut lp, c, lb, nodes, &mut inc, &mut best, &mut stop) { cur = Some(Node { lb, depth: nd.depth, ch: nd.ch, basis: Rc::new(r.basis), br: None }); continue; } }
        // Kunci lewat biaya tereduksi
        let mut ch = nd.ch.clone();
        if inc < INF { let room = inc - tol(inc) - r.obj; for j in 0..n { if !int[j] || l[j] == h[j] { continue; } let d = r.d[j]; if r.basis.at[j] == At::Lower && d > 1e-9 { let k = (room / d + 1e-6).floor().max(0.0); if l[j] + k < h[j] { ch.push((j as u32, -INF, l[j] + k)); } } else if r.basis.at[j] == At::Upper && d < -1e-9 { let k = (room / -d + 1e-6).floor().max(0.0); if h[j] - k > l[j] { ch.push((j as u32, h[j] - k, INF)); } } } }
        // --- pilih variabel cabang: biaya semu, diawali percabangan kuat terbatas ---
        let mean = [pc.mean(0), pc.mean(1)];
        let score = |a: f64, b: f64| a.max(1e-8) * b.max(1e-8);
        let mut cand: Vec<(f64, usize)> = fr.iter().map(|&j| { let f = r.x[j] - r.x[j].floor(); let g = |u: usize, d: f64| d * if pc.k[j][u] > 0 { pc.s[j][u] / pc.k[j][u] as f64 } else { mean[u] }; (score(g(0, f), g(1, 1.0 - f)), j) }).collect();
        cand.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let mut pick = cand[0].1;
        let mut dead = false;
        let mut tight: Vec<(u32, f64, f64)> = vec![];
        if nd.depth < 12 {
            let mut bs = -1.0;
            let mut tried = 0;
            for &(s0, j) in cand.iter().take(16) {
                if pc.k[j][0].min(pc.k[j][1]) >= 4 { if s0 > bs { bs = s0; pick = j; } continue; }
                if tried >= 8 { break; }
                tried += 1;
                let v = r.x[j].floor();
                let f = r.x[j] - v;
                let mut g = [0.0; 2];
                let mut inf = [false; 2];
                for u in 0..2 {
                    let (sl, sh) = (l[j], h[j]);
                    if u == 0 { h[j] = v } else { l[j] = v + 1.0 }
                    let q = simplex::solve_bounds(&lp, &l, &h, Some(&r.basis), &LpOpts { max_iter: 100, time_limit: left(), cutoff: if inc < INF { inc } else { INF } });
                    iters += q.iters;
                    (l[j], h[j]) = (sl, sh);
                    match q.status { Status::Optimal => { g[u] = (q.obj - r.obj).max(0.0); pc.add(j, u == 1, g[u] / if u == 0 { f } else { 1.0 - f }); } Status::Infeasible | Status::Cutoff => { g[u] = 1e6 * (1.0 + r.obj.abs()); inf[u] = true; } _ => {} }
                }
                if inf[0] && inf[1] { dead = true; break; }
                if inf[0] { tight.push((j as u32, v + 1.0, INF)); } else if inf[1] { tight.push((j as u32, -INF, v)); }
                let s = score(g[0], g[1]);
                if s > bs { bs = s; pick = j; }
            }
        }
        if dead { continue; }
        let basis = Rc::new(r.basis);
        if !tight.is_empty() { ch.extend(tight); cur = Some(Node { lb, depth: nd.depth + 1, ch, basis, br: None }); continue; }
        let j = pick;
        let v = r.x[j].floor();
        let f = r.x[j] - v;
        let mk = |up: bool| { let mut c = ch.clone(); c.push(if up { (j as u32, v + 1.0, INF) } else { (j as u32, -INF, v) }); Node { lb, depth: nd.depth + 1, ch: c, basis: basis.clone(), br: Some((j, up, if up { 1.0 - f } else { f })) } };
        let up_first = f > 0.5;
        let (a, b) = (mk(up_first), mk(!up_first));
        heap.push(b);
        cur = Some(a); // selam: teruskan ke anak terdekat
    }
    if stop { for q in heap.iter() { open = open.min(q.lb); } if let Some(q) = &cur { open = open.min(q.lb); } }
    let bound = inc.min(open).min(lost);
    let st = if inc < INF { if inc - bound <= tol(inc) * 1.01 { Status::Optimal } else { Status::Feasible } } else if stop { Status::TimeLimit } else if lost < INF { Status::Numerical } else { Status::Infeasible };
    fin(st, inc, bound, best, iters, nodes, ncut)
}
