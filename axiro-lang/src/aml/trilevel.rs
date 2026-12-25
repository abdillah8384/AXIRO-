//! Optimasi tri-level min-max-min (bertahan - menyerang - merespons) dengan
//! column-and-constraint generation (C&CG). Subproblem max-min diselesaikan eksak
//! oleh mesin bi-level KKT, sehingga LB dan UB yang dilaporkan adalah batas yang sah.

use std::time::Instant;

use super::bilevel::{add_kkt, fix, solve_level, values, Caps, Vals};
use super::bnb::{self, Opts, Sol};
use super::dsl::Section;
use super::expr::{Ctx, NOT_KKT};
use super::program::{Lin, Row, St, INF};

pub struct Tri { pub sol: Sol, pub vals: Vals, pub iters: usize, pub worst: f64, pub hist: Vec<(f64, f64)> }

/// max_u min_y pada x tetap. `elastic` mengukur ketidaklayakan level bawah terburuk.
fn worst_case(mid: &Section, lo: &Section, caps: &Caps, x: &Vals, o: &Opts, elastic: bool) -> Result<Option<(Sol, Vals, Vals)>, String> {
    let cx = fix(caps, x);
    let mut c = Ctx::new(&cx);
    c.declare(mid, caps)?;
    c.low_mode = true;
    c.declare(lo, caps)?;
    let mut rows = c.stmts(lo)?;
    let mut obj = c.objective(lo)?;
    if elastic {
        if rows.is_empty() { return Ok(None); }
        obj = Lin::konst(0.0);
        for r in &mut rows {
            let s = c.new_var(0.0, INF, false);
            r.e = r.e.axpy(-1.0, &Lin::var(s));
            obj = obj.axpy(1.0, &Lin::var(s));
            if r.eq {
                let s2 = c.new_var(0.0, INF, false);
                r.e = r.e.axpy(1.0, &Lin::var(s2));
                obj = obj.axpy(1.0, &Lin::var(s2));
            }
        }
    }
    c.low_mode = false;
    let mrows = c.stmts(mid)?;
    let low = c.finalize(mrows, Lin::konst(0.0), Some((rows, obj)))?.unwrap();
    if !low.quad.is_empty() || !low.cross.is_empty() {
        return Err("level bawah pada tri-level harus linear (gunakan abs/relu/norm1, bukan sumsq/mse)".into());
    }
    c.p.obj = low.obj.scale(-1.0);
    let pre = add_kkt(&mut c.p, &low)?;
    let r = bnb::solve(&c.p, &pre, o)?;
    let (mut u, mut y) = (vec![], vec![]);
    if !r.x.is_empty() { u = values(&c, mid, &r.x); y = values(&c, lo, &r.x); }
    Ok(Some((r, u, y)))
}

pub fn solve(up: &Section, mid: &Section, lo: &Section, caps: &Caps, o: &Opts) -> Result<Tri, String> {
    run(up, mid, lo, caps, o).map_err(|e| e.replace(NOT_KKT, ""))
}

fn run(up: &Section, mid: &Section, lo: &Section, caps: &Caps, o: &Opts) -> Result<Tri, String> {
    let t0 = Instant::now();
    let left = |o: &Opts| Opts { time_limit: (o.time_limit - t0.elapsed().as_secs_f64()).max(0.01), ..o.clone() };
    let fail = |st, iters, nodes| Tri { sol: Sol { st, obj: INF, bound: -INF, x: vec![], nodes }, vals: vec![], iters, worst: f64::NAN, hist: vec![] };

    let plain = Section { worst: false, max: false, ..mid.clone() };
    let (s, u0) = solve_level(&plain, caps, o)?;
    if s.x.is_empty() { return Err("himpunan level middle kosong atau gagal dicari titik layaknya".into()); }
    let mut scen: Vec<Vals> = vec![u0];
    let (mut lb, mut ub, mut worst) = (-INF, INF, f64::NAN);
    let (mut best, mut hist) = (Vec::new(), Vec::new());
    let (mut nodes, mut iters) = (0, 0);
    let mut proven = true;
    loop {
        iters += 1;
        // --- Master: x di sini, y^k untuk setiap skenario serangan yang sudah ditemukan ---
        let mut c = Ctx::new(caps);
        c.declare(up, caps)?;
        let mut rows = c.stmts(up)?;
        let eta = c.new_var(-INF, INF, false);
        let obj = c.objective(up)?;
        let xenv = c.env.clone();
        for u in &scen {
            c.env = fix(&xenv, u);
            c.declare(lo, caps)?;
            rows.extend(c.stmts(lo)?);
            let e = c.objective(lo)?;
            rows.push(Row { e: e.axpy(-1.0, &Lin::var(eta)), eq: false });
        }
        c.finalize(rows, obj.axpy(1.0, &Lin::var(eta)), None)?;
        let m = bnb::solve(&c.p, &[], &left(o))?;
        nodes += m.nodes;
        if m.x.is_empty() {
            // Skenario pertama saja sudah tak layak berarti seluruh masalah tak layak.
            if best.is_empty() { return Ok(fail(m.st, iters, nodes)); }
            break;
        }
        lb = lb.max(m.bound);
        c.env = xenv;
        let x = values(&c, up, &m.x);
        let fx = m.obj - m.x[eta];

        // --- Subproblem kelayakan lalu biaya terburuk ---
        let mut next = None;
        if let Some((r, u, _)) = worst_case(mid, lo, caps, &x, &left(o), true)? {
            nodes += r.nodes;
            if r.st != St::Optimal { proven = false; }
            if -r.obj > 1e-6 { next = Some(u); }
        }
        if next.is_none() {
            let (r, u, y) = worst_case(mid, lo, caps, &x, &left(o), false)?.unwrap();
            nodes += r.nodes;
            if r.st == St::Unbounded { return Err("kerugian terburuk tak terbatas; beri batas pada variabel level lower/middle".into()); }
            if r.x.is_empty() { proven = false; break; }
            // -bound adalah batas atas sah untuk nilai terburuk walau subproblem berhenti lebih awal
            let total = fx - r.bound;
            if total < ub - 1e-12 {
                ub = total;
                worst = -r.obj;
                best = x.clone();
                best.extend(u.clone());
                best.extend(y);
            }
            next = Some(u);
        }
        hist.push((lb, ub));
        let tol = 1e-6 * (1.0 + ub.abs());
        if ub.is_finite() && ub - lb <= tol { break; }
        let u = next.unwrap();
        let seen = scen.iter().any(|s| s.iter().zip(&u).all(|(a, b)| a.1.data.iter().zip(&b.1.data).all(|(p, q)| (p - q).abs() < 1e-9)));
        if seen { break; }
        if iters >= 200 || t0.elapsed().as_secs_f64() >= o.time_limit { break; }
        scen.push(u);
    }
    if best.is_empty() { return Ok(fail(if proven { St::Infeasible } else { St::Failed }, iters, nodes)); }
    let st = if ub - lb <= 1e-5 * (1.0 + ub.abs()) { St::Optimal } else { St::Feasible };
    Ok(Tri { sol: Sol { st, obj: ub, bound: lb, x: vec![], nodes }, vals: best, iters, worst, hist })
}
