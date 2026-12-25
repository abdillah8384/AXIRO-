//! LQG, H-tak-hingga (LMI), nilai singular terstruktur, umpan balik politopik, dan setelan PID.
//!
//! Rujukan: Scherer, Gahinet & Chilali, IEEE Trans. Autom. Control 42 (1997); Boyd dkk., *Linear Matrix
//! Inequalities in System and Control Theory* (1994); Packard & Doyle, Automatica 29 (1993);
//! Ziegler & Nichols (1942); Rivera, Morari & Skogestad (1986).
use std::sync::Arc;

use super::ident;
use super::lti::{self, add, blk, cut, sc, sub, t, z, Ss, R};
use super::run::{pid, Dyn, Pid};
use super::sys::Sys;
use super::{colv, field, from_ss, num, rec, ten, tv, V};
use crate::aml;
use crate::linalg::{self as la, eye, inv, mm};
use crate::tensor::Tensor as M;

/// Penguatan pengamat; diskret memakai bentuk prediktor.
pub fn kalman(g: &Ss, q: &M, r: &M) -> R<(M, M)> { let (k, p) = if g.ts > 0.0 { lti::dlqr(&t(&g.a), &t(&g.c), q, r)? } else { la::lqr(&t(&g.a), &t(&g.c), q, r)? }; Ok((t(&k), p)) }
/// Pengendali dengan masukan e = r - y dan keluaran u.
pub fn lqg(g: &Ss, q: &M, r: &M, qn: &M, rn: &M) -> R<(M, M, Ss)> {
    let k = if g.ts > 0.0 { lti::dlqr(&g.a, &g.b, q, r)? } else { la::lqr(&g.a, &g.b, q, r)? }.0;
    let l = kalman(g, qn, rn)?.0;
    let a = add(&sub(&sub(&g.a, &mm(&g.b, &k)), &mm(&l, &g.c)), &mm(&l, &mm(&g.d, &k)));
    Ok((k.clone(), l.clone(), Ss { a, b: sc(&l, -1.0), c: sc(&k, -1.0), d: z(g.m(), g.p()), ts: g.ts }))
}

/// Selesaikan masalah LMI yang ditulis sebagai blok model.
fn lmi(lines: &[String], data: &[(&str, M)]) -> R<aml::Record> {
    let l: Vec<(usize, String)> = lines.iter().cloned().enumerate().map(|(i, s)| (i + 1, s)).collect();
    let t = Arc::new(aml::dsl::parse_model("lmi", &l)?);
    let vals = t.captures.iter().map(|c| data.iter().find(|d| d.0 == c).map(|d| V::Tensor(d.1.clone())).ok_or_else(|| format!("data '{}' hilang", c))).collect::<R<Vec<_>>>()?;
    let V::Model(m) = aml::bind(&t, vals)? else { unreachable!() };
    aml::solve_model(&m, "auto", 120.0)
}
fn get(r: &aml::Record, k: &str, a: usize, b: usize) -> R<M> { let m = ten(field(r, k).ok_or_else(|| format!("LMI tidak memberi {} ({})", k, status(r)))?)?; Ok(M::from_vec(a, b, m.data.into())) }
fn status(r: &aml::Record) -> String { match field(r, "status") { Some(V::Str(s)) => s.clone(), _ => String::new() } }

/// Hasil: pengendali, gamma optimal, norm loop tertutup yang dihitung ulang.
pub fn hinfsyn(p: &Ss, ny: usize, nu: usize) -> R<(Ss, f64, f64)> {
    let (n, nw, nz) = (p.n(), p.m().checked_sub(nu).filter(|v| *v > 0).ok_or("P tidak punya masukan gangguan")?, p.p().checked_sub(ny).filter(|v| *v > 0).ok_or("P tidak punya keluaran kinerja")?);
    if p.ts > 0.0 { return Err("hinfsyn untuk sistem kontinu; ubah dulu bentuknya".into()); }
    let (b1, b2, c1, c2) = (cut(&p.b, 0, n, 0, nw), cut(&p.b, 0, n, nw, nw + nu), cut(&p.c, 0, nz, 0, n), cut(&p.c, nz, nz + ny, 0, n));
    let (d11, d12, d21, d22) = (cut(&p.d, 0, nz, 0, nw), cut(&p.d, 0, nz, nw, nw + nu), cut(&p.d, nz, nz + ny, 0, nw), cut(&p.d, nz, nz + ny, nw, nw + nu));
    let data = |g: f64, a: f64| vec![("A", p.a.clone()), ("B1", b1.clone()), ("B2", b2.clone()), ("C1", c1.clone()), ("C2", c2.clone()), ("D11", d11.clone()), ("D12", d12.clone()), ("D21", d21.clone()), ("g0", M::from_vec(1, 1, vec![g])), ("a0", M::from_vec(1, 1, vec![a]))];
    let vars = vec![format!("var X[{0},{0}] symmetric", n), format!("var Y[{0},{0}] symmetric", n), format!("var Ah[{0},{0}]", n), format!("var Bh[{},{}]", n, ny), format!("var Ch[{},{}]", nu, n), format!("var Dh[{},{}]", nu, ny)];
    let main = |g: &str| format!("[A@X + X@A' + B2@Ch + Ch'@B2', A + B2@Dh@C2 + Ah', B1 + B2@Dh@D21, X@C1' + Ch'@D12'; A' + C2'@Dh'@B2' + Ah, Y@A + A'@Y + Bh@C2 + C2'@Bh', Y@B1 + Bh@D21, C1' + C2'@Dh'@D12'; B1' + D21'@Dh'@B2', B1'@Y + D21'@Bh', -{g}*eye({nw}), D11' + D21'@Dh'@D12'; C1@X + D12@Ch, C1 + D12@Dh@C2, D11 + D12@Dh@D21, -{g}*eye({nz})] << 0");
    let cone = format!("[X, eye({0}); eye({0}), Y]", n);
    let mut l = vars.clone();
    l.extend(["var gam >= 0".to_string(), "min gam".into(), main("gam"), format!("{} >> 0", cone)]);
    let r = lmi(&l, &data(0.0, 0.0))?;
    let g = field(&r, "gam").and_then(num).ok_or_else(|| format!("tidak ada pengendali H-tak-hingga ({}): periksa apakah P dapat distabilkan dan teramati", status(&r)))?;
    // Mundur sedikit dari optimum agar pengendali tidak singular, lalu pilih X, Y yang terkecil dan terjauh dari singular
    let mut last = String::new();
    for back in [1.01, 1.05, 1.2, 1.5] {
        let g1 = g * back + 1e-6;
        let mut l = vars.clone();
        l.extend(["var a >= 0".to_string(), "min a".into(), main("g0"), format!("{} >> 0", cone), format!("a*eye({n}) - X >> 0"), format!("a*eye({n}) - Y >> 0")]);
        let Ok(r1) = lmi(&l, &data(g1, 0.0)) else { continue };
        let Some(a) = field(&r1, "a").and_then(num) else { continue };
        let mut l = vars.clone();
        l.extend(["var s >= 0".to_string(), "max s".into(), main("g0"), format!("{} - s*eye({}) >> 0", cone, 2 * n), format!("a0*eye({n}) - X >> 0"), format!("a0*eye({n}) - Y >> 0"), "s <= 1".into()]);
        let r2 = lmi(&l, &data(g1, 3.0 * a))?;
        if field(&r2, "X").is_none() { continue; }
        let (x, y, ah, bh, ch, dk) = (get(&r2, "X", n, n)?, get(&r2, "Y", n, n)?, get(&r2, "Ah", n, n)?, get(&r2, "Bh", n, ny)?, get(&r2, "Ch", nu, n)?, get(&r2, "Dh", nu, ny)?);
        // M N' = I - X Y dengan N = I
        let m = sub(&eye(n), &mm(&x, &y));
        let mit = match inv(&t(&m)) { Ok(v) => v, Err(_) => continue };
        let ck = mm(&sub(&ch, &mm(&dk, &mm(&c2, &x))), &mit);
        let bk = sub(&bh, &mm(&y, &mm(&b2, &dk)));
        let w = sub(&sub(&sub(&ah, &mm(&bk, &mm(&c2, &x))), &mm(&y, &mm(&b2, &mm(&ck, &t(&m))))), &mm(&y, &mm(&add(&p.a, &mm(&b2, &mm(&dk, &c2))), &x)));
        let mut k = Ss { a: mm(&w, &mit), b: bk, c: ck, d: dk, ts: 0.0 };
        if lti::maxabs(&d22) > 0.0 { let e = inv(&add(&eye(nu), &mm(&k.d, &d22)))?; let f = inv(&add(&eye(ny), &mm(&d22, &k.d)))?; k = Ss { a: sub(&k.a, &mm(&k.b, &mm(&f, &mm(&d22, &k.c)))), b: mm(&k.b, &f), c: mm(&e, &k.c), d: mm(&e, &k.d), ts: 0.0 }; }
        let cl = lft(p, &k, ny, nu)?;
        let v = cl.hinf()?.0;
        if v.is_finite() && v <= g1 * 1.05 + 1e-6 { return Ok((k, g, v)); }
        last = format!("norm loop tertutup {} melebihi gamma {}", v, g1);
    }
    Err(format!("pengendali tidak lolos pemeriksaan ulang ({}); masalahnya mungkin singular: beri bobot W2 yang tidak nol", last))
}
/// Loop tertutup P dengan u = K y.
pub fn lft(p: &Ss, k: &Ss, ny: usize, nu: usize) -> R<Ss> {
    let (n, nw, nz) = (p.n(), p.m() - nu, p.p() - ny);
    let (b1, b2, c1, c2) = (cut(&p.b, 0, n, 0, nw), cut(&p.b, 0, n, nw, nw + nu), cut(&p.c, 0, nz, 0, n), cut(&p.c, nz, nz + ny, 0, n));
    let (d11, d12, d21, d22) = (cut(&p.d, 0, nz, 0, nw), cut(&p.d, 0, nz, nw, nw + nu), cut(&p.d, nz, nz + ny, 0, nw), cut(&p.d, nz, nz + ny, nw, nw + nu));
    let e = inv(&sub(&eye(nu), &mm(&k.d, &d22)))?;
    let (ux, uk, uw) = (mm(&e, &mm(&k.d, &c2)), mm(&e, &k.c), mm(&e, &mm(&k.d, &d21)));
    let (yx, yk, yw) = (add(&c2, &mm(&d22, &ux)), mm(&d22, &uk), add(&d21, &mm(&d22, &uw)));
    Ok(Ss { a: blk(&[&[&add(&p.a, &mm(&b2, &ux)), &mm(&b2, &uk)], &[&mm(&k.b, &yx), &add(&k.a, &mm(&k.b, &yk))]]), b: blk(&[&[&add(&b1, &mm(&b2, &uw))], &[&mm(&k.b, &yw)]]), c: blk(&[&[&add(&c1, &mm(&d12, &ux)), &mm(&d12, &uk)]]), d: add(&d11, &mm(&d12, &uw)), ts: 0.0 })
}

fn many(w: Ss, k: usize) -> R<Ss> {
    if w.m() == k { return Ok(w); }
    if w.m() != 1 || w.p() != 1 { return Err(format!("bobot harus 1x1 atau punya {} masukan", k)); }
    let mut o: Option<Ss> = None;
    for i in 0..k { let (mut b, mut c) = (z(1, k), z(k, 1)); b.data[i] = 1.0; c.data[i] = 1.0; let e = Ss::gain(b, w.ts).then(&w)?.then(&Ss::gain(c, w.ts))?; o = Some(match o { None => e, Some(p) => p.plus(&e, 1.0)? }); }
    Ok(o.unwrap())
}
/// Masukan [r; u], keluaran [W1 e; W2 u; W3 y; e] dengan e = r - G u.
pub fn augment(g: &Ss, w1: Option<Ss>, w2: Option<Ss>, w3: Option<Ss>) -> R<Ss> {
    let (p, m) = (g.p(), g.m());
    let join = |a: &M, b: &M| blk(&[&[a, b]]);
    let gu = Ss::gain(join(&z(m, p), &eye(m)), 0.0).then(g)?;
    let e = Ss::gain(join(&eye(p), &z(p, m)), 0.0).plus(&gu, -1.0)?;
    let u = Ss::gain(join(&z(m, p), &eye(m)), 0.0);
    // Satu realisasi bersama: keluaran [e; u; y] lalu bobot
    let base = Ss { a: g.a.clone(), b: gu.b.clone(), c: blk(&[&[&e.c], &[&z(m, g.n())], &[&g.c]]), d: blk(&[&[&e.d], &[&u.d], &[&gu.d]]), ts: 0.0 };
    let mut rows: Vec<(usize, usize, Ss)> = vec![];
    if let Some(w) = w1 { rows.push((0, p, many(w, p)?)); }
    if let Some(w) = w2 { rows.push((p, m, many(w, m)?)); }
    if let Some(w) = w3 { rows.push((p + m, p, many(w, p)?)); }
    if rows.is_empty() { return Err("minimal satu bobot".into()); }
    rows.push((0, p, Ss::gain(eye(p), 0.0)));
    let total: usize = base.n() + rows.iter().map(|r| r.2.n()).sum::<usize>();
    let (nin, nout) = (p + m, rows.iter().map(|r| r.2.p()).sum::<usize>());
    let (mut a, mut b, mut c, mut d) = (z(total, total), z(total, nin), z(nout, total), z(nout, nin));
    let put = |o: &mut M, r: usize, q: usize, m: &M| for i in 0..m.rows { for j in 0..m.cols { o.data[(r + i) * o.cols + q + j] = m.data[i * m.cols + j]; } };
    put(&mut a, 0, 0, &base.a); put(&mut b, 0, 0, &base.b);
    let (mut s, mut y) = (base.n(), 0);
    for (from, k, w) in &rows {
        let (cs, ds) = (cut(&base.c, *from, from + k, 0, base.n()), cut(&base.d, *from, from + k, 0, nin));
        put(&mut a, s, 0, &mm(&w.b, &cs)); put(&mut a, s, s, &w.a); put(&mut b, s, 0, &mm(&w.b, &ds));
        put(&mut c, y, 0, &mm(&w.d, &cs)); put(&mut c, y, s, &w.c); put(&mut d, y, 0, &mm(&w.d, &ds));
        s += w.n(); y += w.p();
    }
    Ok(Ss { a, b, c, d, ts: 0.0 })
}

/// Batas atas mu dengan penskalaan diagonal per blok (blok penuh kompleks, persegi).
pub fn mu(g: &Ss, blocks: &[usize], w: &[f64]) -> R<Vec<f64>> {
    let n: usize = blocks.iter().sum();
    if g.m() != n || g.p() != n { return Err(format!("jumlah ukuran blok ({}) harus sama dengan ukuran M ({}x{})", n, g.p(), g.m())); }
    let of: Vec<usize> = blocks.iter().enumerate().flat_map(|(i, k)| vec![i; *k]).collect();
    let mut d = vec![0.0f64; blocks.len()];
    w.iter().map(|w| {
        let h = g.at(*w)?;
        let val = |d: &[f64]| { let s = |m: &M| M::from_vec(n, n, (0..n * n).map(|k| m.data[k] * (d[of[k / n]] - d[of[k % n]]).exp()).collect()); lti::sigma_max(&(s(&h.0), s(&h.1))) };
        // log-cembung per koordinat: pencarian rasio emas berputar
        let mut best = val(&d)?;
        for _ in 0..30 {
            let old = best;
            for i in 1..d.len() {
                let (mut a, mut b) = (d[i] - 3.0, d[i] + 3.0);
                let f = |x: f64, d: &[f64]| { let mut e = d.to_vec(); e[i] = x; val(&e) };
                for _ in 0..40 { let (p, q) = (a + 0.381966 * (b - a), a + 0.618034 * (b - a)); if f(p, &d)? < f(q, &d)? { b = q; } else { a = p; } }
                let x = 0.5 * (a + b);
                let v = f(x, &d)?;
                if v < best { best = v; d[i] = x; }
            }
            if old - best < 1e-7 * old { break; }
        }
        Ok(best)
    }).collect()
}

/// Satu K untuk semua (A_i, B_i): A Q + Q A' - B Y - Y'B' < 0.
pub fn polytope(a: &[M], b: &[M]) -> R<(M, M)> {
    let (n, m) = (a[0].rows, b[0].cols);
    if a.iter().any(|x| x.rows != n || x.cols != n) || b.iter().any(|x| x.rows != n || x.cols != m) { return Err("semua A harus n x n dan semua B n x m".into()); }
    let nb = if b.len() == 1 { a.len() } else { b.len() };
    if a.len() != 1 && b.len() != 1 && a.len() != b.len() { return Err("jumlah A dan B harus sama".into()); }
    let k = a.len().max(nb);
    let names: Vec<(String, String)> = (0..k).map(|i| (format!("A{}", i), format!("B{}", i))).collect();
    let mut l = vec![format!("var Q[{0},{0}] symmetric", n), format!("var Y[{},{}]", m, n), "Q >> 0".to_string(), format!("1000*eye({}) - Q >> 0", n)];
    for (x, y) in &names { l.push(format!("{x}@Q + Q@{x}' - {y}@Y - Y'@{y}' << 0")); }
    let data: Vec<(&str, M)> = names.iter().enumerate().flat_map(|(i, (x, y))| [(x.as_str(), a[if a.len() == 1 { 0 } else { i }].clone()), (y.as_str(), b[if b.len() == 1 { 0 } else { i }].clone())]).collect();
    let r = lmi(&l, &data)?;
    if status(&r) != "optimal" { return Err("tidak ada satu K dan satu fungsi Lyapunov kuadratik untuk semua titik sudut".into()); }
    let (q, y) = (get(&r, "Q", n, n)?, get(&r, "Y", m, n)?);
    let kk = mm(&y, &inv(&q)?);
    for i in 0..k { let e = la::eig(&sub(&a[if a.len() == 1 { 0 } else { i }], &mm(&b[if b.len() == 1 { 0 } else { i }], &kk)))?.0; if e.iter().any(|c| c.0 >= 0.0) { return Err("hasil LMI gagal diperiksa ulang".into()); } }
    Ok((kk, inv(&q)?))
}

/// [kp, ki, kd, tf] dan biayanya.
pub fn tune_pid(g: &Ss, how: &str, tend: Option<f64>) -> R<(Vec<f64>, f64)> {
    if g.m() != 1 || g.p() != 1 { return Err("untuk SISO; untuk MIMO pakai lqi, lqg, atau mpc".into()); }
    let te = tend.unwrap_or(g.horizon()?.min(1e4));
    let run = |p: &[f64]| -> f64 {
        let n = 800usize;
        let dt = if g.ts > 0.0 { g.ts } else { te / n as f64 };
        let n = (te / dt).round() as usize;
        let Ok(d) = (if g.ts > 0.0 { Ok(g.clone()) } else { g.c2d(dt, "zoh") }) else { return f64::MAX };
        let c = Pid { kp: p[0], ki: p[1], kd: p[2], tf: p[3], lo: f64::NEG_INFINITY, hi: f64::INFINITY };
        let (mut x, mut s, mut j, mut u) = (vec![0.0; d.n()], (0.0, 0.0, 0.0), 0.0, 0.0);
        let k = d.n();
        for i in 0..n {
            let y: f64 = (0..k).map(|q| d.c.data[q] * x[q]).sum::<f64>() + d.d.data[0] * u;
            let e = 1.0 - y;
            if !(e.abs() < 1e6) { return 1e12 * (n - i) as f64; }
            let v = pid(&c, &mut s, e, dt, i == 0);
            let tm = i as f64 * dt / te;
            j += dt / te * if how == "ise" { e * e } else { tm * e.abs() } + 0.02 * dt / te * (v - u).abs().min(1e3) + if y > 1.05 { dt / te * (y - 1.05) } else { 0.0 };
            u = v;
            x = (0..k).map(|a| (0..k).map(|b| d.a.data[a * k + b] * x[b]).sum::<f64>() + d.b.data[a] * u).collect();
        }
        j
    };
    match how {
        "zn" => { let (gm, _, w, _) = super::margins(g)?; if !gm.is_finite() { return Err("metode zn butuh batas penguatan hingga; pakai \"itae\" atau \"imc\"".into()); } let tu = 2.0 * std::f64::consts::PI / w; let kp = 0.6 * gm; let p = vec![kp, kp / (0.5 * tu), kp * 0.125 * tu, 0.0125 * tu]; let c = run(&p); Ok((p, c)) }
        "imc" => {
            // Hampiran orde satu dengan tundaan dari tanggapan tangga
            if !g.stable()? { return Err("metode imc butuh sistem stabil".into()); }
            let dt = te / 4000.0;
            let (y, _) = g.lsim(&M::from_vec(4001, 1, vec![1.0; 4001]), dt, &vec![0.0; g.n()])?;
            let k = g.dc()?.data[0];
            let at = |f: f64| y.data.iter().position(|v| v / k >= f).map(|i| i as f64 * dt).ok_or("tanggapan tangga belum tunak".to_string());
            let (a, b) = (at(0.353)?, at(0.853)?);
            let (tau, th) = (0.67 * (b - a), (1.3 * a - 0.29 * b).max(0.0));
            let l = (0.25 * th).max(0.2 * tau).max(dt);
            let kp = (tau + 0.5 * th) / (k * (l + 0.5 * th));
            let (ti, td) = (tau + 0.5 * th, tau * th / (2.0 * tau + th));
            let p = vec![kp, kp / ti, kp * td, 0.1 * td];
            let c = run(&p);
            Ok((p, c))
        }
        "itae" | "ise" => {
            // Skala penguatan dari nilai |G| di sekitar pita kerja, lalu pencarian global pada skala log
            let w = 6.0 / te * 8.0;
            let k = g.at(w).map(|h| h.0.data[0].hypot(h.1.data[0])).unwrap_or(1.0).clamp(1e-6, 1e6);
            let dec = |q: &[f64]| { let kp = 10f64.powf(q[0]) / k; vec![kp, kp * 10f64.powf(q[1]) / te, kp * 10f64.powf(q[2]) * te, 10f64.powf(q[2]) * te * 0.1] };
            let s = axiro_solver::meta::minimize(&|q: &[f64]| (run(&dec(q)), 0.0), &[-3.0, -2.0, -5.0], &[3.0, 3.0, 0.0], &axiro_solver::meta::Opts { pop: 30, iters: 60, ..Default::default() })?;
            let p = dec(&s.x);
            Ok((p, s.f))
        }
        _ => Err("cara: \"itae\", \"ise\", \"zn\", atau \"imc\"".into()),
    }
}

pub fn arx_out(y: &[f64], u: &M, na: usize, nb: usize, nc: usize, nk: usize, ts: f64) -> R<V> {
    let (a, b, c, sd) = ident::armax(y, u, na, nb, nc, nk)?;
    let g = ident::arx_ss(&a, &b, nk, ts);
    let s = if g.stable()? { g.lsim(u, ts, &vec![0.0; g.n()])?.0.data } else { vec![0.0; y.len()].into() };
    let mut f = vec![("G", from_ss(&g)), ("a", colv(a)), ("b", tv(if b.rows == 1 { t(&b) } else { b }))];
    if nc > 0 { f.push(("c", colv(c))); }
    f.extend([("noise", V::Scalar(sd)), ("fit", V::Scalar(ident::fit(y, &s))), ("y", colv(s.into()))]);
    Ok(rec(f))
}

pub fn greybox(s: &Sys, tt: &[f64], y: &M, u: &M, guess: &V, x0: &[f64]) -> R<V> {
    let V::List(l) = guess else { return Err("tebakan ditulis [\"m\", 1, \"b\", 0.1]".into()) };
    let g: Vec<(String, f64)> = l.chunks(2).map(|c| match c { [V::Str(s), v] => num(v).map(|x| (s.clone(), x)).ok_or("nilai tebakan harus angka".to_string()), _ => Err("tebakan ditulis [\"m\", 1, \"b\", 0.1]".into()) }).collect::<R<_>>()?;
    for (n, _) in &g { if !s.ps.iter().any(|p| p.0 == *n) { return Err(format!("'{}' bukan param blok system", n)); } }
    let (nn, p, m) = (tt.len(), s.h.len(), s.u.len());
    if y.data.len() != nn * p || u.data.len() != nn * m { return Err(format!("y harus {}x{} dan u {}x{}", nn, p, nn, m)); }
    let sim = |th: &[f64]| -> Option<Vec<f64>> {
        let mut q = s.clone();
        for ((n, _), v) in g.iter().zip(th) { q.ps.iter_mut().find(|p| p.0 == *n)?.1 = *v; }
        let d = Dyn::new(&q).ok()?;
        let mut x = x0.to_vec();
        let mut o = vec![];
        for k in 0..nn { let uk = &u.data[k * m..(k + 1) * m]; o.extend(d.out(tt[k], &x, uk)); if k + 1 < nn { x = d.step(tt[k], &x, uk, tt[k + 1] - tt[k], 4); } }
        o.iter().all(|v| v.is_finite()).then_some(o)
    };
    let res = |th: &[f64]| sim(th).map(|o| o.iter().zip(&y.data).map(|(a, b)| a - b).collect());
    let (th, rmse, se) = ident::lm(&res, &g.iter().map(|g| g.1).collect::<Vec<_>>(), 100)?;
    let out = sim(&th).unwrap();
    let pv = V::List(g.iter().zip(&th).flat_map(|((n, _), v)| [V::Str(n.clone()), V::Scalar(*v)]).collect());
    Ok(rec(vec![("params", pv), ("values", colv(th)), ("se", colv(se)), ("rmse", V::Scalar(rmse)), ("fit", V::Scalar(ident::fit(&y.data, &out))), ("y", tv(M::from_vec(nn, p, out)))]))
}

pub fn filter(a: &[V], ukf: bool, u: &str) -> R<V> {
    if a.len() < 8 { return Err(format!("butuh 8 argumen. Pemakaian: {}", u)); }
    let s = super::to_sys(&a[0])?;
    let (n, p) = (s.x.len(), s.h.len());
    let d = Dyn::new(&s)?;
    let hx = s.code(&s.jac(&s.h, &s.x))?;
    let h = |x: &[f64], u: &[f64], t: f64| { let mut v = x.to_vec(); v.extend(u); v.push(t); M::from_vec(p, n, hx.iter().map(|c| c.eval(&v)).collect()) };
    let y = ten(&a[1])?;
    let mut um = ten(&a[2])?;
    if s.u.is_empty() { um = z(y.rows, 0); }
    let e = ident::filter(&d, &h, &y, &um, &super::weight(&a[3], n, "Q")?, &super::weight(&a[4], p, "R")?, &ten(&a[5])?.data, &super::weight(&a[6], n, "P0")?, num(&a[7]).ok_or("dt harus angka")?, ukf)?;
    Ok(rec(vec![("x", tv(e.x)), ("sd", tv(e.p)), ("y", tv(e.y))]))
}
