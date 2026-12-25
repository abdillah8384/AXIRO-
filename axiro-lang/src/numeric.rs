//! Metode numerik di atas ekspresi terkompilasi: kuadratur, limit, akar, ODE, BVP, PDE, optimasi.
use crate::linalg::{self as la, C};
use crate::symbolic::{self as sy, Code, E};
use crate::tensor::Tensor as M;

pub type Ps = [(String, f64)];
fn col(v: Vec<f64>) -> M { M::from_vec(v.len(), 1, v) }

// ------------------------------------------------------------------ integral
const XK: [f64; 8] = [0.991455371120812639206854697526329, 0.949107912342758524526189684047851, 0.864864423359769072789712788640926, 0.741531185599394439863864773280788, 0.586087235467691130294144258693, 0.405845151377397166906606412076961, 0.207784955007898467600689403773245, 0.0];
const WK: [f64; 8] = [0.022935322010529224963732008058970, 0.063092092629978553290700663189204, 0.104790010322250183839876322541518, 0.140653259715525918745189590510238, 0.169004726639267902826583426598550, 0.190350578064785409913256402421014, 0.204432940075298892414161999234649, 0.209482141084727828012999174891714];
const WG: [f64; 4] = [0.129484966168869693270611432679082, 0.279705391489276667901467771423780, 0.381830050505118944950369775488975, 0.417959183673469387755102040816327];

pub fn quad(f: &mut dyn FnMut(f64) -> Result<f64, String>, a: f64, b: f64) -> Result<f64, String> {
    if a.is_nan() || b.is_nan() { return Err("integrate: batas NaN".into()); }
    if a == b { return Ok(0.0); }
    if a > b { return quad(f, b, a).map(|x| -x); }
    if a.is_infinite() || b.is_infinite() {
        // x = t/(1 - t^2) atau x = a + t/(1 - t)
        let mut g = |t: f64| -> Result<f64, String> {
            let (x, w) = if a.is_infinite() && b.is_infinite() { let d = 1.0 - t * t; (t / d, (1.0 + t * t) / (d * d)) } else if b.is_infinite() { (a + t / (1.0 - t), (1.0 - t).powi(-2)) } else { (b - t / (1.0 - t), (1.0 - t).powi(-2)) };
            let y = f(x)?;
            Ok(if y == 0.0 { 0.0 } else { y * w })
        };
        return if a.is_infinite() && b.is_infinite() { Ok(quad(&mut g, -1.0, 0.0)? + quad(&mut g, 0.0, 1.0)?) } else { quad(&mut g, 0.0, 1.0) };
    }
    let mut gk = |a: f64, b: f64| -> Result<(f64, f64), String> {
        let (c, h) = (0.5 * (a + b), 0.5 * (b - a));
        let (mut k, mut g) = (0.0, 0.0);
        for i in 0..8 {
            let y = if i == 7 { f(c)? } else { f(c - h * XK[i])? + f(c + h * XK[i])? };
            if !y.is_finite() { return Err(format!("integrate: integran tidak hingga di sekitar {:.6}; pecah selang di titik singular, atau integralnya divergen", c)); }
            k += WK[i] * y;
            if i % 2 == 1 { g += WG[i / 2] * y; }
        }
        Ok((k * h, ((k - g) * h).abs()))
    };
    let mut seg = vec![];
    for i in 0..4 { let w = (b - a) / 4.0; let (p, q) = (a + w * i as f64, if i == 3 { b } else { a + w * (i + 1) as f64 }); let r = gk(p, q)?; seg.push((r.1, r.0, p, q)); }
    let mut n = 0;
    loop {
        let (i, s): (f64, f64) = (seg.iter().map(|s| s.1).sum(), seg.iter().map(|s| s.0).sum());
        let done = s <= 1e-11 * i.abs() + 1e-14;
        n += 1;
        let k = (0..seg.len()).max_by(|&x, &y| seg[x].0.total_cmp(&seg[y].0)).unwrap();
        let (_, _, p, q) = seg[k];
        let m = 0.5 * (p + q);
        if done || n > 1500 || m <= p || m >= q {
            if done || s <= 1e-7 * i.abs() + 1e-9 { return Ok(i); }
            return Err(format!("integrate: tidak konvergen (nilai sementara {:.6e}, taksiran galat {:.1e}); integral mungkin divergen", i, s));
        }
        let (l, r) = (gk(p, m)?, gk(m, q)?);
        seg[k] = (l.1, l.0, p, m);
        seg.push((r.1, r.0, m, q));
    }
}

// ------------------------------------------------------------------ limit
fn side(f: &dyn Fn(f64) -> f64, a: f64, s: f64) -> Result<f64, String> {
    let sc = a.abs().max(1.0);
    let y: Vec<f64> = (2..24).map(|k| f(a + s * sc * 0.5f64.powi(k))).collect();
    let mut best = (f64::INFINITY, f64::NAN);
    let mut prev: Vec<f64> = vec![];
    for (i, &v) in y.iter().enumerate() {
        if !v.is_finite() { if i > 6 { break; } prev.clear(); continue; }
        let mut row = vec![v];
        for j in 0..prev.len().min(6) { let r: f64 = row[j] + (row[j] - prev[j]) / (2f64.powi(j as i32 + 1) - 1.0); row.push(r); }
        if prev.len() >= 3 { let l = row.len() - 1; let e = (row[l] - prev[prev.len() - 1]).abs().max((row[l] - row[l - 1]).abs()); if e < best.0 { best = (e, row[l]); } }
        prev = row;
    }
    if best.0 <= 1e-7 * best.1.abs().max(1.0) { return Ok(best.1); }
    let t: Vec<f64> = y.iter().cloned().filter(|v| !v.is_nan()).collect();
    if t.len() > 8 { let u = &t[t.len() - 6..]; if u.windows(2).all(|w| w[1].signum() == w[0].signum() && (w[1].abs() > 1.2 * w[0].abs() || w[1].is_infinite())) && u[5].abs() > 1e4 { return Ok(f64::INFINITY * u[5].signum()); } }
    Err("limit: tidak konvergen (berosilasi atau tidak ada)".into())
}
pub fn limit(e: &E, x: &str, a: f64, dir: &str, ps: &Ps) -> Result<f64, String> {
    let nm = [x.to_string()];
    let (mut e, a, dir) = if a.is_infinite() { (sy::subs(e, x, &E::Pow(Box::new(E::V(x.into())), Box::new(E::N(-1.0)))), 0.0, if a > 0.0 { "right" } else { "left" }) } else { (e.clone(), a, dir) };
    let near = |e: &E, s: f64| -> Result<f64, String> { let c = Code::new(e, &nm, ps)?; side(&|t| c.eval(&[t]), a, s) };
    // L'Hopital untuk 0/0 dan takhingga/takhingga
    for _ in 0..6 {
        let s = sy::simp(&e);
        let (mut top, mut bot) = (vec![], vec![]);
        for t in if let E::Mul(t) = &s { t.clone() } else { vec![s.clone()] } {
            match &t { E::Pow(b, k) => match **k { E::N(q) if q < 0.0 => bot.push(E::Pow(b.clone(), Box::new(E::N(-q)))), _ => top.push(t.clone()) }, _ => top.push(t.clone()) }
        }
        if bot.is_empty() { break; }
        let (p, q) = (E::Mul(top), E::Mul(bot));
        let (u, v) = (Code::new(&p, &nm, ps)?.eval(&[a]), Code::new(&q, &nm, ps)?.eval(&[a]));
        if (u == 0.0 && v == 0.0) || (u.is_infinite() && v.is_infinite()) {
            let r = E::Mul(vec![sy::diff(&p, x), E::Pow(Box::new(sy::diff(&q, x)), Box::new(E::N(-1.0)))]);
            if r.to_string().len() > 4000 { break; }
            e = r;
        } else { if u.is_finite() && v.is_finite() && v != 0.0 { let w = u / v; let c = Code::new(&s, &nm, ps)?; let h = 1e-7 * a.abs().max(1.0); let ok = |t: f64| { let y = c.eval(&[t]); y.is_finite() && (y - w).abs() < 1e-4 * w.abs().max(1.0) }; if (dir == "left" || ok(a + h)) && (dir == "right" || ok(a - h)) { return Ok(w); } } break; }
    }
    let clean = |v: f64| if (v - v.round()).abs() < 1e-9 { v.round() } else { v };
    match dir {
        "left" => near(&e, -1.0).map(clean),
        "right" => near(&e, 1.0).map(clean),
        "both" => {
            let (l, r) = (near(&e, -1.0)?, near(&e, 1.0)?);
            if l == r || (l - r).abs() <= 1e-6 * l.abs().max(1.0) { Ok(clean(0.5 * (l + r))) } else { Err(format!("limit: tidak ada, limit kiri {} dan limit kanan {}", clean(l), clean(r))) }
        }
        _ => Err("limit: arah harus \"left\", \"right\", atau \"both\"".into()),
    }
}

// ------------------------------------------------------------------ akar persamaan
pub fn bracket_root(c: &Code, mut a: f64, mut b: f64) -> Result<f64, String> {
    let (mut fa, mut fb) = (c.eval(&[a]), c.eval(&[b]));
    if fa == 0.0 { return Ok(a); }
    if fb == 0.0 { return Ok(b); }
    if !(fa * fb < 0.0) { return Err(format!("solve_eq: f({}) = {:.6} dan f({}) = {:.6} harus berlainan tanda", a, fa, b, fb)); }
    let f0 = fa.abs().max(fb.abs());
    let (mut x, mut fx) = (a, fa);
    for k in 0..300 {
        // regula falsi Illinois diselingi bagi dua
        x = if k % 3 == 2 { 0.5 * (a + b) } else { b - fb * (b - a) / (fb - fa) };
        if !(x > a.min(b) && x < a.max(b)) { x = 0.5 * (a + b); }
        fx = c.eval(&[x]);
        if !fx.is_finite() { return Err(format!("solve_eq: f tidak terdefinisi di {}", x)); }
        if fx == 0.0 { break; }
        if fx * fb < 0.0 { a = b; fa = fb; } else { fa *= 0.5; }
        if fa == 0.0 { fa = c.eval(&[a]); }
        b = x; fb = fx;
        if (b - a).abs() <= 4.0 * f64::EPSILON * x.abs().max(1e-300) { break; }
    }
    if fx.abs() > f0 { return Err(format!("solve_eq: tanda berganti di {} karena singularitas, bukan akar", x)); }
    Ok(x)
}
pub struct Sys { pub f: Vec<Code>, pub j: Vec<Code>, pub n: usize }
impl Sys {
    /// names = variabel; ts = nama tambahan di depan (mis. "t").
    pub fn new(f: &[E], names: &[String], pre: &[&str], ps: &Ps) -> Result<Sys, String> {
        let all: Vec<String> = pre.iter().map(|s| s.to_string()).chain(names.iter().cloned()).collect();
        let c = |e: &E| Code::new(e, &all, ps);
        Ok(Sys { f: f.iter().map(c).collect::<Result<_, _>>()?, j: f.iter().flat_map(|g| names.iter().map(move |x| sy::diff(g, x))).map(|e| c(&e)).collect::<Result<_, _>>()?, n: names.len() })
    }
    pub fn val(&self, x: &[f64]) -> Vec<f64> { self.f.iter().map(|c| c.eval(x)).collect() }
    pub fn jac(&self, x: &[f64]) -> M { M::from_vec(self.f.len(), self.n, self.j.iter().map(|c| c.eval(x)).collect()) }
}
fn nrm(v: &[f64]) -> f64 { v.iter().map(|x| x * x).sum::<f64>().sqrt() }
pub fn newton_sys(s: &Sys, x0: &[f64]) -> Result<(Vec<f64>, usize), String> {
    let mut x = x0.to_vec();
    let mut r = s.val(&x);
    if r.iter().any(|v| !v.is_finite()) { return Err("solve_system: fungsi tidak terdefinisi di titik awal".into()); }
    for k in 0..200 {
        let e = nrm(&r);
        let sc = nrm(&x).max(1.0);
        let j = s.jac(&x);
        if j.data.iter().any(|v| !v.is_finite()) { return Err("solve_system: Jacobian tidak terdefinisi".into()); }
        let d = la::mm(&la::pinv(&j)?, &col(r.clone())).data;
        if e == 0.0 || (nrm(&d) <= 1e-14 * sc && e < 1e-8) { return Ok((x, k)); }
        let mut t = 1.0;
        loop {
            let y: Vec<f64> = x.iter().zip(&d).map(|(a, b)| a - t * b).collect();
            let q = s.val(&y);
            let en = nrm(&q);
            if en.is_finite() && en < e * (1.0 - 1e-4 * t) { x = y; r = q; break; }
            t *= 0.5;
            if t < 1e-12 {
                let js = j.data.iter().fold(0.0f64, |m, v| m.max(v.abs()));
                if e <= 1e-12 * (1.0 + js * sc) { return Ok((x, k)); }
                return Err(format!("solve_system: tidak konvergen dari titik awal ini (sisa {:.3e}); coba titik awal lain", e));
            }
        }
    }
    let e = nrm(&r);
    if e < 1e-8 { Ok((x, 200)) } else { Err(format!("solve_system: tidak konvergen (sisa {:.3e})", e)) }
}

// ------------------------------------------------------------------ ODE
type Rhs<'a> = &'a dyn Fn(f64, &[f64]) -> Vec<f64>;
fn err_norm(e: &[f64], a: &[f64], b: &[f64], rt: f64, at: f64) -> f64 { (e.iter().enumerate().map(|(i, x)| (x / (at + rt * a[i].abs().max(b[i].abs()))).powi(2)).sum::<f64>() / e.len() as f64).sqrt() }
fn drive(step: &mut dyn FnMut(f64, &[f64], f64) -> Option<(Vec<f64>, Vec<f64>)>, y0: &[f64], t0: f64, t1: f64, n: usize, rt: f64, at: f64, ord: f64) -> Result<(Vec<f64>, Vec<f64>, usize), String> {
    let (mut t, mut y) = (t0, y0.to_vec());
    let dir = (t1 - t0).signum();
    let mut h = ((t1 - t0) / 100.0).abs();
    let (mut ts, mut ys, mut cnt) = (vec![t0], y0.to_vec(), 0);
    for k in 1..n {
        let te = if k == n - 1 { t1 } else { t0 + (t1 - t0) * k as f64 / (n - 1) as f64 };
        while (te - t) * dir > 0.0 {
            let rem = (te - t).abs();
            let last = h >= rem * (1.0 - 1e-12);
            let g = if last { rem } else { h };
            cnt += 1;
            if cnt > 2_000_000 { return Err(format!("ODE: terlalu banyak langkah di t = {:.6}; bila sistem kaku, pakai ode_stiff", t)); }
            let e = match step(t, &y, g * dir) { Some((yn, e)) if yn.iter().chain(&e).all(|v| v.is_finite()) => { let q = err_norm(&e, &y, &yn, rt, at); if q <= 1.0 { t = if last { te } else { t + g * dir }; y = yn; } q } _ => 1e6 };
            let f = (0.9 * e.max(1e-10).powf(-1.0 / ord)).clamp(0.2, 5.0);
            if e > 1.0 { h = g * f.min(0.9); } else if !last || g * f > h { h = g * f; }
            if h < 1e-14 * t.abs().max((t1 - t0).abs()) { return Err(format!("ODE: solusi tidak dapat dilanjutkan melewati t = {:.8} (kemungkinan singular)", t)); }
        }
        ts.push(te); ys.extend(&y);
    }
    Ok((ts, ys, cnt))
}
pub fn ode45(f: Rhs, y0: &[f64], t0: f64, t1: f64, n: usize, rt: f64, at: f64) -> Result<(Vec<f64>, Vec<f64>, usize), String> {
    const A: [&[f64]; 6] = [&[0.2], &[3.0 / 40.0, 9.0 / 40.0], &[44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0], &[19372.0 / 6561.0, -25360.0 / 2187.0, 64448.0 / 6561.0, -212.0 / 729.0],
        &[9017.0 / 3168.0, -355.0 / 33.0, 46732.0 / 5247.0, 49.0 / 176.0, -5103.0 / 18656.0], &[35.0 / 384.0, 0.0, 500.0 / 1113.0, 125.0 / 192.0, -2187.0 / 6784.0, 11.0 / 84.0]];
    const CC: [f64; 6] = [0.2, 0.3, 0.8, 8.0 / 9.0, 1.0, 1.0];
    const EE: [f64; 7] = [71.0 / 57600.0, 0.0, -71.0 / 16695.0, 71.0 / 1920.0, -17253.0 / 339200.0, 22.0 / 525.0, -1.0 / 40.0];
    let mut st = |t: f64, y: &[f64], h: f64| {
        let mut k = vec![f(t, y)];
        let mut z = y.to_vec();
        for s in 0..6 { z = (0..y.len()).map(|i| y[i] + h * A[s].iter().zip(&k).map(|(a, k)| a * k[i]).sum::<f64>()).collect(); k.push(f(t + CC[s] * h, &z)); }
        let e = (0..y.len()).map(|i| h * EE.iter().zip(&k).map(|(a, k)| a * k[i]).sum::<f64>()).collect();
        Some((z, e))
    };
    drive(&mut st, y0, t0, t1, n, rt, at, 5.0)
}
/// Ekstrapolasi Euler implisit-linear (orde 6) dengan Jacobian simbolik, untuk sistem kaku.
pub fn ode_stiff(s: &Sys, y0: &[f64], t0: f64, t1: f64, n: usize, rt: f64, at: f64) -> Result<(Vec<f64>, Vec<f64>, usize), String> {
    let d = y0.len();
    let arg = |t: f64, y: &[f64]| { let mut a = vec![t]; a.extend(y); a };
    let mut st = |t: f64, y: &[f64], h: f64| {
        let j = s.jac(&arg(t, y));
        let mut tab: Vec<Vec<f64>> = vec![];
        for k in 1..=6usize {
            let m = h / k as f64;
            let mut a = la::axpby(&j, -m, &j, 0.0);
            for i in 0..d { a.data[i * d + i] += 1.0; }
            let f = la::lu(&a).ok()?;
            if f.3 == 0.0 { return None; }
            let mut z = y.to_vec();
            for q in 1..=k { let r = col(s.val(&arg(t + m * q as f64, &z)).iter().map(|v| v * m).collect()); for (a, b) in z.iter_mut().zip(la::lu_apply(&f, &r).data) { *a += b; } }
            let mut row = vec![z];
            for q in 0..k - 1 { let c = 1.0 / (k as f64 / (k - 1 - q) as f64 - 1.0); let v = (0..d).map(|i| row[q][i] + c * (row[q][i] - tab[q][i])).collect(); row.push(v); }
            tab = row;
        }
        let e = (0..d).map(|i| tab[5][i] - tab[4][i]).collect();
        Some((tab[5].clone(), e))
    };
    drive(&mut st, y0, t0, t1, n, rt, at, 6.0)
}
fn tridiag(a: &[f64], b: &[f64], c: &[f64], d: &[f64]) -> Option<Vec<f64>> {
    let n = b.len();
    let (mut cp, mut dp) = (vec![0.0; n], vec![0.0; n]);
    for i in 0..n {
        let m = b[i] - if i > 0 { a[i] * cp[i - 1] } else { 0.0 };
        if m == 0.0 || !m.is_finite() { return None; }
        cp[i] = c[i] / m;
        dp[i] = (d[i] - if i > 0 { a[i] * dp[i - 1] } else { 0.0 }) / m;
    }
    for i in (0..n - 1).rev() { dp[i] -= cp[i] * dp[i + 1]; }
    Some(dp)
}
/// y'' = f(x, y, dy), y(a) = ya, y(b) = yb. Beda hingga orde 2 + Newton teredam.
pub fn bvp(f: &E, a: f64, b: f64, ya: f64, yb: f64, n: usize, ps: &Ps) -> Result<(Vec<f64>, Vec<f64>), String> {
    let s = Sys::new(std::slice::from_ref(f), &["y".into(), "dy".into()], &["x"], ps)?;
    let h = (b - a) / (n - 1) as f64;
    let x: Vec<f64> = (0..n).map(|i| a + h * i as f64).collect();
    let mut y: Vec<f64> = (0..n).map(|i| ya + (yb - ya) * i as f64 / (n - 1) as f64).collect();
    let m = n - 2;
    let res = |y: &[f64]| -> Vec<f64> { (1..=m).map(|i| (y[i + 1] - 2.0 * y[i] + y[i - 1]) / (h * h) - s.f[0].eval(&[x[i], y[i], (y[i + 1] - y[i - 1]) / (2.0 * h)])).collect() };
    let mut r = res(&y);
    for _ in 0..100 {
        let (mut l, mut d, mut u) = (vec![0.0; m], vec![0.0; m], vec![0.0; m]);
        for i in 0..m {
            let j = i + 1;
            let q = [x[j], y[j], (y[j + 1] - y[j - 1]) / (2.0 * h)];
            let (fy, fd) = (s.j[0].eval(&q), s.j[1].eval(&q));
            l[i] = 1.0 / (h * h) + fd / (2.0 * h); u[i] = 1.0 / (h * h) - fd / (2.0 * h); d[i] = -2.0 / (h * h) - fy;
        }
        let dy = tridiag(&l, &d, &u, &r).ok_or("bvp: sistem singular; solusi mungkin tidak tunggal")?;
        let e = nrm(&r);
        if !e.is_finite() { return Err("bvp: ruas kanan tidak terdefinisi".into()); }
        let mut t = 1.0;
        loop {
            let z: Vec<f64> = (0..n).map(|i| if i == 0 || i == n - 1 { y[i] } else { y[i] - t * dy[i - 1] }).collect();
            let q = res(&z);
            let small = nrm(&dy) <= 1e-10 * nrm(&y).max(1.0);
            if nrm(&q) < e || small { y = z; r = q; if small { return Ok((x, y)); } break; }
            t *= 0.5;
            if t < 1e-10 { return Err(format!("bvp: tidak konvergen (sisa {:.3e})", e)); }
        }
    }
    Err("bvp: tidak konvergen dalam 100 iterasi".into())
}
/// u_t = f(x, t, u, ux, uxx), Dirichlet. Crank-Nicolson + Newton.
#[allow(clippy::too_many_arguments)]
pub fn pde1d(f: &E, u0: &E, gl: &E, gr: &E, a: f64, b: f64, nx: usize, t1: f64, nt: usize, ps: &Ps) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>), String> {
    let s = Sys::new(std::slice::from_ref(f), &["u".into(), "ux".into(), "uxx".into()], &["x", "t"], ps)?;
    let h = (b - a) / (nx - 1) as f64;
    let x: Vec<f64> = (0..nx).map(|i| a + h * i as f64).collect();
    let c0 = Code::new(u0, &["x".into()], ps)?;
    let (cl, cr) = (Code::new(gl, &["t".into()], ps)?, Code::new(gr, &["t".into()], ps)?);
    let mut u: Vec<f64> = x.iter().map(|x| c0.eval(&[*x])).collect();
    let dt = t1 / nt as f64;
    let (mut ts, mut all) = (vec![0.0], u.clone());
    let arg = |u: &[f64], i: usize, t: f64| [x[i], t, u[i], (u[i + 1] - u[i - 1]) / (2.0 * h), (u[i + 1] - 2.0 * u[i] + u[i - 1]) / (h * h)];
    let m = nx - 2;
    for k in 1..=nt {
        let (tp, tn) = (dt * (k - 1) as f64, dt * k as f64);
        // dua langkah pertama: Euler implisit setengah langkah agar data awal kasar tidak berosilasi
        let sub: &[(f64, f64, f64)] = &if k <= 2 { vec![(tp, tp + 0.5 * dt, 1.0), (tp + 0.5 * dt, tn, 1.0)] } else { vec![(tp, tn, 0.5)] };
        for &(ta, tb, th) in sub {
            let g = tb - ta;
            let old: Vec<f64> = (1..=m).map(|i| u[i] + if th < 1.0 { (1.0 - th) * g * s.f[0].eval(&arg(&u, i, ta)) } else { 0.0 }).collect();
            u[0] = cl.eval(&[tb]); u[nx - 1] = cr.eval(&[tb]);
            let mut ok = false;
            for _ in 0..50 {
                let (mut l, mut d, mut up, mut r) = (vec![0.0; m], vec![0.0; m], vec![0.0; m], vec![0.0; m]);
                for i in 0..m {
                    let q = arg(&u, i + 1, tb);
                    let (fu, f1, f2) = (s.j[0].eval(&q), s.j[1].eval(&q), s.j[2].eval(&q));
                    r[i] = u[i + 1] - th * g * s.f[0].eval(&q) - old[i];
                    l[i] = -th * g * (f2 / (h * h) - f1 / (2.0 * h)); up[i] = -th * g * (f2 / (h * h) + f1 / (2.0 * h)); d[i] = 1.0 - th * g * (fu - 2.0 * f2 / (h * h));
                }
                let dl = tridiag(&l, &d, &up, &r).ok_or_else(|| format!("pde1d: gagal di t = {:.6}", tb))?;
                for i in 0..m { u[i + 1] -= dl[i]; }
                if nrm(&dl) <= 1e-10 * nrm(&u).max(1.0) { ok = true; break; }
            }
            if !ok || u.iter().any(|v| !v.is_finite()) { return Err(format!("pde1d: Newton tidak konvergen di t = {:.6}; perkecil langkah waktu", tb)); }
        }
        ts.push(tn); all.extend(&u);
    }
    Ok((x, ts, all))
}
/// u_tt = c^2 u_xx, ujung tetap nol; leapfrog.
#[allow(clippy::too_many_arguments)]
pub fn wave1d(c: f64, a: f64, b: f64, nx: usize, t1: f64, nt: usize, u0: &E, v0: &E, ps: &Ps) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>), String> {
    let (h, dt) = ((b - a) / (nx - 1) as f64, t1 / nt as f64);
    let r = c * dt / h;
    if r.abs() > 1.0 + 1e-12 { return Err(format!("wave1d: tidak stabil, c*dt/dx = {:.4} > 1; pakai langkah waktu >= {}", r.abs(), (c.abs() * t1 / h).ceil())); }
    let x: Vec<f64> = (0..nx).map(|i| a + h * i as f64).collect();
    let (cu, cv) = (Code::new(u0, &["x".into()], ps)?, Code::new(v0, &["x".into()], ps)?);
    let mut p: Vec<f64> = x.iter().map(|x| cu.eval(&[*x])).collect();
    p[0] = 0.0; p[nx - 1] = 0.0;
    let mut u = p.clone();
    for i in 1..nx - 1 { u[i] = p[i] + dt * cv.eval(&[x[i]]) + 0.5 * r * r * (p[i + 1] - 2.0 * p[i] + p[i - 1]); }
    let (mut ts, mut all) = (vec![0.0, dt], p.clone());
    all.extend(&u);
    for k in 2..=nt { let mut z = vec![0.0; nx]; for i in 1..nx - 1 { z[i] = 2.0 * u[i] - p[i] + r * r * (u[i + 1] - 2.0 * u[i] + u[i - 1]); } p = u; u = z; ts.push(dt * k as f64); all.extend(&u); }
    Ok((x, ts, all))
}
/// u_xx + u_yy = f(x, y), u = g(x, y) di batas; baris = y, kolom = x. Gradien konjugat.
#[allow(clippy::too_many_arguments)]
pub fn poisson2d(f: &E, g: &E, ax: f64, bx: f64, ay: f64, by: f64, nx: usize, ny: usize, ps: &Ps) -> Result<M, String> {
    let nm = ["x".to_string(), "y".to_string()];
    let (cf, cg) = (Code::new(f, &nm, ps)?, Code::new(g, &nm, ps)?);
    let (hx, hy) = ((bx - ax) / (nx - 1) as f64, (by - ay) / (ny - 1) as f64);
    let (wx, wy) = (1.0 / (hx * hx), 1.0 / (hy * hy));
    let mut u = M::zeros(ny, nx);
    let bd = |i: usize, j: usize| i == 0 || j == 0 || i == ny - 1 || j == nx - 1;
    for i in 0..ny { for j in 0..nx { if bd(i, j) { u.data[i * nx + j] = cg.eval(&[ax + hx * j as f64, ay + hy * i as f64]); } } }
    let ap = |v: &[f64]| { let mut o = vec![0.0; nx * ny]; for i in 1..ny - 1 { for j in 1..nx - 1 { let k = i * nx + j; o[k] = 2.0 * (wx + wy) * v[k] - wx * (v[k - 1] + v[k + 1]) - wy * (v[k - nx] + v[k + nx]); } } o };
    let q = ap(&u.data);
    let mut r = vec![0.0; nx * ny];
    for i in 1..ny - 1 { for j in 1..nx - 1 { r[i * nx + j] = -cf.eval(&[ax + hx * j as f64, ay + hy * i as f64]) - q[i * nx + j]; } }
    let mut p = r.clone();
    let mut rs: f64 = r.iter().map(|v| v * v).sum();
    let r0 = rs;
    if !r0.is_finite() { return Err("poisson2d: f atau g tidak terdefinisi di grid".into()); }
    for _ in 0..20 * (nx + ny) {
        if rs <= 1e-24 * r0 || rs == 0.0 { break; }
        let q = ap(&p);
        let al = rs / p.iter().zip(&q).map(|(a, b)| a * b).sum::<f64>();
        for k in 0..nx * ny { u.data[k] += al * p[k]; r[k] -= al * q[k]; }
        let rn: f64 = r.iter().map(|v| v * v).sum();
        for k in 0..nx * ny { p[k] = r[k] + rn / rs * p[k]; }
        rs = rn;
    }
    if rs > 1e-16 * r0 { return Err("poisson2d: gradien konjugat tidak konvergen".into()); }
    Ok(u)
}

// ------------------------------------------------------------------ optimasi
/// BFGS dengan gradien eksak. (x, f, |g|, iterasi)
pub fn bfgs(fg: &dyn Fn(&[f64]) -> (f64, Vec<f64>), x0: &[f64], tol: f64, maxit: usize) -> Result<(Vec<f64>, f64, f64, usize), String> {
    let n = x0.len();
    let mut x = x0.to_vec();
    let (mut f, mut g) = fg(&x);
    if !f.is_finite() || g.iter().any(|v| !v.is_finite()) { return Err("fungsi atau gradien tidak terdefinisi di titik awal".into()); }
    let mut h = la::eye(n);
    let mut fresh = true;
    let gn = |g: &[f64]| g.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    for it in 0..maxit {
        if gn(&g) <= tol { return Ok((x, f, gn(&g), it)); }
        let mut d: Vec<f64> = (0..n).map(|i| -(0..n).map(|j| h.data[i * n + j] * g[j]).sum::<f64>()).collect();
        let mut sl: f64 = d.iter().zip(&g).map(|(a, b)| a * b).sum();
        if !(sl < 0.0) { h = la::eye(n); fresh = true; d = g.iter().map(|v| -v).collect(); sl = -g.iter().map(|v| v * v).sum::<f64>(); }
        let mut t = if fresh { (1.0 / nrm(&g)).min(1.0) } else { 1.0 };
        // pencarian garis Wolfe lewat bagi dua
        let (mut lo, mut hi) = (0.0, f64::INFINITY);
        let mut got = None;
        for _ in 0..80 {
            let y: Vec<f64> = x.iter().zip(&d).map(|(a, b)| a + t * b).collect();
            let (fy, gy) = fg(&y);
            let ok = fy.is_finite() && gy.iter().all(|v| v.is_finite());
            if !ok || fy > f + 1e-4 * t * sl + 1e-15 * f.abs() { hi = t; }
            else { let s2: f64 = gy.iter().zip(&d).map(|(a, b)| a * b).sum(); got = Some((y, fy, gy)); if s2 < 0.9 * sl { lo = t; } else { break; } }
            t = if hi.is_infinite() { 2.0 * lo.max(t) } else { 0.5 * (lo + hi) };
            if t > 1e20 { return Err("fungsi tampak tidak terbatas ke bawah".into()); }
            if hi - lo < 1e-18 { break; }
        }
        let Some((y, fy, gy)) = got else { if fresh { return Ok((x, f, gn(&g), it)); } h = la::eye(n); fresh = true; continue };
        if fy < -1e100 { return Err("fungsi tampak tidak terbatas ke bawah".into()); }
        let s: Vec<f64> = y.iter().zip(&x).map(|(a, b)| a - b).collect();
        let q: Vec<f64> = gy.iter().zip(&g).map(|(a, b)| a - b).collect();
        let sq: f64 = s.iter().zip(&q).map(|(a, b)| a * b).sum();
        if sq > 1e-14 * nrm(&s) * nrm(&q) && sq > 0.0 {
            if fresh { let c = sq / q.iter().map(|v| v * v).sum::<f64>(); for i in 0..n { h.data[i * n + i] = c; } fresh = false; }
            let hq: Vec<f64> = (0..n).map(|i| (0..n).map(|j| h.data[i * n + j] * q[j]).sum()).collect();
            let qh: f64 = q.iter().zip(&hq).map(|(a, b)| a * b).sum();
            for i in 0..n { for j in 0..n { h.data[i * n + j] += (1.0 + qh / sq) * s[i] * s[j] / sq - (hq[i] * s[j] + s[i] * hq[j]) / sq; } }
        }
        x = y; f = fy; g = gy;
    }
    let e = gn(&g);
    Ok((x, f, e, maxit))
}
pub struct Nlp { pub x: Vec<f64>, pub f: f64, pub grad: f64, pub viol: f64, pub mult: Vec<f64>, pub iters: usize }
/// min f s.t. c_i <= 0 atau c_i == 0; Lagrangian teraugmentasi.
pub fn nlp(f: &E, cons: &[(E, bool)], names: &[String], x0: &[f64], ps: &Ps) -> Result<Nlp, String> {
    let mut es = vec![f.clone()];
    es.extend(cons.iter().map(|c| c.0.clone()));
    let s = Sys::new(&es, names, &[], ps)?;
    let (n, m) = (names.len(), cons.len());
    if m == 0 { let (x, f, g, it) = bfgs(&|x| (s.f[0].eval(x), s.j.iter().map(|c| c.eval(x)).collect()), x0, 1e-9, 2000)?; return Ok(Nlp { x, f, grad: g, viol: 0.0, mult: vec![], iters: it }); }
    let (mut x, mut lam, mut rho) = (x0.to_vec(), vec![0.0; m], 10.0);
    let (mut its, mut last) = (0, f64::INFINITY);
    let viol = |c: &[f64]| cons.iter().zip(c).fold(0.0f64, |v, (k, c)| v.max(if k.1 { c.abs() } else { *c }));
    let mut out = None;
    for k in 0..60 {
        let fg = |x: &[f64]| {
            let c = s.val(x);
            let mut v = c[0];
            let mut w = vec![1.0];
            for i in 0..m { let t = lam[i] + rho * c[i + 1]; if cons[i].1 || t > 0.0 { v += (t * t - lam[i] * lam[i]) / (2.0 * rho); w.push(t) } else { v -= lam[i] * lam[i] / (2.0 * rho); w.push(0.0) } }
            let g = (0..n).map(|j| (0..=m).map(|i| if w[i] != 0.0 { w[i] * s.j[i * n + j].eval(x) } else { 0.0 }).sum()).collect();
            (v, g)
        };
        let (y, _, _, it) = bfgs(&fg, &x, (1e-3 * 0.1f64.powi(k)).max(1e-9), 1000)?;
        its += it; x = y;
        let c = s.val(&x);
        for i in 0..m { let t = lam[i] + rho * c[i + 1]; lam[i] = if cons[i].1 { t } else { t.max(0.0) }; }
        let v = viol(&c[1..]);
        let comp = (0..m).filter(|&i| !cons[i].1).fold(0.0f64, |a, i| a.max((lam[i] * c[i + 1]).abs()));
        let g = (0..n).map(|j| (s.j[j].eval(&x) + (0..m).map(|i| lam[i] * s.j[(i + 1) * n + j].eval(&x)).sum::<f64>()).abs()).fold(0.0, f64::max);
        let ls = 1.0 + lam.iter().fold(0.0f64, |a, b| a.max(b.abs()));
        out = Some(Nlp { x: x.clone(), f: c[0], grad: (g / ls).max(comp / ls), viol: v, mult: lam.clone(), iters: its });
        if v < 1e-9 && g < 1e-7 * ls && comp < 1e-7 * ls { break; }
        if v > 0.25 * last && rho < 1e9 { rho *= 10.0; }
        last = v;
    }
    Ok(out.unwrap())
}
/// Program nonlinear lewat SQP `axiro-solver`; `lo`/`hi` batas tiap variabel.
pub fn nlp_sqp(f: &E, cons: &[(E, bool)], names: &[String], x0: &[f64], lo: &[f64], hi: &[f64], ps: &Ps) -> Result<Nlp, String> {
    let mut es = vec![f.clone()];
    es.extend(cons.iter().map(|c| c.0.clone()));
    let s = Sys::new(&es, names, &[], ps)?;
    let n = names.len();
    let ev = |x: &[f64], d: bool| axiro_solver::nlp::Eval { f: s.f[0].eval(x), c: s.f[1..].iter().map(|c| c.eval(x)).collect(), g: if d { s.j[..n].iter().map(|c| c.eval(x)).collect() } else { vec![] }, j: if d { s.j[n..].iter().map(|c| c.eval(x)).collect() } else { vec![] } };
    let eq: Vec<bool> = cons.iter().map(|c| c.1).collect();
    let r = axiro_solver::nlp::sqp(&ev, &eq, x0, lo, hi, &Default::default());
    if !r.f.is_finite() { return Err("fungsi tidak terdefinisi pada tebakan awal".into()); }
    Ok(Nlp { f: r.f, grad: r.kkt, viol: r.viol, mult: r.mult, iters: r.iters, x: r.x })
}
/// Pencarian global tanpa turunan (DE atau PSO) pada kotak [lo, hi].
pub fn global_min(f: &E, cons: &[(E, bool)], names: &[String], lo: &[f64], hi: &[f64], o: &axiro_solver::meta::Opts, ps: &Ps) -> Result<axiro_solver::meta::Solution, String> {
    let all: Vec<String> = names.to_vec();
    let c = cons.iter().map(|c| Ok((Code::new(&c.0, &all, ps)?, c.1))).collect::<Result<Vec<_>, String>>()?;
    let f = Code::new(f, &all, ps)?;
    axiro_solver::meta::minimize(&|x: &[f64]| (f.eval(x), c.iter().map(|(g, eq)| { let v = g.eval(x); if *eq { (v.abs() - 1e-6).max(0.0) } else { v.max(0.0) } }).sum()), lo, hi, o)
}
/// Ekspresi simbolik ke bentuk solver luar.
pub fn external_expr(e: &E, names: &[String], ps: &Ps) -> Result<axiro_bridge::model::Ex, String> {
    use axiro_bridge::model::Ex as X;
    let b = |e: &E| external_expr(e, names, ps).map(Box::new);
    let num = |v: f64| Box::new(X::Num(v));
    Ok(match e {
        E::N(v) => X::Num(*v),
        E::V(n) => match names.iter().position(|q| q == n) { Some(i) => X::Var(i), None => X::Num(ps.iter().find(|p| p.0 == *n).map(|p| p.1).or(match n.as_str() { "pi" => Some(std::f64::consts::PI), "e" => Some(std::f64::consts::E), _ => None }).ok_or_else(|| format!("'{}' bukan variabel maupun parameter", n))?) },
        E::Add(v) => X::Sum(v.iter().map(|x| external_expr(x, names, ps)).collect::<Result<_, _>>()?),
        E::Mul(v) => { let mut it = v.iter(); let mut a = it.next().map(|x| external_expr(x, names, ps)).unwrap_or(Ok(X::Num(1.0)))?; for x in it { a = X::Mul(Box::new(a), b(x)?); } a }
        E::Pow(x, y) => match &**y { E::N(p) if *p == -1.0 => X::Div(num(1.0), b(x)?), E::N(p) if *p < 0.0 => X::Div(num(1.0), Box::new(X::Pow(b(x)?, num(-p)))), E::N(p) if *p == 0.5 => X::Fun("sqrt", b(x)?), _ => X::Pow(b(x)?, b(y)?) },
        E::F(g, x) => match g.name() {
            "sigmoid" => X::Div(num(1.0), Box::new(X::Sum(vec![X::Num(1.0), X::Fun("exp", Box::new(X::Mul(num(-1.0), b(x)?)))]))),
            "softplus" => X::Fun("log", Box::new(X::Sum(vec![X::Num(1.0), X::Fun("exp", b(x)?)]))),
            n if axiro_bridge::model::op(n).is_some() => X::Fun(n, b(x)?),
            n => return Err(format!("fungsi '{}' tidak didukung solver luar", n)),
        },
    })
}
/// Levenberg-Marquardt. (p, rss, J'J)
pub fn curve_fit(e: &E, x: &str, xd: &[f64], yd: &[f64], names: &[String], p0: &[f64], ps: &Ps) -> Result<(Vec<f64>, f64, M), String> {
    let s = Sys::new(std::slice::from_ref(e), names, &[x], ps)?;
    let n = names.len();
    let arg = |i: usize, p: &[f64]| { let mut a = vec![xd[i]]; a.extend(p); a };
    let rss = |p: &[f64]| (0..xd.len()).map(|i| (yd[i] - s.f[0].eval(&arg(i, p))).powi(2)).sum::<f64>();
    let mut p = p0.to_vec();
    let mut r = rss(&p);
    if !r.is_finite() { return Err("curve_fit: model tidak terdefinisi pada tebakan awal".into()); }
    let mut mu = 1e-3;
    let sst: f64 = yd.iter().map(|y| y * y).sum();
    for _ in 0..1000 {
        let mut j = M::zeros(xd.len(), n);
        let mut res = vec![0.0; xd.len()];
        for i in 0..xd.len() { let a = arg(i, &p); res[i] = yd[i] - s.f[0].eval(&a); for k in 0..n { j.data[i * n + k] = s.j[k].eval(&a); } }
        let jt = j.transpose();
        let (h, g) = (la::mm(&jt, &j), la::mm(&jt, &col(res)));
        let conv;
        loop {
            let mut a = h.clone();
            for k in 0..n { a.data[k * n + k] += mu * h.data[k * n + k].max(1e-12); }
            if let Ok(d) = la::solve(&a, &g) {
                let q: Vec<f64> = p.iter().zip(&d.data).map(|(a, b)| a + b).collect();
                let rn = rss(&q);
                if rn.is_finite() && rn <= r { conv = nrm(&d.data) <= 1e-11 * nrm(&p).max(1e-11) || r <= 1e-28 * sst; p = q; r = rn; mu = (mu * 0.2).max(1e-15); break; }
            }
            mu *= 4.0;
            if mu > 1e16 { conv = true; break; }
        }
        if conv { return Ok((p, r, h)); }
    }
    Err("curve_fit: tidak konvergen; coba tebakan awal lain".into())
}

pub fn fft(re: &mut Vec<f64>, im: &mut Vec<f64>, inv: bool) {
    let n = re.len();
    if n <= 1 { return; }
    if !n.is_power_of_two() { // Bluestein
        let m = (2 * n - 1).next_power_of_two();
        let sg = if inv { 1.0 } else { -1.0 };
        let w: Vec<C> = (0..n).map(|k| { let a = sg * std::f64::consts::PI * ((k * k) % (2 * n)) as f64 / n as f64; C(a.cos(), a.sin()) }).collect();
        let (mut ar, mut ai, mut br, mut bi) = (vec![0.0; m], vec![0.0; m], vec![0.0; m], vec![0.0; m]);
        for k in 0..n { ar[k] = re[k] * w[k].0 - im[k] * w[k].1; ai[k] = re[k] * w[k].1 + im[k] * w[k].0; br[k] = w[k].0; bi[k] = -w[k].1; if k > 0 { br[m - k] = br[k]; bi[m - k] = bi[k]; } }
        fft(&mut ar, &mut ai, false); fft(&mut br, &mut bi, false);
        for k in 0..m { let (x, y) = (ar[k] * br[k] - ai[k] * bi[k], ar[k] * bi[k] + ai[k] * br[k]); ar[k] = x; ai[k] = y; }
        fft(&mut ar, &mut ai, true);
        let s = if inv { 1.0 / n as f64 } else { 1.0 };
        for k in 0..n { re[k] = s * (ar[k] * w[k].0 - ai[k] * w[k].1); im[k] = s * (ar[k] * w[k].1 + ai[k] * w[k].0); }
        return;
    }
    let mut j = 0;
    for i in 1..n { let mut b = n >> 1; while j & b != 0 { j ^= b; b >>= 1; } j ^= b; if i < j { re.swap(i, j); im.swap(i, j); } }
    let mut l = 2;
    while l <= n {
        let h = l / 2;
        for k in 0..h {
            let a = if inv { 2.0 } else { -2.0 } * std::f64::consts::PI * k as f64 / l as f64;
            let (c, s) = (a.cos(), a.sin());
            for i in (k..n).step_by(l) { let (x, y) = (re[i + h] * c - im[i + h] * s, re[i + h] * s + im[i + h] * c); re[i + h] = re[i] - x; im[i + h] = im[i] - y; re[i] += x; im[i] += y; }
        }
        l *= 2;
    }
    if inv { for v in re.iter_mut().chain(im.iter_mut()) { *v /= n as f64; } }
}
/// Spline kubik alami.
pub fn spline(x: &[f64], y: &[f64], q: &[f64]) -> Vec<f64> {
    let n = x.len();
    let mut m = vec![0.0; n];
    if n > 2 {
        let k = n - 2;
        let h: Vec<f64> = x.windows(2).map(|w| w[1] - w[0]).collect();
        let (mut a, mut b, mut c, mut d) = (vec![0.0; k], vec![0.0; k], vec![0.0; k], vec![0.0; k]);
        for i in 0..k { a[i] = h[i]; b[i] = 2.0 * (h[i] + h[i + 1]); c[i] = h[i + 1]; d[i] = 6.0 * ((y[i + 2] - y[i + 1]) / h[i + 1] - (y[i + 1] - y[i]) / h[i]); }
        m[1..n - 1].copy_from_slice(&tridiag(&a, &b, &c, &d).unwrap());
    }
    q.iter().map(|&t| { let i = x.partition_point(|v| *v <= t).clamp(1, n - 1) - 1; let h = x[i + 1] - x[i]; let (a, b) = ((x[i + 1] - t) / h, (t - x[i]) / h); a * y[i] + b * y[i + 1] + ((a * a * a - a) * m[i] + (b * b * b - b) * m[i + 1]) * h * h / 6.0 }).collect()
}
