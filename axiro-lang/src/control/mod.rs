//! Teori kendali AXIRO: sistem linear dan nonlinear, kontinu dan diskret, SISO sampai MIMO.
//!
//! [`lti`] sistem linear, [`sys`] blok `system`, [`run`] simulasi dan MPC, [`fuzzy`] logika fuzzy,
//! [`ident`] identifikasi dan pembelajaran, [`nonlin`] rancangan nonlinear, [`robust`] rancangan robust.
pub mod diagram;
pub mod fuzzy;
pub mod ident;
pub mod lti;
pub mod nonlin;
pub mod robust;
pub mod run;
pub mod sys;

use std::sync::Arc;

use crate::bytecode::Value;
use crate::aml::Record;
use crate::linalg::{self as la, eye, C};
use crate::plugin::{AxiroLibrary, LibraryRegistry};
use crate::symbolic as sy;
use crate::tensor::Tensor as M;
use lti::{Ss, R};
use run::{Ctl, Dyn, Limits, Mpc, Nmpc, Pid, Plan};
use sys::Sys;

type V = Value;
pub type Out = R<Value>;

// ---- nilai <-> objek
pub fn num(v: &V) -> Option<f64> { match v { V::Scalar(x) => Some(*x), V::Tensor(t) if t.data.len() == 1 => Some(t.data[0]), _ => None } }
pub fn ten(v: &V) -> R<M> {
    match v {
        V::Tensor(t) => Ok(t.clone()),
        V::Scalar(x) => Ok(M::from_vec(1, 1, vec![*x])),
        V::List(l) if l.iter().all(|v| matches!(v, V::Scalar(_))) && !l.is_empty() => Ok(M::from_vec(l.len(), 1, l.iter().filter_map(num).collect())),
        V::List(l) if !l.is_empty() => { let rows: Vec<Vec<f64>> = l.iter().map(|r| ten(r).map(|m| m.data.into())).collect::<R<_>>()?; let c = rows[0].len(); if rows.iter().any(|r| r.len() != c) { return Err("panjang baris matriks berbeda".into()); } Ok(M::from_vec(rows.len(), c, rows.concat())) }
        _ => Err("harus angka, matriks, atau daftar angka".into()),
    }
}
fn list(s: &[String]) -> V { V::List(s.iter().map(|s| V::Str(s.clone())).collect()) }
pub fn texts(v: &V) -> R<Vec<String>> { match v { V::Str(s) => Ok(vec![s.clone()]), V::List(l) => l.iter().map(|v| match v { V::Str(s) => Ok(s.clone()), V::Scalar(x) => Ok(x.to_string()), _ => Err("harus teks".to_string()) }).collect(), V::Scalar(x) => Ok(vec![x.to_string()]), _ => Err("harus teks atau daftar teks".into()) } }
pub fn rec(f: Vec<(&str, V)>) -> V { V::Record(Arc::new(Record { fields: f.into_iter().map(|(k, v)| (k.to_string(), v)).collect(), world: None })) }
pub fn field<'a>(r: &'a Record, k: &str) -> Option<&'a V> { r.fields.iter().find(|f| f.0 == k).map(|f| &f.1) }
pub fn kind(v: &V) -> &str { match v { V::Record(r) => match field(r, "kind") { Some(V::Str(s)) => s, _ => "" }, _ => "" } }
pub fn tv(m: M) -> V { V::Tensor(m) }
/// Angka tunggal bila 1x1.
fn small(m: M) -> V { if m.data.len() == 1 { V::Scalar(m.data[0]) } else { V::Tensor(m) } }
pub fn colv(v: Vec<f64>) -> V { V::Tensor(M::from_vec(v.len(), 1, v)) }
fn cplx(w: &[C]) -> V { V::Tensor(M::from_vec(w.len(), 2, w.iter().flat_map(|c| [c.0, c.1]).collect())) }

pub fn from_ss(s: &Ss) -> V { rec(vec![("kind", V::Str("linear".into())), ("A", tv(s.a.clone())), ("B", tv(s.b.clone())), ("C", tv(s.c.clone())), ("D", tv(s.d.clone())), ("Ts", V::Scalar(s.ts))]) }
pub fn from_sys(s: &Sys) -> V {
    let mut f = vec![];
    let lin = s.linear();
    f.push(("kind", V::Str(if lin.is_some() { "linear" } else { "nonlinear" }.into())));
    if let Some(g) = &lin { f.extend([("A", tv(g.a.clone())), ("B", tv(g.b.clone())), ("C", tv(g.c.clone())), ("D", tv(g.d.clone()))]); }
    f.push(("Ts", V::Scalar(s.ts)));
    let e = |v: &[sy::E]| V::List(v.iter().map(|e| V::Str(e.to_string())).collect());
    f.extend([("states", list(&s.x)), ("inputs", list(&s.u)), ("outputs", list(&s.y)), ("f", e(&s.f)), ("h", e(&s.h)), ("params", V::List(s.ps.iter().flat_map(|(n, v)| [V::Str(n.clone()), V::Scalar(*v)]).collect()))]);
    rec(f)
}
pub fn to_ss(v: &V) -> R<Ss> {
    match v {
        V::Record(r) => {
            let g = |k: &str| field(r, k).map(ten).transpose();
            match (g("A")?, g("B")?, g("C")?) {
                (Some(a), Some(b), Some(c)) => { let ts = field(r, "Ts").and_then(num).unwrap_or(0.0); if a.data.is_empty() { return Ok(Ss { a, b, c, d: g("D")?.unwrap_or(M::zeros(0, 0)), ts }); } Ss::new(a, b, c, g("D")?, ts) }
                _ if field(r, "f").is_some() => Err("sistem ini nonlinear; pakai linearize(S, x0, u0) dulu".into()),
                _ => Err("bukan sistem; buat dengan ss(A, B, C), tf(num, den), atau blok system".into()),
            }
        }
        v => Ok(Ss::gain(ten(v)?, 0.0)),
    }
}
pub fn to_sys(v: &V) -> R<Sys> {
    let V::Record(r) = v else { return Err("argumen pertama harus sistem (blok system, ss, atau tf)".into()) };
    if let (Some(f), Some(h)) = (field(r, "f"), field(r, "h")) {
        let p = |v: &V| -> R<Vec<sy::E>> { texts(v)?.iter().map(|s| sy::parse(s)).collect() };
        let n = |k: &str| field(r, k).map(texts).transpose().map(|v| v.unwrap_or_default());
        let ps = match field(r, "params") { Some(V::List(l)) => l.chunks(2).filter_map(|c| match c { [V::Str(s), V::Scalar(x)] => Some((s.clone(), *x)), _ => None }).collect(), _ => vec![] };
        return Ok(Sys { f: p(f)?, h: p(h)?, x: n("states")?, u: n("inputs")?, y: n("outputs")?, ps, ts: field(r, "Ts").and_then(num).unwrap_or(0.0) });
    }
    let g = to_ss(v)?;
    let nm = |c: &str, n: usize| (1..=n).map(|i| format!("{}{}", c, i)).collect::<Vec<_>>();
    let (x, u, y) = (nm("x", g.n()), nm("u", g.m()), nm("y", g.p()));
    let lin = |a: &M, b: &M| (0..a.rows).map(|i| sy::simp(&sy::E::Add(x.iter().enumerate().map(|(j, n)| (a.data[i * a.cols + j], n)).chain(u.iter().enumerate().map(|(j, n)| (b.data[i * b.cols + j], n))).filter(|v| v.0 != 0.0).map(|(k, n)| sy::E::Mul(vec![sy::E::N(k), sy::E::V(n.clone())])).chain([sy::E::N(0.0)]).collect()))).collect::<Vec<_>>();
    Ok(Sys { f: lin(&g.a, &g.b), h: lin(&g.c, &g.d), x, u, y, ps: vec![], ts: g.ts })
}

/// Pilihan ["nama", nilai, ...].
pub struct Opt<'a>(Vec<(&'a str, &'a V)>);
impl<'a> Opt<'a> {
    pub fn new(v: Option<&'a V>, known: &[&str]) -> R<Opt<'a>> {
        let Some(v) = v else { return Ok(Opt(vec![])) };
        let V::List(l) = v else { return Err(format!("pilihan ditulis [\"nama\", nilai, ...]; tersedia: {}", known.join(", "))) };
        let mut o = vec![];
        for c in l.chunks(2) { match c { [V::Str(s), v] if known.contains(&s.as_str()) => o.push((s.as_str(), v)), [V::Str(s), _] => return Err(format!("pilihan '{}' tidak dikenal; tersedia: {}", s, known.join(", "))), _ => return Err(format!("pilihan ditulis [\"nama\", nilai, ...]; tersedia: {}", known.join(", "))) } }
        Ok(Opt(o))
    }
    pub fn get(&self, k: &str) -> Option<&'a V> { self.0.iter().find(|o| o.0 == k).map(|o| o.1) }
    pub fn num(&self, k: &str, d: f64) -> R<f64> { match self.get(k) { None => Ok(d), Some(v) => num(v).ok_or_else(|| format!("{} harus angka", k)) } }
    pub fn vec(&self, k: &str) -> R<Vec<f64>> { self.get(k).map(|v| ten(v).map(|m| m.data.into())).transpose().map(|v| v.unwrap_or_default()) }
    pub fn mat(&self, k: &str) -> R<Option<M>> { self.get(k).map(ten).transpose() }
}
const LIM: &[&str] = &["u_min", "u_max", "du_max", "y_min", "y_max", "x_min", "x_max", "soft", "x_end", "Qf", "Ts", "dt", "on", "x0", "xs", "us", "d", "r", "sub", "guess", "iters", "tf", "ke", "kde", "ku"];
fn limits(o: &Opt) -> R<Limits> { Ok(Limits { umin: o.vec("u_min")?, umax: o.vec("u_max")?, dumax: o.vec("du_max")?, ymin: o.vec("y_min")?, ymax: o.vec("y_max")?, xmin: o.vec("x_min")?, xmax: o.vec("x_max")?, soft: o.num("soft", 0.0)?, xend: o.vec("x_end")? }) }

/// Matriks bobot: angka -> kelipatan identitas, vektor -> diagonal.
fn weight(v: &V, n: usize, s: &str) -> R<M> {
    let m = ten(v)?;
    if m.data.len() == 1 && n != 1 { return Ok(lti::sc(&eye(n), m.data[0])); }
    if (m.rows == 1 || m.cols == 1) && m.data.len() == n && n > 1 { let mut d = M::zeros(n, n); for i in 0..n { d.data[i * n + i] = m.data[i]; } return Ok(d); }
    if (m.rows, m.cols) != (n, n) { return Err(format!("{} harus {}x{}, bukan {}x{}", s, n, n, m.rows, m.cols)); }
    Ok(m)
}
fn arg<'a>(a: &'a [V], i: usize, u: &str) -> R<&'a V> { a.get(i).ok_or_else(|| format!("argumen {} belum diberikan. Pemakaian: {}", i + 1, u)) }
fn n_at(a: &[V], i: usize, u: &str) -> R<f64> { num(arg(a, i, u)?).ok_or_else(|| format!("argumen {} harus angka. Pemakaian: {}", i + 1, u)) }
fn poles_of(v: &V) -> R<Vec<C>> { let m = ten(v)?; Ok(if m.cols == 2 && m.rows > 0 { m.data.chunks(2).map(|c| C(c[0], c[1])).collect() } else { m.data.iter().map(|x| C(*x, 0.0)).collect() }) }

fn poly_arg(v: &V) -> R<Vec<f64>> { ten(v).map(|m| m.data.into()) }
fn tf(a: &[V], u: &str) -> R<Ss> {
    let (n, d) = (arg(a, 0, u)?, arg(a, 1, u)?);
    let ts = a.get(2).and_then(num).unwrap_or(0.0);
    // MIMO: daftar baris berisi daftar pembilang; penyebut satu untuk semua atau daftar serupa
    let deep = |v: &V| matches!(v, V::List(l) if matches!(l.first(), Some(V::List(m)) if matches!(m.first(), Some(V::List(_)))));
    if deep(n) {
        let grid = |v: &V| -> R<Vec<Vec<Vec<f64>>>> { let V::List(r) = v else { unreachable!() }; r.iter().map(|r| match r { V::List(c) => c.iter().map(poly_arg).collect(), _ => Err("tf MIMO: [[num11, num12], [num21, num22]]".into()) }).collect() };
        let ng = grid(n)?;
        let dg = if deep(d) { Some(grid(d)?) } else { None };
        let one = if dg.is_none() { poly_arg(d)? } else { vec![] };
        let (p, m) = (ng.len(), ng[0].len());
        if ng.iter().any(|r| r.len() != m) || dg.as_ref().is_some_and(|g| g.len() != p || g.iter().any(|r| r.len() != m)) { return Err("tf MIMO: jumlah kolom tiap baris harus sama".into()); }
        let mut rows: Option<Ss> = None;
        for i in 0..p { for j in 0..m {
            let g = lti::tf2ss(&ng[i][j], dg.as_ref().map(|g| &g[i][j]).unwrap_or(&one), ts)?;
            let (mut b, mut c) = (M::zeros(1, m), M::zeros(p, 1));
            b.data[j] = 1.0; c.data[i] = 1.0;
            let e = Ss::gain(b, ts).then(&g)?.then(&Ss::gain(c, ts))?;
            rows = Some(match rows { None => e, Some(r) => r.plus(&e, 1.0)? });
        } }
        return rows.unwrap().minreal();
    }
    lti::tf2ss(&poly_arg(n)?, &poly_arg(d)?, ts)
}

fn grid(g: &Ss, w: Option<&V>) -> R<Vec<f64>> {
    if let Some(v) = w { return Ok(ten(v)?.data.into()); }
    let mut r: Vec<f64> = g.poles()?.into_iter().chain(g.zeros()?).map(|c| if g.ts > 0.0 { let (l, a) = (c.0.hypot(c.1).max(1e-12).ln(), c.1.atan2(c.0)); l.hypot(a) / g.ts } else { c.0.hypot(c.1) }).filter(|v| *v > 1e-6 && *v < 1e9).collect();
    if r.is_empty() { r.push(1.0); }
    let (a, b) = (r.iter().copied().fold(f64::INFINITY, f64::min) / 100.0, r.iter().copied().fold(0.0, f64::max) * 100.0);
    let b = if g.ts > 0.0 { std::f64::consts::PI / g.ts } else { b };
    let a = a.min(b / 1e3);
    Ok((0..500).map(|i| a * (b / a).powf(i as f64 / 499.0)).collect())
}
/// (gm, pm, wcg, wcp)
pub fn margins(g: &Ss) -> R<(f64, f64, f64, f64)> {
    if g.m() != 1 || g.p() != 1 { return Err("margins: hanya untuk SISO; untuk MIMO pakai sigma(G) atau norm(S, inf)".into()); }
    let mut w = grid(g, None)?;
    if g.ts == 0.0 { let (a, b) = (w[0] / 10.0, w[w.len() - 1] * 10.0); w = (0..4000).map(|i| a * (b / a).powf(i as f64 / 3999.0)).collect(); }
    let h = |w: f64| g.at(w).map(|h| (h.0.data[0], h.1.data[0]));
    let (mut gm, mut pm, mut wg, mut wp) = (f64::INFINITY, f64::INFINITY, f64::NAN, f64::NAN);
    let pairs: Vec<(f64, (f64, f64))> = w.iter().filter_map(|w| h(*w).ok().map(|v| (*w, v))).collect();
    let root = |mut a: f64, mut b: f64, f: &dyn Fn((f64, f64)) -> f64| -> R<f64> { let sa = f(h(a)?) > 0.0; for _ in 0..80 { let m = (a * b).sqrt(); if (f(h(m)?) > 0.0) == sa { a = m; } else { b = m; } } Ok((a * b).sqrt()) };
    for q in pairs.windows(2) {
        let (a, b) = (q[0], q[1]);
        if (a.1 .1 > 0.0) != (b.1 .1 > 0.0) && a.1 .0 < 0.0 && b.1 .0 < 0.0 { let r = root(a.0, b.0, &|v| v.1)?; let v = h(r)?.0; if v < 0.0 { let k = -1.0 / v; if k.ln().abs() < gm.ln().abs() || !gm.is_finite() { gm = k; wg = r; } } }
        let mag = |v: (f64, f64)| v.0.hypot(v.1) - 1.0;
        if (mag(a.1) > 0.0) != (mag(b.1) > 0.0) { let r = root(a.0, b.0, &mag)?; let v = h(r)?; let mut ph = 180.0 + v.1.atan2(v.0).to_degrees(); if ph > 180.0 { ph -= 360.0; } if ph.abs() < pm.abs() { pm = ph; wp = r; } }
    }
    Ok((gm, pm, wg, wp))
}
pub struct Info { pub rise: f64, pub settle: f64, pub over: f64, pub peak: f64, pub last: f64 }
pub fn step_info(t: &[f64], y: &[f64], fin: f64) -> Info {
    let at = |k: f64| t.iter().zip(y).find(|(_, y)| if fin >= 0.0 { **y >= k * fin } else { **y <= k * fin }).map(|v| *v.0).unwrap_or(f64::NAN);
    let settle = (0..y.len()).rev().find(|i| (y[*i] - fin).abs() > 0.02 * fin.abs().max(1e-12)).map(|i| if i + 1 < t.len() { t[i + 1] } else { f64::NAN }).unwrap_or(t[0]);
    let peak = if fin >= 0.0 { y.iter().copied().fold(f64::NEG_INFINITY, f64::max) } else { y.iter().copied().fold(f64::INFINITY, f64::min) };
    Info { rise: at(0.9) - at(0.1), settle, over: if fin == 0.0 { f64::NAN } else { (100.0 * (peak - fin) / fin).max(0.0) }, peak, last: fin }
}
fn shape(d: Vec<f64>, k: usize) -> M { M::from_vec(d.len() / k.max(1), k, d) }

/// Pengendali apa pun -> bentuk yang dapat dijalankan.
fn control(v: &V, d: &Sys, o: &Opt, dt: f64) -> R<Ctl> {
    let rname = |k: usize| -> Vec<String> { if k <= 1 { vec!["r".into()] } else { (1..=k).map(|i| format!("r{}", i)).collect() } };
    let nr = o.get("r").map(|r| match r { V::List(l) => l.len(), v => ten(v).map(|m| m.data.len()).unwrap_or(1) }).unwrap_or(d.h.len());
    let law = |t: &V, ps: &[(String, f64)]| -> R<Ctl> { let mut n = d.x.clone(); n.extend(rname(nr)); n.push("t".into()); let mut p = d.ps.clone(); p.extend(ps.iter().cloned()); Ok(Ctl::Law(texts(t)?.iter().map(|s| sy::Code::new(&sy::parse(s)?, &n, &p)).collect::<R<_>>()?)) };
    let base = |g: &Ss| -> R<Ss> { if dt > 0.0 && g.ts == 0.0 { g.c2d(dt, "tustin") } else { Ok(g.clone()) } };
    Ok(match v {
        V::Tensor(_) | V::Scalar(_) => Ctl::State(ten(v)?),
        V::Str(_) => law(v, &[])?,
        V::List(l) if l.iter().all(|x| matches!(x, V::Str(_))) => law(v, &[])?,
        V::List(l) if l.iter().any(|x| kind(x) == "pid") => Ctl::Pid(l.iter().map(pid_of).collect::<R<_>>()?, vec![(0.0, 0.0, 0.0); l.len()]),
        V::List(_) => Ctl::State(ten(v)?),
        V::Record(r) => match kind(v) {
            "linear" => { let g = base(&to_ss(v)?)?; let n = g.n(); Ctl::Dynamic(g, vec![0.0; n]) }
            "mpc" => { let m = mpc_of(r)?; let k = m.g.m(); if (m.g.ts - dt).abs() > 1e-9 * dt { return Err(format!("MPC dirancang untuk Ts = {}, simulasi memakai dt = {}", m.g.ts, dt)); } Ctl::Mpc(m, vec![0.0; k]) }
            "nmpc" => Ctl::Nmpc(nmpc_of(r, dt)?, None),
            "pid" => Ctl::Pid(vec![pid_of(v)?], vec![(0.0, 0.0, 0.0)]),
            "law" => { let ps = match field(r, "params") { Some(V::List(l)) => l.chunks(2).filter_map(|c| match c { [V::Str(s), V::Scalar(x)] => Some((s.clone(), *x)), _ => None }).collect(), _ => vec![] }; law(field(r, "u").ok_or("hukum kendali tanpa u")?, &ps)? }
            "fuzzy" => Ctl::Fuzzy(fuzzy_of(v)?, vec![], o.num("ke", 1.0)?, o.num("kde", 1.0)?, o.num("ku", 1.0)?),
            "mrac" => { let g = |k: &str| ten(field(r, k).ok_or_else(|| format!("mrac: {} hilang", k))?); let (am, bm, b) = (g("Am")?, g("Bm")?, g("B")?); let q = field(r, "Q").map(ten).transpose()?.unwrap_or(eye(am.rows)); let p = la::lyap(&lti::t(&am), &q)?; let (n, m, k) = (am.rows, b.cols, bm.cols); let pb = la::mm(&p, &b); Ctl::Mrac { gam: field(r, "gamma").and_then(num).unwrap_or(1.0), kx: M::zeros(m, n), kr: M::zeros(m, k), xm: vec![0.0; n], am, bm, pb } }
            "schedule" => { let i = field(r, "state").and_then(num).unwrap_or(0.0) as usize; let (Some(V::List(k)), Some(p)) = (field(r, "K"), field(r, "at")) else { return Err("schedule tidak lengkap".into()) }; let p = ten(p)?.data; Ctl::Schedule(i, p.into_iter().zip(k.iter().map(ten).collect::<R<Vec<_>>>()?).collect()) }
            "net" => Ctl::Net(net_of(r)?),
            _ => match field(r, "K") { Some(k) => { if let V::Record(_) = k { return control(k, d, o, dt); } Ctl::State(ten(k)?) } None => return Err("pengendali tidak dikenal: pakai matriks K, PID, sistem (ss/tf), mpc, nmpc, fuzzy, hukum teks, mrac, atau schedule".into()) },
        },
        _ => return Err("pengendali tidak dikenal".into()),
    })
}
pub fn pid_of(v: &V) -> R<Pid> { let V::Record(r) = v else { return Err("PID harus dari pid(kp, ki, kd)".into()) }; let g = |k: &str, d: f64| field(r, k).and_then(num).unwrap_or(d); Ok(Pid { kp: g("kp", 0.0), ki: g("ki", 0.0), kd: g("kd", 0.0), tf: g("tf", 0.0), lo: g("lo", f64::NEG_INFINITY), hi: g("hi", f64::INFINITY) }) }
pub fn fuzzy_of(v: &V) -> R<fuzzy::Fuzzy> { let V::Record(r) = v else { return Err("argumen pertama harus blok fuzzy".into()) }; let l = texts(field(r, "source").ok_or("bukan blok fuzzy")?)?; fuzzy::parse("", &l.into_iter().enumerate().map(|(i, s)| (i + 1, s)).collect::<Vec<_>>()) }
pub fn from_fuzzy(name: &str, body: &[(usize, String)]) -> Out { let f = fuzzy::parse(name, body)?; Ok(rec(vec![("kind", V::Str("fuzzy".into())), ("inputs", list(&f.inputs.iter().map(|v| v.name.clone()).collect::<Vec<_>>())), ("rules", V::Scalar(f.rules.len() as f64)), ("source", list(&body.iter().map(|b| b.1.clone()).collect::<Vec<_>>()))])) }
/// Nilai program untuk blok diagram.
fn given(name: &str, n: &str, v: &V) -> R<diagram::Given> { if let Some(x) = num(v) { return Ok(diagram::Given::Num(x)); } match v { V::Record(_) => to_ss(v).map(diagram::Given::Sys).map_err(|e| format!("diagram {}: '{}': {}", name, n, e)), _ => Err(format!("diagram {}: '{}' harus angka atau fungsi alih", name, n)) } }
pub fn from_diagram(t: &diagram::Tpl, vals: Vec<V>) -> Out {
    let g = diagram::bind(t, &t.captures.iter().zip(&vals).map(|(n, v)| given(&t.name, n, v)).collect::<R<Vec<_>>>()?)?;
    let s = g.ss()?;
    Ok(rec(vec![("kind", V::Str("diagram".into())), ("name", V::Str(t.name.clone())), ("inputs", list(&g.inputs)), ("outputs", list(&g.outputs)), ("signals", list(&g.signals())),
        ("A", tv(s.a)), ("B", tv(s.b)), ("C", tv(s.c)), ("D", tv(s.d)), ("Ts", V::Scalar(0.0)),
        ("source", V::List(t.lines.iter().flat_map(|(n, l)| [V::Scalar(*n as f64), V::Str(l.clone())]).collect())), ("given", V::List(t.captures.iter().zip(vals).flat_map(|(n, v)| [V::Str(n.clone()), v]).collect()))]))
}
fn graph(v: &V) -> R<diagram::Graph> {
    let (V::Record(r), "diagram") = (v, kind(v)) else { return Err("argumen pertama harus blok diagram".into()) };
    let (Some(V::List(l)), Some(V::List(c)), Some(V::Str(name))) = (field(r, "source"), field(r, "given"), field(r, "name")) else { return Err("blok diagram rusak".into()) };
    let lines = l.chunks(2).filter_map(|c| match c { [V::Scalar(n), V::Str(s)] => Some((*n as usize, s.clone())), _ => None }).collect();
    let (mut captures, mut g) = (vec![], vec![]);
    for q in c.chunks(2) { if let [V::Str(n), v] = q { captures.push(n.clone()); g.push(given(name, n, v)?); } }
    diagram::bind(&diagram::Tpl { name: name.clone(), lines, captures }, &g)
}
/// Bentuk gambar untuk perintah `blocks D` di blok figure.
pub fn scheme(v: &V, sym: bool) -> R<Vec<String>> { Ok(graph(v)?.draw(sym)) }
fn text_of(v: &V) -> R<String> { match v { V::Str(s) => Ok(s.clone()), _ => Err("nama sinyal ditulis sebagai teks, mis. \"y\"".into()) } }
fn lim_rec(l: &Limits) -> Vec<(&'static str, V)> { vec![("u_min", colv(l.umin.clone())), ("u_max", colv(l.umax.clone())), ("du_max", colv(l.dumax.clone())), ("y_min", colv(l.ymin.clone())), ("y_max", colv(l.ymax.clone())), ("x_min", colv(l.xmin.clone())), ("x_max", colv(l.xmax.clone())), ("soft", V::Scalar(l.soft)), ("x_end", colv(l.xend.clone()))] }
fn lim_of(r: &Record) -> R<Limits> { let g = |k: &str| field(r, k).map(ten).transpose().map(|m| m.map(|m| m.data).unwrap_or_default()); Ok(Limits { umin: g("u_min")?.into(), umax: g("u_max")?.into(), dumax: g("du_max")?.into(), ymin: g("y_min")?.into(), ymax: g("y_max")?.into(), xmin: g("x_min")?.into(), xmax: g("x_max")?.into(), soft: field(r, "soft").and_then(num).unwrap_or(0.0), xend: g("x_end")?.into() }) }
fn need<'a>(r: &'a Record, k: &str) -> R<&'a V> { field(r, k).ok_or_else(|| format!("medan {} hilang", k)) }
fn mpc_of(r: &Record) -> R<Mpc> { Mpc::new(to_ss(need(r, "G")?)?, ten(need(r, "Q")?)?, ten(need(r, "R")?)?, Some(ten(need(r, "Qf")?)?), num(need(r, "N")?).unwrap_or(10.0) as usize, lim_of(r)?, matches!(field(r, "on"), Some(V::Str(s)) if s == "y")) }
fn nmpc_of(r: &Record, dt: f64) -> R<Nmpc> { let s = to_sys(need(r, "S")?)?; let ts = num(need(r, "Ts")?).unwrap_or(dt); if (ts - dt).abs() > 1e-9 * dt { return Err(format!("NMPC dirancang untuk Ts = {}, simulasi memakai dt = {}", ts, dt)); } Ok(Nmpc { d: Dyn::new(&s)?, q: ten(need(r, "Q")?)?, r: ten(need(r, "R")?)?, qf: ten(need(r, "Qf")?)?, n: num(need(r, "N")?).unwrap_or(10.0) as usize, dt: ts, sub: field(r, "sub").and_then(num).unwrap_or(4.0) as usize, lim: lim_of(r)? }) }
fn from_net(n: &ident::Net, e: f64, h: &str) -> V { let p = |v: &[(f64, f64)]| tv(M::from_vec(v.len(), 2, v.iter().flat_map(|q| [q.0, q.1]).collect())); rec(vec![("kind", V::Str(h.into())), ("rmse", V::Scalar(e)), ("inputs", V::Scalar(n.ni as f64)), ("hidden", V::Scalar(n.nh as f64)), ("outputs", V::Scalar(n.no as f64)), ("w", colv(n.w.clone())), ("sx", p(&n.ix)), ("sy", p(&n.oy))]) }
fn net_of(r: &Record) -> R<ident::Net> { let g = |k: &str| num(need(r, k)?).ok_or("jaringan rusak".to_string()).map(|v| v as usize); let p = |k: &str| -> R<Vec<(f64, f64)>> { Ok(ten(need(r, k)?)?.data.chunks(2).map(|c| (c[0], c[1])).collect()) }; Ok(ident::Net { ni: g("inputs")?, nh: g("hidden")?, no: g("outputs")?, w: ten(need(r, "w")?)?.data.into(), ix: p("sx")?, oy: p("sy")? }) }

/// Sinyal terhadap waktu: angka/vektor tetap, atau teks rumus dalam t.
fn signal(v: Option<&V>, n: usize) -> R<Box<dyn Fn(f64) -> Vec<f64>>> {
    match v {
        None => Ok(Box::new(move |_| vec![0.0; n])),
        Some(V::Str(_)) => { let c = sy::Code::new(&sy::parse(&texts(v.unwrap())?[0])?, &["t".to_string()], &[])?; Ok(Box::new(move |t| vec![c.eval(&[t])])) }
        Some(V::List(l)) if l.iter().any(|x| matches!(x, V::Str(_))) => { let c: Vec<sy::Code> = texts(v.unwrap())?.iter().map(|s| sy::Code::new(&sy::parse(s)?, &["t".to_string()], &[])).collect::<R<_>>()?; Ok(Box::new(move |t| c.iter().map(|c| c.eval(&[t])).collect())) }
        Some(x) => { let d = ten(x)?.data; Ok(Box::new(move |_| d.clone().into())) }
    }
}

fn simulate(a: &[V]) -> Out {
    let u = "simulate(S, kendali, x0, waktu_akhir [, [\"r\", 1, \"dt\", 0.01, \"u_min\", -1, \"u_max\", 1, \"d\", \"0.1*sin(t)\"]])";
    let s = to_sys(arg(a, 0, u)?)?;
    let o = Opt::new(a.get(4), LIM)?;
    let tend = n_at(a, 3, u)?;
    let own = match a.get(1) { Some(V::Record(r)) => match kind(&a[1]) { "mpc" => field(r, "G").and_then(|g| if let V::Record(g) = g { field(g, "Ts").and_then(num) } else { None }), "nmpc" | "pid" => field(r, "Ts").and_then(num).filter(|t| *t > 0.0), "linear" => field(r, "Ts").and_then(num).filter(|t| *t > 0.0), _ => None }, _ => None };
    let dt = if s.ts > 0.0 { s.ts } else { o.num("dt", own.unwrap_or(tend / 1000.0))? };
    let mut x0 = ten(arg(a, 2, u)?)?.data;
    if x0.len() == 1 && s.x.len() > 1 && x0[0] == 0.0 { x0 = vec![0.0; s.x.len()].into(); }
    let mut c = control(&a[1], &s, &o, dt)?;
    let d = Dyn::new(&s)?;
    let dist = match o.get("d") { Some(_) => Some(signal(o.get("d"), 0)?), None => None };
    let r = signal(o.get("r"), 0)?;
    let nu = s.u.len() - dist.as_ref().map(|f| f(0.0).len()).unwrap_or(0);
    let mut us = o.vec("us")?;
    if us.is_empty() { us = vec![0.0; nu]; }
    let p = Plan { x0: x0.into(), r: &*r, d: dist.as_deref(), tend, dt, xs: o.vec("xs")?, us, lim: Limits { umin: o.vec("u_min")?, umax: o.vec("u_max")?, dumax: o.vec("du_max")?, ..Default::default() } };
    let q = run::closed(&d, &mut c, &p)?;
    let (n, m, k) = (s.x.len(), nu, s.h.len());
    let mut f = vec![("t", colv(q.t)), ("x", tv(shape(q.x, n))), ("y", tv(shape(q.y, k))), ("u", tv(shape(q.u, m)))];
    if let Ctl::Mrac { kx, kr, .. } = &c { f.push(("Kx", tv(kx.clone()))); f.push(("Kr", tv(kr.clone()))); }
    Ok(rec(f))
}

/// Fungsi bernama sama yang juga menerima sistem: c2d, lqr, norm.
pub fn over(name: &str, a: &[V]) -> Option<Out> {
    if !matches!(a.first(), Some(V::Record(_))) { return None; }
    Some((|| -> Out { match name {
        "c2d" => { let g = to_ss(&a[0])?; Ok(from_ss(&g.c2d(n_at(a, 1, "c2d(G, Ts [, \"tustin\"])")?, match a.get(2) { Some(V::Str(s)) => s, _ => "zoh" })?)) }
        "lqr" => { let u = "lqr(G, Q, R)"; let g = to_ss(&a[0])?; let (q, r) = (weight(arg(a, 1, u)?, g.n(), "Q")?, weight(arg(a, 2, u)?, g.m(), "R")?); let (k, p) = if g.ts > 0.0 { lti::dlqr(&g.a, &g.b, &q, &r)? } else { la::lqr(&g.a, &g.b, &q, &r)? }; let e = la::eig(&lti::sub(&g.a, &la::mm(&g.b, &k)))?.0; Ok(rec(vec![("K", tv(k)), ("P", tv(p)), ("poles", cplx(&e))])) }
        "norm" => { let g = to_ss(&a[0])?; match a.get(1) { None => Ok(V::Scalar(g.h2()?)), Some(V::Scalar(x)) if *x == 2.0 => Ok(V::Scalar(g.h2()?)), Some(V::Scalar(x)) if x.is_infinite() => Ok(V::Scalar(g.hinf()?.0)), Some(V::Str(s)) if s == "inf" || s == "hinf" => Ok(V::Scalar(g.hinf()?.0)), _ => Err("norm(G, 2) untuk H2 atau norm(G, inf) untuk H-tak-hingga".into()) } }
        "latex" if kind(&a[0]) == "diagram" => { let g = graph(&a[0])?; let mut o = vec![]; for y in &g.outputs { for u in &g.inputs { let (n, d) = match g.formula(y, u) { Ok((n, d)) => (diagram::elatex(&n), diagram::elatex(&d)), Err(_) => { let t = g.transfer(y, u)?; let (n, d) = lti::ss2tf(&t, 0, 0)?; (diagram::platex(&n), diagram::platex(&d)) } }; o.push(format!("\\frac{{{}(s)}}{{{}(s)}} &= {}", y.to_uppercase(), u.to_uppercase(), if d == "1" { n } else { format!("\\frac{{{}}}{{{}}}", n, d) })); } } Ok(V::Str(format!("\\begin{{aligned}}\n{}\n\\end{{aligned}}", o.join(" \\\\\n")))) }
        "latex" => Ok(V::Str(to_sys(&a[0])?.latex())),
        _ => Err("tidak didukung".into()),
    } })().map_err(|e| format!("{}: {}", name, e)))
}

macro_rules! lib { ($r:ident, $($n:literal $u:literal => |$a:ident| $b:expr;)*) => {
    $( $r.register_fn($n, |$a: &[V]| -> Out { #[allow(unused)] const U: &str = $u; (|| -> Out { $b })().map_err(|e: String| if e.contains("Pemakaian:") { format!("{}: {}", $n, e) } else { format!("{}: {}. Pemakaian: {}", $n, e, $u) }) }); )*
    pub const NAMES: &[(&str, &str)] = &[$(($n, $u)),*];
    let _ = DOCS.set(NAMES);
} }
static DOCS: std::sync::OnceLock<&'static [(&'static str, &'static str)]> = std::sync::OnceLock::new();
pub fn docs() -> &'static [(&'static str, &'static str)] { DOCS.get().copied().unwrap_or(&[]) }

pub struct ControlLib;
impl AxiroLibrary for ControlLib {
    fn name(&self) -> &'static str { "control" }
    fn register(&self, r: &mut LibraryRegistry) { lib! { r,
    // ---- sistem
    "ss" "ss(A, B, C [, D] [, Ts])  sistem keadaan" => |a| { let ts = a.get(4).and_then(num).unwrap_or(0.0); Ok(from_ss(&Ss::new(ten(arg(a, 0, U)?)?, ten(arg(a, 1, U)?)?, ten(arg(a, 2, U)?)?, a.get(3).map(ten).transpose()?, ts)?)) };
    "tf" "tf(num, den [, Ts])  fungsi alih; MIMO: tf([[n11, n12], [n21, n22]], den)" => |a| Ok(from_ss(&tf(a, U)?));
    "tfdata" "tfdata(G [, keluaran, masukan])  .num .den" => |a| { let g = to_ss(arg(a, 0, U)?)?; let k = |i: usize| a.get(i).and_then(num).unwrap_or(1.0) as usize - 1; let (i, j) = (k(1), k(2)); if i >= g.p() || j >= g.m() { return Err("nomor keluaran atau masukan di luar ukuran".into()); } let (n, d) = lti::ss2tf(&g, i, j)?; Ok(rec(vec![("num", colv(n)), ("den", colv(d))])) };
    "series" "series(G1, G2, ...)  keluaran G1 masuk ke G2" => |a| { let mut g = to_ss(arg(a, 0, U)?)?; for v in &a[1..] { g = g.then(&to_ss(v)?)?; } Ok(from_ss(&g)) };
    "parallel" "parallel(G1, G2)  G1 + G2" => |a| Ok(from_ss(&to_ss(arg(a, 0, U)?)?.plus(&to_ss(arg(a, 1, U)?)?, 1.0)?));
    "feedback" "feedback(G [, K] [, tanda])  G/(1 + G K); tanda bawaan -1" => |a| { let g = to_ss(arg(a, 0, U)?)?; let k = match a.get(1) { Some(v) => to_ss(v)?, None => Ss::gain(eye(g.p()), g.ts) }; let k = if k.n() == 0 && k.d.data.len() == 1 && g.p() == g.m() { Ss::gain(lti::sc(&eye(g.p()), k.d.data[0]), g.ts) } else { k }; Ok(from_ss(&g.feedback(&k, a.get(2).and_then(num).unwrap_or(-1.0))?)) };
    "minreal" "minreal(G)  buang keadaan yang tidak terkendali atau tidak teramati" => |a| Ok(from_ss(&to_ss(arg(a, 0, U)?)?.minreal()?));
    "balred" "balred(G, orde)  reduksi orde seimbang" => |a| Ok(from_ss(&to_ss(arg(a, 0, U)?)?.balred(n_at(a, 1, U)? as usize)?));
    // ---- diagram blok di ranah s
    "transfer" "transfer(D, keluaran, masukan)  fungsi alih antara dua sinyal diagram; masukan yang bukan input disisipkan di sinyal itu" => |a| Ok(from_ss(&graph(arg(a, 0, U)?)?.transfer(&text_of(arg(a, 1, U)?)?, &text_of(arg(a, 2, U)?)?)?));
    "transfer_formula" "transfer_formula(D, keluaran, masukan)  fungsi alih simbolik (Mason) sebagai teks" => |a| { let (n, d) = graph(arg(a, 0, U)?)?.formula(&text_of(arg(a, 1, U)?)?, &text_of(arg(a, 2, U)?)?)?; Ok(V::Str(diagram::wrap(&diagram::etext(&n), &diagram::etext(&d)))) };
    "open_loop" "open_loop(D, sinyal)  fungsi alih loop terbuka L bila loop dipotong di sinyal itu (untuk margins)" => |a| Ok(from_ss(&graph(arg(a, 0, U)?)?.cut(&text_of(arg(a, 1, U)?)?)?));
    "tf_text" "tf_text(G [, keluaran, masukan])  fungsi alih sebagai teks" => |a| { let g = to_ss(arg(a, 0, U)?)?; let k = |i: usize| a.get(i).and_then(num).unwrap_or(1.0) as usize - 1; let (i, j) = (k(1), k(2)); if i >= g.p() || j >= g.m() { return Err("nomor keluaran atau masukan di luar ukuran".into()); } let (n, d) = lti::ss2tf(&g, i, j)?; let s = diagram::wrap(&diagram::ptext(&n), &diagram::ptext(&d)); Ok(V::Str(if g.ts > 0.0 { s.replace('s', "z") } else { s })) };
    "root_locus" "root_locus(L [, K_maks])  tempat kedudukan akar 1 + K L(s) = 0; .k .re .im" => |a| {
        let g = to_ss(arg(a, 0, U)?)?;
        if (g.m(), g.p()) != (1, 1) || g.n() == 0 { return Err("L harus SISO dan punya kutub".into()); }
        let top = a.get(1).and_then(num).unwrap_or(100.0);
        if !(top > 0.0) { return Err("K_maks harus positif".into()); }
        let ks: Vec<f64> = [0.0].into_iter().chain((0..400).map(|i| top * 10f64.powf(-5.0 + 5.0 * i as f64 / 399.0))).collect();
        let n = g.n();
        let bc = la::mm(&g.b, &g.c);
        let (mut re, mut im, mut last) = (vec![], vec![], vec![]);
        for k in &ks {
            let q = 1.0 + k * g.d.data[0];
            if q.abs() < 1e-12 { return Err("1 + K D = 0 pada rentang ini".into()); }
            let mut e = la::eig(&la::axpby(&g.a, 1.0, &bc, -k / q))?.0;
            // Sambungkan ke cabang terdekat
            if !last.is_empty() { let mut o = vec![]; for p in &last { let p: &C = p; let i = (0..e.len()).min_by(|a, b| (e[*a].0 - p.0).hypot(e[*a].1 - p.1).total_cmp(&(e[*b].0 - p.0).hypot(e[*b].1 - p.1))).unwrap(); o.push(e.swap_remove(i)); } e = o; }
            re.extend(e.iter().map(|c| c.0)); im.extend(e.iter().map(|c| c.1));
            last = e;
        }
        Ok(rec(vec![("k", colv(ks.clone())), ("re", tv(M::from_vec(ks.len(), n, re))), ("im", tv(M::from_vec(ks.len(), n, im)))]))
    };
    "poles" "poles(G)  [riil, imajiner]" => |a| Ok(cplx(&to_ss(arg(a, 0, U)?)?.poles()?));
    "tzeros" "tzeros(G)  nol transmisi [riil, imajiner]" => |a| Ok(cplx(&to_ss(arg(a, 0, U)?)?.zeros()?));
    "is_stable" "is_stable(G)" => |a| Ok(V::Scalar(to_ss(arg(a, 0, U)?)?.stable()? as u8 as f64));
    "dcgain" "dcgain(G)" => |a| Ok(small(to_ss(arg(a, 0, U)?)?.dc()?));
    "ctrb" "ctrb(A, B) atau ctrb(G)  matriks keterkendalian" => |a| { let g = if let V::Record(_) = arg(a, 0, U)? { to_ss(&a[0])? } else { let m = ten(&a[0])?; let n = m.rows; Ss::new(m, ten(arg(a, 1, U)?)?, eye(n), None, 0.0)? }; Ok(tv(g.ctrb())) };
    "obsv" "obsv(A, C) atau obsv(G)  matriks keteramatan" => |a| { let g = if let V::Record(_) = arg(a, 0, U)? { to_ss(&a[0])? } else { let m = ten(&a[0])?; let n = m.rows; Ss::new(m, eye(n), ten(arg(a, 1, U)?)?, None, 0.0)? }; Ok(tv(g.obsv())) };
    "is_controllable" "is_controllable(G)" => |a| Ok(V::Scalar(to_ss(arg(a, 0, U)?)?.controllable()? as u8 as f64));
    "is_observable" "is_observable(G)" => |a| Ok(V::Scalar(to_ss(arg(a, 0, U)?)?.observable()? as u8 as f64));
    "gram" "gram(G, \"c\")  gramian keterkendalian; \"o\" keteramatan" => |a| { let g = to_ss(arg(a, 0, U)?)?; Ok(tv(match a.get(1) { Some(V::Str(s)) if s == "o" => g.dual().gram()?, _ => g.gram()? })) };
    "hsv" "hsv(G)  nilai singular Hankel" => |a| Ok(colv(to_ss(arg(a, 0, U)?)?.hsv()?));
    // ---- tanggapan
    "step_response" "step_response(G [, waktu_akhir])  .t .y (kolom = keluaran tiap masukan) dan ciri-cirinya" => |a| { let g = to_ss(arg(a, 0, U)?)?; let te = match a.get(1) { Some(v) => num(v).ok_or("waktu harus angka")?, None => g.horizon()? }; let dt = if g.ts > 0.0 { g.ts } else { te / 1000.0 }; let n = (te / dt).round() as usize + 1; let t: Vec<f64> = (0..n).map(|i| i as f64 * dt).collect(); let k = g.p() * g.m(); let mut y = M::zeros(n, k); for j in 0..g.m() { let mut u = M::zeros(n, g.m()); for i in 0..n { u.data[i * g.m() + j] = 1.0; } let q = g.lsim(&u, dt, &vec![0.0; g.n()])?.0; for i in 0..n { for p in 0..g.p() { y.data[i * k + j * g.p() + p] = q.data[i * g.p() + p]; } } } let mut f = vec![("t", colv(t.clone())), ("y", tv(y.clone()))]; if k == 1 { let fin = if g.stable()? { g.dc()?.data[0] } else { f64::NAN }; let i = step_info(&t, &y.data, fin); f.extend([("rise", V::Scalar(i.rise)), ("settling", V::Scalar(i.settle)), ("overshoot", V::Scalar(i.over)), ("peak", V::Scalar(i.peak)), ("final", V::Scalar(i.last))]); } Ok(rec(f)) };
    "impulse_response" "impulse_response(G [, waktu_akhir])  .t .y" => |a| { let g = to_ss(arg(a, 0, U)?)?; if g.m() != 1 { return Err("untuk satu masukan".into()); } let te = match a.get(1) { Some(v) => num(v).ok_or("waktu harus angka")?, None => g.horizon()? }; let dt = if g.ts > 0.0 { g.ts } else { te / 1000.0 }; let n = (te / dt).round() as usize + 1; let q = if g.ts > 0.0 { let mut u = M::zeros(n, 1); u.data[0] = 1.0 / g.ts; g.lsim(&u, dt, &vec![0.0; g.n()])?.0 } else { g.lsim(&M::zeros(n, 1), dt, &g.b.data)?.0 }; Ok(rec(vec![("t", colv((0..n).map(|i| i as f64 * dt).collect())), ("y", tv(q))])) };
    "lsim" "lsim(G, u, t [, x0])  tanggapan terhadap masukan u (baris = waktu); .y .x" => |a| { let g = to_ss(arg(a, 0, U)?)?; let t = ten(arg(a, 2, U)?)?.data; if t.len() < 2 { return Err("t minimal dua titik".into()); } let x0 = match a.get(3) { Some(v) => ten(v)?.data, None => vec![0.0; g.n()].into() }; let (y, x) = g.lsim(&ten(&a[1])?, t[1] - t[0], &x0)?; Ok(rec(vec![("y", tv(y)), ("x", tv(x))])) };
    "freqresp" "freqresp(G [, w])  SISO: .w .mag .db .phase .re .im" => |a| { let g = to_ss(arg(a, 0, U)?)?; if g.m() != 1 || g.p() != 1 { return Err("untuk SISO; untuk MIMO pakai sigma(G)".into()); } let w = grid(&g, a.get(1))?; let (mut re, mut im, mut ph) = (vec![], vec![], vec![]); let mut last: Option<f64> = None; for x in &w { let h = g.at(*x)?; let (p, q) = (h.0.data[0], h.1.data[0]); let mut f = q.atan2(p).to_degrees(); if let Some(l) = last { while f - l > 180.0 { f -= 360.0; } while f - l < -180.0 { f += 360.0; } } last = Some(f); re.push(p); im.push(q); ph.push(f); } let mag: Vec<f64> = re.iter().zip(&im).map(|(a, b)| a.hypot(*b)).collect(); Ok(rec(vec![("w", colv(w)), ("db", colv(mag.iter().map(|m| 20.0 * m.log10()).collect())), ("mag", colv(mag)), ("phase", colv(ph)), ("re", colv(re)), ("im", colv(im))])) };
    "sigma" "sigma(G [, w])  nilai singular tanggapan frekuensi MIMO; .w .sv .db" => |a| { let g = to_ss(arg(a, 0, U)?)?; let w = grid(&g, a.get(1))?; let mut d = vec![]; let k = g.m().min(g.p()); for x in &w { d.extend(lti::sigma_all(&g.at(*x)?)?.into_iter().take(k)); } let m = shape(d, k); let db = M::from_vec(m.rows, k, m.data.iter().map(|v| 20.0 * v.max(1e-300).log10()).collect()); Ok(rec(vec![("w", colv(w)), ("sv", tv(m)), ("db", tv(db))])) };
    "margins" "margins(L)  .gm .gm_db .pm (derajat) .wcg .wcp" => |a| { let m = margins(&to_ss(arg(a, 0, U)?)?)?; Ok(rec(vec![("gm", V::Scalar(m.0)), ("gm_db", V::Scalar(20.0 * m.0.log10())), ("pm", V::Scalar(m.1)), ("wcg", V::Scalar(m.2)), ("wcp", V::Scalar(m.3))])) };
    // ---- persamaan matriks dan kendali optimal
    "care" "care(A, B, Q, R)  A'X + XA - XBR^-1B'X + Q = 0" => |a| Ok(tv(la::lqr(&ten(arg(a, 0, U)?)?, &ten(arg(a, 1, U)?)?, &ten(arg(a, 2, U)?)?, &ten(arg(a, 3, U)?)?)?.1));
    "dare" "dare(A, B, Q, R)  Riccati diskret" => |a| Ok(tv(lti::dlqr(&ten(arg(a, 0, U)?)?, &ten(arg(a, 1, U)?)?, &ten(arg(a, 2, U)?)?, &ten(arg(a, 3, U)?)?)?.1));
    "dlqr" "dlqr(A, B, Q, R)  .K .P untuk x+ = A x + B u" => |a| { let (k, p) = lti::dlqr(&ten(arg(a, 0, U)?)?, &ten(arg(a, 1, U)?)?, &ten(arg(a, 2, U)?)?, &ten(arg(a, 3, U)?)?)?; Ok(rec(vec![("K", tv(k)), ("P", tv(p))])) };
    "dlyap" "dlyap(A, Q)  X = A X A' + Q" => |a| Ok(tv(lti::dlyap(&ten(arg(a, 0, U)?)?, &ten(arg(a, 1, U)?)?)?));
    "lqi" "lqi(G, Q, R)  LQR dengan aksi integral; Q untuk [x; integral galat]" => |a| { let g = to_ss(arg(a, 0, U)?)?; let (n, p, m) = (g.n(), g.p(), g.m()); let d = g.ts > 0.0; let (z, i) = (M::zeros(n, p), if d { eye(p) } else { M::zeros(p, p) }); let h = if d { g.ts } else { 1.0 }; let aa = lti::blk(&[&[&g.a, &z], &[&lti::sc(&g.c, -h), &i]]); let bb = lti::blk(&[&[&g.b], &[&lti::sc(&g.d, -h)]]); let (q, r) = (weight(arg(a, 1, U)?, n + p, "Q")?, weight(arg(a, 2, U)?, m, "R")?); let (k, x) = if d { lti::dlqr(&aa, &bb, &q, &r)? } else { la::lqr(&aa, &bb, &q, &r)? }; Ok(rec(vec![("K", tv(k)), ("P", tv(x))])) };
    "lqr_finite" "lqr_finite(G, Q, R, Qf, N)  LQR diskret waktu hingga; .K (daftar) .P0" => |a| { let g = to_ss(arg(a, 0, U)?)?; if g.ts == 0.0 { return Err("sistem harus diskret; pakai c2d dulu".into()); } let (q, r, mut p) = (weight(arg(a, 1, U)?, g.n(), "Q")?, weight(arg(a, 2, U)?, g.m(), "R")?, weight(arg(a, 3, U)?, g.n(), "Qf")?); let mut ks = vec![]; for _ in 0..n_at(a, 4, U)? as usize { let bp = la::mm(&lti::t(&g.b), &p); let k = la::solve(&lti::add(&r, &la::mm(&bp, &g.b)), &la::mm(&bp, &g.a))?; p = lti::sym(&lti::add(&q, &la::mm(&lti::t(&g.a), &la::mm(&p, &lti::sub(&g.a, &la::mm(&g.b, &k)))))); ks.push(tv(k)); } ks.reverse(); Ok(rec(vec![("K", V::List(ks.into())), ("P0", tv(p))])) };
    "place" "place(A, B, pole) atau place(G, pole)  penempatan pole, SISO dan MIMO; pole kompleks [re, im; re, -im]" => |a| { let (m, b, p) = if let V::Record(_) = arg(a, 0, U)? { let g = to_ss(&a[0])?; (g.a, g.b, arg(a, 1, U)?) } else { let m = ten(&a[0])?; let n = m.rows; let g = Ss::new(m, ten(arg(a, 1, U)?)?, eye(n), None, 0.0)?; (g.a, g.b, arg(a, 2, U)?) }; Ok(tv(lti::place(&m, &b, &poles_of(p)?)?)) };
    "kalman" "kalman(G, Qn, Rn)  pengamat optimal; Qn derau keadaan, Rn derau ukur; .L .P" => |a| { let g = to_ss(arg(a, 0, U)?)?; let (l, p) = robust::kalman(&g, &weight(arg(a, 1, U)?, g.n(), "Qn")?, &weight(arg(a, 2, U)?, g.p(), "Rn")?)?; Ok(rec(vec![("L", tv(l)), ("P", tv(p))])) };
    "lqg" "lqg(G, Q, R, Qn, Rn)  LQR + pengamat Kalman; .K .L .controller (masukan r - y)" => |a| { let g = to_ss(arg(a, 0, U)?)?; let (n, m, p) = (g.n(), g.m(), g.p()); let (k, l, c) = robust::lqg(&g, &weight(arg(a, 1, U)?, n, "Q")?, &weight(arg(a, 2, U)?, m, "R")?, &weight(arg(a, 3, U)?, n, "Qn")?, &weight(arg(a, 4, U)?, p, "Rn")?)?; let e = g.feedback(&Ss { c: lti::sc(&c.c, 1.0), ..c.clone() }, -1.0)?.poles()?; Ok(rec(vec![("K", from_ss(&c)), ("gain", tv(k)), ("L", tv(l)), ("controller", from_ss(&c)), ("poles", cplx(&e))])) };
    "ocp" "ocp(S, x0, sasaran, Q, R, N, dt [, [\"u_min\", ..., \"x_end\", ...]])  kendali optimal nonlinear; .t .x .u .cost .ok (layak) .optimal" => |a| { let s = to_sys(arg(a, 0, U)?)?; let o = Opt::new(a.get(7), LIM)?; let (n, m) = (s.x.len(), s.u.len()); let (q, r) = (weight(arg(a, 3, U)?, n, "Q")?, weight(arg(a, 4, U)?, m, "R")?); let qf = match o.get("Qf") { Some(v) => weight(v, n, "Qf")?, None => q.clone() }; let dt = n_at(a, 6, U)?; let nn = n_at(a, 5, U)? as usize; let p = Nmpc { d: Dyn::new(&s)?, q, r, qf, n: nn, dt: if s.ts > 0.0 { s.ts } else { dt }, sub: o.num("sub", 4.0)? as usize, lim: limits(&o)? }; let mut us = o.vec("us")?; if us.is_empty() { us = vec![0.0; m]; } let g = o.vec("guess")?; let tr = p.plan(0.0, &ten(&a[1])?.data, &ten(&a[2])?.data, &us, None, (g.len() == nn * m).then_some(&g[..]), o.num("iters", 300.0)? as usize)?; Ok(rec(vec![("t", colv((0..=nn).map(|k| k as f64 * p.dt).collect())), ("x", tv(tr.x)), ("u", tv(tr.u)), ("cost", V::Scalar(tr.cost)), ("ok", V::Scalar(tr.ok as u8 as f64)), ("optimal", V::Scalar(tr.best as u8 as f64))])) };
    // ---- prediktif
    "mpc" "mpc(G, Q, R, N [, [\"Ts\", 0.1, \"u_min\", -1, \"u_max\", 1, \"du_max\", ..., \"y_max\", ..., \"soft\", 1e4, \"on\", \"y\"]])  MPC linear berbatas, SISO dan MIMO" => |a| { let o = Opt::new(a.get(4), LIM)?; let mut g = to_ss(arg(a, 0, U)?)?; if g.ts == 0.0 { let ts = o.num("Ts", 0.0)?; if ts == 0.0 { return Err("sistem kontinu butuh \"Ts\"".into()); } g = g.c2d(ts, "zoh")?; } let on = matches!(o.get("on"), Some(V::Str(s)) if s == "y"); let q = weight(arg(a, 1, U)?, if on { g.p() } else { g.n() }, "Q")?; let r = weight(arg(a, 2, U)?, g.m(), "R")?; let qf = match o.get("Qf") { Some(v) => Some(weight(v, g.n(), "Qf")?), None => None }; let m = Mpc::new(g, q, r, qf, (n_at(a, 3, U)? as usize).max(1), limits(&o)?, on)?; let mut f = vec![("kind", V::Str("mpc".into())), ("N", V::Scalar(m.n as f64)), ("G", from_ss(&m.g)), ("Q", tv(m.q.clone())), ("R", tv(m.r.clone())), ("Qf", tv(m.qf.clone())), ("on", V::Str(if on { "y" } else { "x" }.into()))]; f.extend(lim_rec(&m.lim)); Ok(rec(f)) };
    "mpc_step" "mpc_step(M, x [, r] [, u_sebelumnya])  .u .plan .cost" => |a| { let V::Record(r) = arg(a, 0, U)? else { return Err("argumen pertama harus mpc(...)".into()) }; let m = mpc_of(r)?; let v = |i: usize| a.get(i).map(ten).transpose().map(|m| m.map(|m| m.data).unwrap_or_default()); let mut l = v(3)?; if l.is_empty() { l = vec![0.0; m.g.m()].into(); } let (u, c) = m.plan(&ten(arg(a, 1, U)?)?.data, &v(2)?, &l)?; Ok(rec(vec![("u", small(M::from_vec(m.g.m(), 1, u.data[..m.g.m()].to_vec()))), ("plan", tv(u)), ("cost", V::Scalar(c))])) };
    "nmpc" "nmpc(S, Q, R, N, Ts [, [\"u_min\", ..., \"x_max\", ...]])  MPC nonlinear" => |a| { let s = to_sys(arg(a, 0, U)?)?; let o = Opt::new(a.get(5), LIM)?; let (n, m) = (s.x.len(), s.u.len()); let q = weight(arg(a, 1, U)?, n, "Q")?; let qf = match o.get("Qf") { Some(v) => weight(v, n, "Qf")?, None => q.clone() }; let mut f = vec![("kind", V::Str("nmpc".into())), ("N", V::Scalar(n_at(a, 3, U)?)), ("Ts", V::Scalar(n_at(a, 4, U)?)), ("S", a[0].clone()), ("Q", tv(q)), ("R", tv(weight(arg(a, 2, U)?, m, "R")?)), ("Qf", tv(qf)), ("sub", V::Scalar(o.num("sub", 4.0)?))]; f.extend(lim_rec(&limits(&o)?)); Ok(rec(f)) };
    // ---- robust
    "hinfnorm" "hinfnorm(G)  .value .w puncak" => |a| { let (v, w) = to_ss(arg(a, 0, U)?)?.hinf()?; Ok(rec(vec![("value", V::Scalar(v)), ("w", V::Scalar(w))])) };
    "hinfsyn" "hinfsyn(P, ukuran, kendali)  pengendali H-tak-hingga lewat LMI; .K .gamma .norm" => |a| { let p = to_ss(arg(a, 0, U)?)?; let (k, g, v) = robust::hinfsyn(&p, n_at(a, 1, U)? as usize, n_at(a, 2, U)? as usize)?; Ok(rec(vec![("K", from_ss(&k)), ("gamma", V::Scalar(g)), ("norm", V::Scalar(v))])) };
    "mixsyn" "mixsyn(G, W1, W2 [, W3])  sensitivitas campuran: W1 S, W2 K S, W3 T; .K .gamma" => |a| { let g = to_ss(arg(a, 0, U)?)?; let w = |i: usize| -> R<Option<Ss>> { match a.get(i) { None => Ok(None), Some(V::Scalar(x)) if *x == 0.0 => Ok(None), Some(v) => Ok(Some(to_ss(v)?)) } }; let p = robust::augment(&g, w(1)?, w(2)?, w(3)?)?; let (k, gm, v) = robust::hinfsyn(&p, g.p(), g.m())?; Ok(rec(vec![("K", from_ss(&k)), ("gamma", V::Scalar(gm)), ("norm", V::Scalar(v)), ("P", from_ss(&p))])) };
    "mu_bound" "mu_bound(M, blok [, w])  batas atas nilai singular terstruktur; blok = [ukuran, ...]; .w .mu .peak" => |a| { let g = to_ss(arg(a, 0, U)?)?; let b: Vec<usize> = ten(arg(a, 1, U)?)?.data.iter().map(|v| *v as usize).collect(); let w = grid(&g, a.get(2))?; let v = robust::mu(&g, &b, &w)?; let pk = v.iter().copied().fold(0.0, f64::max); Ok(rec(vec![("w", colv(w)), ("mu", colv(v)), ("peak", V::Scalar(pk))])) };
    "robust_feedback" "robust_feedback([A1, A2, ...], [B1, B2, ...])  satu K untuk semua titik sudut (LMI kestabilan kuadratik); .K .P" => |a| { let l = |v: &V| -> R<Vec<M>> { match v { V::List(l) => l.iter().map(ten).collect(), v => Ok(vec![ten(v)?]) } }; let (k, p) = robust::polytope(&l(arg(a, 0, U)?)?, &l(arg(a, 1, U)?)?)?; Ok(rec(vec![("K", tv(k)), ("P", tv(p))])) };
    // ---- nonlinear
    "linearize" "linearize(S, x0, u0)  matriks A, B, C, D di titik kerja" => |a| { let s = to_sys(arg(a, 0, U)?)?; let x = ten(arg(a, 1, U)?)?.data; let u = match a.get(2) { Some(v) => ten(v)?.data, None => vec![0.0; s.u.len()].into() }; Ok(from_ss(&s.linearize(&x, &u)?)) };
    "equilibrium" "equilibrium(S, tebakan_x, u0)  titik setimbang" => |a| { let s = to_sys(arg(a, 0, U)?)?; let u = match a.get(2) { Some(v) => ten(v)?.data, None => vec![0.0; s.u.len()].into() }; Ok(colv(nonlin::equilibrium(&s, &ten(arg(a, 1, U)?)?.data, &u)?)) };
    "relative_degree" "relative_degree(S)  derajat relatif tiap keluaran" => |a| Ok(small({ let v = nonlin::degrees(&to_sys(arg(a, 0, U)?)?)?; M::from_vec(v.len(), 1, v.into_iter().map(|d| d as f64).collect()) }));
    "lie" "lie(S, \"h\")  turunan Lie sepanjang f dan g; .Lf .Lg" => |a| { let s = to_sys(arg(a, 0, U)?)?; let h = sy::parse(&texts(arg(a, 1, U)?)?[0])?; let (f0, g) = nonlin::affine(&s)?; Ok(rec(vec![("Lf", V::Str(s.lie(&h, &f0).to_string())), ("Lg", V::List(g.iter().map(|g| V::Str(s.lie(&h, g).to_string())).collect()))])) };
    "feedback_linearize" "feedback_linearize(S, pole)  linearisasi umpan balik masukan-keluaran, SISO dan MIMO; hasil: hukum kendali .u" => |a| { let s = to_sys(arg(a, 0, U)?)?; nonlin::feedback_linearize(&s, &ten(arg(a, 1, U)?)?.data) };
    "smc" "smc(S, lambda, eta, phi)  kendali modus luncur dengan lapisan batas" => |a| nonlin::smc(&to_sys(arg(a, 0, U)?)?, n_at(a, 1, U)?, n_at(a, 2, U)?, n_at(a, 3, U)?);
    "backstepping" "backstepping(S, [c1, c2, ...])  untuk bentuk umpan balik ketat; .u .V" => |a| nonlin::backstepping(&to_sys(arg(a, 0, U)?)?, &ten(arg(a, 1, U)?)?.data);
    "lyapunov_check" "lyapunov_check(S, \"V\", batas)  buktikan V > 0 dan V' < 0 di |xi| <= batas; .proven .Vdot" => |a| nonlin::lyapunov(&to_sys(arg(a, 0, U)?)?, &texts(arg(a, 1, U)?)?[0], &ten(arg(a, 2, U)?)?.data);
    "attraction" "attraction(S [, Q])  taksiran daerah tarikan x'Px <= c yang terbukti; .P .c" => |a| { let s = to_sys(arg(a, 0, U)?)?; let q = match a.get(1) { Some(v) => weight(v, s.x.len(), "Q")?, None => eye(s.x.len()) }; nonlin::attraction(&s, &q) };
    "mrac" "mrac(B, Am, Bm, gamma [, Q])  kendali adaptif acuan model x' = Am x + Bm r" => |a| Ok(rec(vec![("kind", V::Str("mrac".into())), ("B", tv(ten(arg(a, 0, U)?)?)), ("Am", tv(ten(arg(a, 1, U)?)?)), ("Bm", tv(ten(arg(a, 2, U)?)?)), ("gamma", V::Scalar(n_at(a, 3, U)?)), ("Q", match a.get(4) { Some(v) => tv(ten(v)?), None => tv(eye(ten(&a[1])?.rows)) })]));
    "schedule" "schedule(nomor_keadaan, [nilai], [K1, K2, ...])  penguatan terjadwal" => |a| { let V::List(k) = arg(a, 2, U)? else { return Err("K harus daftar matriks".into()) }; let p = ten(&a[1])?; if p.data.len() != k.len() || p.data.windows(2).any(|w| w[1] <= w[0]) { return Err("nilai harus menaik dan sebanyak K".into()); } Ok(rec(vec![("kind", V::Str("schedule".into())), ("state", V::Scalar(n_at(a, 0, U)? - 1.0)), ("at", tv(p)), ("K", a[2].clone())])) };
    // ---- PID dan simulasi
    "pid" "pid(kp, ki, kd [, [\"tf\", 0.01, \"u_min\", -1, \"u_max\", 1]])" => |a| { let o = Opt::new(a.get(3), LIM)?; let b = |k: &str, d: f64| o.vec(k).map(|v| v.first().copied().unwrap_or(d)); Ok(rec(vec![("kind", V::Str("pid".into())), ("kp", V::Scalar(n_at(a, 0, U)?)), ("ki", V::Scalar(a.get(1).and_then(num).unwrap_or(0.0))), ("kd", V::Scalar(a.get(2).and_then(num).unwrap_or(0.0))), ("tf", V::Scalar(o.num("tf", 0.0)?)), ("lo", V::Scalar(b("u_min", f64::NEG_INFINITY)?)), ("hi", V::Scalar(b("u_max", f64::INFINITY)?))])) };
    "tune_pid" "tune_pid(G [, \"itae\" | \"ise\" | \"zn\" | \"imc\"] [, waktu_akhir])  setelan PID; .pid .cost" => |a| { let g = to_ss(arg(a, 0, U)?)?; let how = match a.get(1) { Some(V::Str(s)) => s.as_str(), _ => "itae" }; let (p, c) = robust::tune_pid(&g, how, a.get(2).and_then(num))?; Ok(rec(vec![("pid", rec(vec![("kind", V::Str("pid".into())), ("kp", V::Scalar(p[0])), ("ki", V::Scalar(p[1])), ("kd", V::Scalar(p[2])), ("tf", V::Scalar(p[3])), ("lo", V::Scalar(f64::NEG_INFINITY)), ("hi", V::Scalar(f64::INFINITY))])), ("kp", V::Scalar(p[0])), ("ki", V::Scalar(p[1])), ("kd", V::Scalar(p[2])), ("cost", V::Scalar(c))])) };
    "simulate" "simulate(S, kendali, x0, waktu_akhir [, [\"r\", 1, \"dt\", 0.01, \"u_max\", 1, \"d\", \"0.1*sin(t)\"]])  loop tertutup untuk semua jenis pengendali; .t .x .y .u" => |a| simulate(a);
    // ---- identifikasi
    "arx" "arx(y, u, na, nb [, tundaan] [, Ts])  .G .a .b .fit" => |a| { let (y, u) = (ten(arg(a, 0, U)?)?, ten(arg(a, 1, U)?)?); let k = |i: usize, d: f64| a.get(i).and_then(num).unwrap_or(d); robust::arx_out(&y.data, &u, n_at(a, 2, U)? as usize, n_at(a, 3, U)? as usize, 0, k(4, 1.0) as usize, k(5, 1.0)) };
    "armax" "armax(y, u, na, nb, nc [, tundaan] [, Ts])  .G .a .b .c .fit" => |a| { let (y, u) = (ten(arg(a, 0, U)?)?, ten(arg(a, 1, U)?)?); let k = |i: usize, d: f64| a.get(i).and_then(num).unwrap_or(d); robust::arx_out(&y.data, &u, n_at(a, 2, U)? as usize, n_at(a, 3, U)? as usize, n_at(a, 4, U)? as usize, k(5, 1.0) as usize, k(6, 1.0)) };
    "subspace" "subspace(y, u, orde [, Ts])  identifikasi subruang MIMO; .G .sv .fit .x0" => |a| { let (y, u) = (ten(arg(a, 0, U)?)?, ten(arg(a, 1, U)?)?); let (g, sv, x0) = ident::subspace(&y, &u, n_at(a, 2, U)? as usize, a.get(3).and_then(num).unwrap_or(1.0), false)?; let e = g.lsim(&u, g.ts, &x0)?.0; let p = y.cols; let fit: Vec<f64> = (0..p).map(|j| { let c = |m: &M| (0..m.rows).map(|i| m.data[i * p + j]).collect::<Vec<_>>(); ident::fit(&c(&y), &c(&e)) }).collect(); Ok(rec(vec![("G", from_ss(&g)), ("sv", colv(sv)), ("fit", small(M::from_vec(p, 1, fit))), ("x0", colv(x0)), ("y", tv(e))])) };
    "greybox" "greybox(S, t, y, u, [\"m\", 1, \"b\", 0.1], x0)  taksir parameter fisik blok system; .params .se .fit" => |a| robust::greybox(&to_sys(arg(a, 0, U)?)?, &ten(arg(a, 1, U)?)?.data, &ten(arg(a, 2, U)?)?, &ten(arg(a, 3, U)?)?, arg(a, 4, U)?, &ten(arg(a, 5, U)?)?.data);
    "rls" "rls(Phi, y [, lambda])  kuadrat terkecil rekursif; .theta (baris = waktu)" => |a| { let (f, y) = (ten(arg(a, 0, U)?)?, ten(arg(a, 1, U)?)?.data); let l = a.get(2).and_then(num).unwrap_or(1.0); let n = f.cols; let (mut p, mut th, mut o) = (lti::sc(&eye(n), 1e6), M::zeros(n, 1), vec![]); if y.len() != f.rows { return Err("baris Phi dan y harus sama".into()); } for i in 0..f.rows { let x = M::from_vec(n, 1, f.data[i * n..(i + 1) * n].to_vec()); let px = la::mm(&p, &x); let s = l + la::mm(&lti::t(&x), &px).data[0]; let e = y[i] - la::mm(&lti::t(&x), &th).data[0]; for k in 0..n { th.data[k] += px.data[k] * e / s; } p = lti::sym(&lti::sc(&lti::sub(&p, &lti::sc(&la::mm(&px, &lti::t(&px)), 1.0 / s)), 1.0 / l)); o.extend(&th.data); } Ok(rec(vec![("theta", tv(shape(o, n))), ("last", tv(th))])) };
    "ekf" "ekf(S, y, u, Q, R, x0, P0, dt)  filter Kalman diperluas; .x .sd .y" => |a| robust::filter(a, false, U);
    "ukf" "ukf(S, y, u, Q, R, x0, P0, dt)  filter Kalman tanpa jejak; .x .sd .y" => |a| robust::filter(a, true, U);
    // ---- cerdas
    "fuzzy_eval" "fuzzy_eval(F, [masukan])  keluaran blok fuzzy; matriks = satu baris per titik" => |a| { let f = fuzzy_of(arg(a, 0, U)?)?; let x = ten(arg(a, 1, U)?)?; let n = f.inputs.len(); if x.cols == n && x.rows > 1 && n > 1 || (n == 1 && x.data.len() > 1) { let mut o = vec![]; for r in x.data.chunks(n) { o.extend(f.eval(r)?); } let k = o.len() / (x.data.len() / n); return Ok(tv(shape(o, k))); } let y = f.eval(&x.data)?; Ok(small(M::from_vec(y.len(), 1, y))) };
    "anfis" "anfis(X, y, jumlah_himpunan [, iterasi])  fuzzy yang dilatih dari data; .rmse .history" => |a| { let (x, y) = (ten(arg(a, 0, U)?)?, ten(arg(a, 1, U)?)?.data); let (f, h) = fuzzy::Anfis::train(&x, &y, n_at(a, 2, U)? as usize, a.get(3).and_then(num).unwrap_or(100.0) as usize)?; Ok(rec(vec![("kind", V::Str("anfis".into())), ("rmse", V::Scalar(*h.last().unwrap())), ("inputs", V::Scalar(f.n as f64)), ("sets", V::Scalar(f.k as f64)), ("center", colv(f.c)), ("width", colv(f.s)), ("p", tv(f.p)), ("history", colv(h))])) };
    "neural" "neural(X, Y, neuron [, iterasi] [, benih])  jaringan saraf dilatih Levenberg-Marquardt; bisa langsung jadi pengendali u = net([x; r])" => |a| { let (n, e) = ident::Net::train(&ten(arg(a, 0, U)?)?, &ten(arg(a, 1, U)?)?, n_at(a, 2, U)? as usize, a.get(3).and_then(num).unwrap_or(200.0) as usize, a.get(4).and_then(num).unwrap_or(1.0) as u64)?; Ok(from_net(&n, e, "net")) };
    "predict" "predict(model, X)  keluaran neural, anfis, atau fuzzy; baris = titik" => |a| { let V::Record(r) = arg(a, 0, U)? else { return Err("argumen pertama harus hasil neural() atau anfis()".into()) }; let x = ten(arg(a, 1, U)?)?; let ni = field(r, "inputs").and_then(num).unwrap_or(1.0) as usize; let x = if x.cols != ni && x.rows == ni { lti::t(&x) } else { x }; if x.cols != ni { return Err(format!("X harus punya {} kolom", ni)); } let mut o = vec![]; match kind(&a[0]) { "net" => { let n = net_of(r)?; for q in x.data.chunks(ni) { o.extend(n.eval(q)?); } } "anfis" => { let g = |k: &str| ten(need(r, k)?); let f = fuzzy::Anfis { n: ni, k: num(need(r, "sets")?).unwrap_or(2.0) as usize, c: g("center")?.data.into(), s: g("width")?.data.into(), p: g("p")? }; for q in x.data.chunks(ni) { o.push(f.eval(q)); } } _ => return Err("argumen pertama harus hasil neural() atau anfis()".into()) } let k = o.len() / x.rows; Ok(tv(shape(o, k))) };
    "narx" "narx(y, u, ny, nu, neuron)  model saraf dinamik; .model .fit (prediksi satu langkah)" => |a| { let (y, u) = (ten(arg(a, 0, U)?)?.data, ten(arg(a, 1, U)?)?.data); let (na, nb) = (n_at(a, 2, U)? as usize, n_at(a, 3, U)? as usize); let s = na.max(nb); if y.len() != u.len() || y.len() < 3 * s + 10 { return Err("y dan u harus sama panjang dan cukup banyak".into()); } let mut x = vec![]; for k in s..y.len() { x.extend((1..=na).map(|i| y[k - i]).chain((1..=nb).map(|i| u[k - i]))); } let (xm, ym) = (shape(x, na + nb), M::from_vec(y.len() - s, 1, y[s..].to_vec())); let (n, e) = ident::Net::train(&xm, &ym, n_at(a, 4, U)? as usize, 200, 1)?; let p: Vec<f64> = xm.data.chunks(na + nb).map(|q| n.eval(q).map(|v| v[0])).collect::<R<_>>()?; let ft = ident::fit(&ym.data, &p); Ok(rec(vec![("model", from_net(&n, e, "net")), ("fit", V::Scalar(ft)), ("y", colv(p))])) };
    "lqr_learn" "lqr_learn(X, U, Xn, Q, R [, K0])  LQR dari data tanpa model (pembelajaran penguatan); .K .P .iters" => |a| { let g = |i: usize| ten(arg(a, i, U)?); let (x, u, xn) = (g(0)?, g(1)?, g(2)?); let (q, r) = (weight(&a[3], x.cols, "Q")?, weight(arg(a, 4, U)?, u.cols, "R")?); let k0 = match a.get(5) { Some(v) => ten(v)?, None => M::zeros(u.cols, x.cols) }; let (k, p, it) = ident::lqr_learn(&x, &u, &xn, &q, &r, &k0, 100)?; Ok(rec(vec![("K", tv(k)), ("P", tv(p)), ("iters", V::Scalar(it as f64))])) };
    } }
}
