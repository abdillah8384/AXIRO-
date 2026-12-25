//! Rancangan kendali nonlinear secara simbolik, dan bukti kestabilan Lyapunov.
//!
//! Rujukan: Isidori, *Nonlinear Control Systems* (1995); Khalil, *Nonlinear Systems* (2002);
//! Slotine & Li, *Applied Nonlinear Control* (1991); Krstić, Kanellakopoulos & Kokotović (1995).
use std::sync::Arc;

use super::lti::{self, R};
use super::sys::Sys;
use super::{colv, rec, tv};
use crate::bytecode::Value as V;
use crate::aml;
use crate::linalg::{self as la, C};
use crate::symbolic::{self as sy, Code, E};
use crate::tensor::Tensor as M;

fn mul(a: E, b: E) -> E { E::Mul(vec![a, b]) }
fn add(a: E, b: E) -> E { E::Add(vec![a, b]) }
fn k(a: f64, e: E) -> E { mul(E::N(a), e) }
fn inv(e: E) -> E { E::Pow(Box::new(e), Box::new(E::N(-1.0))) }
fn var(s: &str) -> E { E::V(s.into()) }

/// f(x) dan kolom g_j(x) pada x' = f + g u.
pub fn affine(s: &Sys) -> R<(Vec<E>, Vec<Vec<E>>)> {
    if s.ts > 0.0 { return Err("rancangan ini untuk sistem kontinu".into()); }
    let g: Vec<Vec<E>> = s.u.iter().map(|u| s.f.iter().map(|f| sy::diff(f, u)).collect()).collect();
    if g.iter().flatten().any(|e| s.u.iter().any(|u| sy::has(e, u))) { return Err("sistem harus afin terhadap u: x' = f(x) + g(x) u".into()); }
    let f = s.f.iter().map(|f| { let mut e = f.clone(); for u in &s.u { e = sy::subs(&e, u, &E::N(0.0)); } sy::simp(&e) }).collect();
    Ok((f, g))
}
fn zero(e: &E) -> bool { matches!(e, E::N(v) if v.abs() < 1e-14) }

/// Untuk tiap keluaran: L_f^i h (i = 0..rho) dan baris L_g L_f^(rho-1) h.
fn chains(s: &Sys) -> R<Vec<(Vec<E>, Vec<E>)>> {
    let (f, g) = affine(s)?;
    s.h.iter().zip(&s.y).map(|(h, y)| {
        if s.u.iter().any(|u| sy::has(h, u)) { return Err(format!("keluaran {} memuat u langsung", y)); }
        let mut c = vec![h.clone()];
        for _ in 0..s.x.len() {
            let l: Vec<E> = g.iter().map(|g| s.lie(c.last().unwrap(), g)).collect();
            let n = s.lie(c.last().unwrap(), &f);
            c.push(n);
            if l.iter().any(|e| !zero(e)) { return Ok((c, l)); }
        }
        Err(format!("derajat relatif {} tidak terdefinisi: u tidak memengaruhi keluaran ini", y))
    }).collect()
}
pub fn degrees(s: &Sys) -> R<Vec<usize>> { Ok(chains(s)?.iter().map(|c| c.0.len() - 1).collect()) }

fn law(s: &Sys, u: Vec<E>, extra: Vec<(&str, V)>) -> V {
    let mut f = vec![("kind", V::Str("law".into())), ("u", V::List(u.iter().map(|e| V::Str(sy::simp(e).to_string())).collect())), ("params", V::List(s.ps.iter().flat_map(|(n, v)| [V::Str(n.clone()), V::Scalar(*v)]).collect()))];
    f.extend(extra);
    rec(f)
}
fn refs(p: usize) -> Vec<E> { if p == 1 { vec![var("r")] } else { (1..=p).map(|i| var(&format!("r{}", i))).collect() } }

/// Selesaikan matriks simbolik persegi kecil (aturan adjugat).
fn det(a: &[E], n: usize) -> E {
    if n == 1 { return a[0].clone(); }
    E::Add((0..n).filter(|j| !zero(&a[*j])).map(|j| { let m: Vec<E> = (1..n).flat_map(|i| (0..n).filter(move |c| *c != j).map(move |c| i * n + c)).map(|q| a[q].clone()).collect(); k(if j % 2 == 0 { 1.0 } else { -1.0 }, mul(a[j].clone(), det(&m, n - 1))) }).chain([E::N(0.0)]).collect())
}
fn solve(a: &[E], b: &[E], n: usize) -> R<Vec<E>> {
    let d = sy::simp(&det(a, n));
    if zero(&d) { return Err("matriks pelepas kopling singular: derajat relatif vektor tidak terdefinisi".into()); }
    Ok((0..n).map(|c| { let mut m = a.to_vec(); for i in 0..n { m[i * n + c] = b[i].clone(); } mul(det(&m, n), inv(d.clone())) }).collect())
}

pub fn feedback_linearize(s: &Sys, poles: &[f64]) -> R<V> {
    let c = chains(s)?;
    let m = s.u.len();
    if c.len() != m { return Err(format!("jumlah keluaran ({}) harus sama dengan jumlah masukan ({})", c.len(), m)); }
    let rho: usize = c.iter().map(|c| c.0.len() - 1).sum();
    if poles.len() != rho && poles.len() != 1 { return Err(format!("butuh {} pole (jumlah derajat relatif), diberikan {}", rho, poles.len())); }
    if poles.iter().any(|p| *p >= 0.0) { return Err("pole harus negatif".into()); }
    let r = refs(m);
    let (mut a, mut b, mut q) = (vec![], vec![], 0);
    for (i, (l, g)) in c.iter().enumerate() {
        let d = l.len() - 1;
        let p: Vec<C> = (0..d).map(|j| C(poles[if poles.len() == 1 { 0 } else { q + j }], 0.0)).collect();
        q += d;
        let co = lti::poly(&p); // 1, a1, ..., ad
        // v = -ad (h - r) - ... - a1 h^(d-1)
        let mut v = vec![k(-1.0, l[d].clone())];
        for j in 0..d { let e = if j == 0 { add(l[0].clone(), k(-1.0, r[i].clone())) } else { l[j].clone() }; v.push(k(-co[d - j], e)); }
        a.extend(g.clone());
        b.push(E::Add(v));
    }
    let u = solve(&a, &b, m)?;
    let hid = s.x.len() - rho;
    Ok(law(s, u, vec![("degree", colv(c.iter().map(|c| (c.0.len() - 1) as f64).collect())), ("internal", V::Scalar(hid as f64)), ("note", V::Str(if hid > 0 { format!("{} keadaan menjadi dinamika internal; pastikan dinamika nolnya stabil", hid) } else { "linearisasi penuh".into() }))]))
}

pub fn smc(s: &Sys, lam: f64, eta: f64, phi: f64) -> R<V> {
    if !(lam > 0.0 && eta > 0.0 && phi > 0.0) { return Err("lambda, eta, dan phi harus positif".into()); }
    let c = chains(s)?;
    let m = s.u.len();
    if c.len() != m { return Err("jumlah keluaran harus sama dengan jumlah masukan".into()); }
    let r = refs(m);
    let (mut a, mut b, mut surf) = (vec![], vec![], vec![]);
    for (i, (l, g)) in c.iter().enumerate() {
        let d = l.len() - 1;
        let co = lti::poly(&vec![C(-lam, 0.0); d - 1]);
        let e = |j: usize| if j == 0 { add(l[0].clone(), k(-1.0, r[i].clone())) } else { l[j].clone() };
        let sf = sy::simp(&E::Add((0..d).map(|j| k(co[d - 1 - j], e(j))).collect()));
        // sat(s/phi) = (|s/phi + 1| - |s/phi - 1|)/2
        let z = k(1.0 / phi, sf.clone());
        let ab = |c: f64| E::F(sy::Fun::Abs, Box::new(add(z.clone(), E::N(c))));
        let sat = k(0.5, add(ab(1.0), k(-1.0, ab(-1.0))));
        let mut v = vec![k(-1.0, l[d].clone()), k(-eta, sat)];
        for j in 0..d - 1 { v.push(k(-co[d - 1 - j], e(j + 1))); }
        a.extend(g.clone());
        b.push(E::Add(v));
        surf.push(V::Str(sf.to_string()));
    }
    Ok(law(s, solve(&a, &b, m)?, vec![("s", V::List(surf.into()))]))
}

/// x1' = f1(x1) + g1(x1) x2, ..., xn' = fn + gn u; sasaran x1 -> r tetap.
pub fn backstepping(s: &Sys, c: &[f64]) -> R<V> {
    let n = s.x.len();
    if s.u.len() != 1 { return Err("backstepping: satu masukan".into()); }
    if c.len() != n || c.iter().any(|c| *c <= 0.0) { return Err(format!("butuh {} penguatan positif", n)); }
    if s.ts > 0.0 { return Err("backstepping: untuk sistem kontinu".into()); }
    let next = |i: usize| if i + 1 < n { &s.x[i + 1] } else { &s.u[0] };
    let (mut f, mut g) = (vec![], vec![]);
    for i in 0..n {
        let gi = sy::diff(&s.f[i], next(i));
        if zero(&gi) || sy::has(&gi, next(i)) { return Err(format!("persamaan {}' harus afin terhadap {}", s.x[i], next(i))); }
        let fi = sy::simp(&sy::subs(&s.f[i], next(i), &E::N(0.0)));
        if s.x.iter().skip(i + 1).chain(&s.u).any(|v| sy::has(&fi, v) || sy::has(&gi, v)) { return Err(format!("bukan bentuk umpan balik ketat: {}' memuat keadaan yang terlalu jauh", s.x[i])); }
        f.push(fi); g.push(gi);
    }
    let mut z = vec![add(var(&s.x[0]), k(-1.0, var("r")))];
    let mut al = E::N(0.0);
    for i in 0..n {
        let mut t = vec![k(-1.0, f[i].clone()), k(-c[i], z[i].clone())];
        if i > 0 {
            t.push(k(-1.0, mul(g[i - 1].clone(), z[i - 1].clone())));
            for j in 0..i { t.push(mul(sy::diff(&al, &s.x[j]), add(f[j].clone(), mul(g[j].clone(), var(&s.x[j + 1]))))); }
        }
        al = sy::simp(&mul(E::Add(t), inv(g[i].clone())));
        if i + 1 < n { z.push(sy::simp(&add(var(&s.x[i + 1]), k(-1.0, al.clone())))); }
    }
    let v = sy::simp(&k(0.5, E::Add(z.iter().map(|z| E::Pow(Box::new(z.clone()), Box::new(E::N(2.0)))).collect())));
    Ok(law(s, vec![al], vec![("V", V::Str(v.to_string())), ("z", V::List(z.iter().map(|z| V::Str(z.to_string())).collect()))]))
}

pub fn equilibrium(s: &Sys, x0: &[f64], u: &[f64]) -> R<Vec<f64>> {
    let mut ps = s.ps.clone();
    ps.extend(s.u.iter().cloned().zip(u.iter().copied()));
    ps.push(("t".into(), 0.0));
    let f: Vec<E> = if s.ts > 0.0 { s.f.iter().zip(&s.x).map(|(f, x)| add(f.clone(), k(-1.0, var(x)))).collect() } else { s.f.clone() };
    if x0.len() != s.x.len() { return Err(format!("tebakan harus berisi {} nilai", s.x.len())); }
    Ok(crate::numeric::newton_sys(&crate::numeric::Sys::new(&f, &s.x, &[], &ps)?, x0)?.0)
}

/// Selesaikan `max e` pada kotak dengan kendala tambahan; hasilnya (status, nilai, batas atas terbukti).
fn worst(names: &[String], ps: &[(String, f64)], e: &E, bx: &[f64], cons: &[String], limit: f64) -> R<(String, f64, f64)> {
    let mut e = e.clone();
    for (n, v) in ps { e = sy::subs(&e, n, &E::N(*v)); }
    let mut l: Vec<(usize, String)> = names.iter().zip(bx).map(|(n, b)| format!("var q_{} in {}..{}", n, -b, *b)).chain([format!("max {}", rename(&sy::simp(&e), names))]).chain(cons.iter().cloned()).enumerate().map(|(i, s)| (i + 1, s)).collect();
    l.dedup();
    let t = Arc::new(aml::dsl::parse_model("bukti", &l)?);
    let V::Model(m) = aml::bind(&t, vec![])? else { unreachable!() };
    let r = aml::solve_model(&m, "auto", limit)?;
    let g = |k: &str| r.fields.iter().find(|f| f.0 == k).and_then(|f| super::num(&f.1)).unwrap_or(f64::NAN);
    Ok((r.fields[0].1.clone_str(), g("obj"), g("bound")))
}
trait Txt { fn clone_str(&self) -> String; }
impl Txt for V { fn clone_str(&self) -> String { if let V::Str(s) = self { s.clone() } else { String::new() } } }
/// Nama keadaan diberi awalan supaya tidak bentrok dengan nama yang dipakai blok model.
fn rename(e: &E, names: &[String]) -> String { let mut e = e.clone(); for n in names { e = sy::subs(&e, n, &var(&format!("q_{}", n))); } e.to_string() }

pub fn lyapunov(s: &Sys, v: &str, bx: &[f64]) -> R<V> {
    let v = sy::parse(v)?;
    let n = s.x.len();
    let bx: Vec<f64> = if bx.len() == 1 { vec![bx[0]; n] } else { bx.to_vec() };
    if bx.len() != n || bx.iter().any(|b| !(*b > 0.0)) { return Err(format!("batas harus {} angka positif", n)); }
    let mut f = s.f.clone();
    for e in &mut f { for u in &s.u { *e = sy::subs(e, u, &E::N(0.0)); } }
    if f.iter().any(|e| sy::has(e, "t")) { return Err("sistem tidak boleh bergantung waktu".into()); }
    let at0 = |e: &E| Code::new(e, &s.vars(), &s.ps).map(|c| c.eval(&vec![0.0; n + s.u.len() + 1]));
    for e in &f { if at0(e)?.abs() > 1e-9 { return Err("titik asal bukan titik setimbang; geser koordinat dulu".into()); } }
    if at0(&v)?.abs() > 1e-12 { return Err("V(0) harus 0".into()); }
    let dv = if s.ts > 0.0 { let mut w = v.clone(); for x in &s.x { w = sy::subs(&w, x, &var(&format!("{}__", x))); } for (x, e) in s.x.iter().zip(&f) { w = sy::subs(&w, &format!("{}__", x), e); } sy::simp(&add(w, k(-1.0, v.clone()))) } else { s.lie(&v, &f) };
    // Buang lingkungan kecil titik asal: di sana dipakai linearisasi
    let rmin = 0.02 * bx.iter().copied().fold(f64::INFINITY, f64::min);
    let ring = format!("{} >= {}", s.x.iter().map(|x| format!("q_{}^2", x)).collect::<Vec<_>>().join(" + "), rmin * rmin);
    let (s1, a1, b1) = worst(&s.x, &s.ps, &k(-1.0, v.clone()), &bx, &[ring.clone()], 30.0)?;
    let (s2, a2, b2) = worst(&s.x, &s.ps, &dv, &bx, &[ring], 30.0)?;
    let pos = s1 == "optimal" && b1 < 0.0;
    let dec = s2 == "optimal" && b2 < 0.0;
    let ok = |b: bool| V::Scalar(b as u8 as f64);
    Ok(rec(vec![("proven", ok(pos && dec)), ("Vdot", V::Str(dv.to_string())), ("V_min", V::Scalar(-a1)), ("Vdot_max", V::Scalar(a2)), ("V_positive", ok(pos)), ("Vdot_negative", ok(dec)), ("radius", V::Scalar(rmin)),
        ("note", V::Str(if pos && dec { format!("terbukti secara numerik global untuk |xi| <= batas di luar radius {:.3}", rmin) } else if a1 >= 0.0 && s1 == "optimal" { "V tidak definit positif di daerah ini".into() } else if a2 >= 0.0 { "V' tidak negatif di daerah ini; perkecil batas atau ganti V".into() } else { "belum terbukti dalam batas waktu".into() }))]))
}

pub fn attraction(s: &Sys, q: &M) -> R<V> {
    let n = s.x.len();
    if s.ts > 0.0 { return Err("untuk sistem kontinu".into()); }
    let g = s.linearize(&vec![0.0; n], &vec![0.0; s.u.len()])?;
    if !g.stable()? { return Err("titik asal tidak stabil (linearisasi)".into()); }
    let p = lti::sym(&la::lyap(&lti::t(&g.a), q)?);
    let v = sy::simp(&E::Add((0..n).flat_map(|i| (0..n).map(move |j| (i, j))).map(|(i, j)| k(p.data[i * n + j], mul(var(&s.x[i]), var(&s.x[j])))).collect()));
    let mut f = s.f.clone();
    for e in &mut f { for u in &s.u { *e = sy::subs(e, u, &E::N(0.0)); } }
    let dv = s.lie(&v, &f);
    let pi = la::inv(&p)?;
    let vt = rename(&v, &s.x);
    let ok = |c: f64| -> R<bool> {
        let bx: Vec<f64> = (0..n).map(|i| (c * pi.data[i * n + i]).sqrt() * 1.0001).collect();
        let (st, a, b) = worst(&s.x, &s.ps, &dv, &bx, &[format!("{} <= {}", vt, c), format!("{} >= {}", vt, 0.01 * c)], 10.0)?;
        Ok(st == "optimal" && a < 0.0 && b < 0.0)
    };
    let (mut lo, mut hi) = (0.0, 1.0);
    while ok(hi)? { lo = hi; hi *= 2.0; if hi > 1e6 { break; } }
    if lo == 0.0 { let mut c = 0.5; for _ in 0..30 { if ok(c)? { lo = c; break; } hi = c; c *= 0.5; } }
    if lo > 0.0 && hi <= 1e6 { for _ in 0..12 { let m = 0.5 * (lo + hi); if ok(m)? { lo = m; } else { hi = m; } } }
    Ok(rec(vec![("P", tv(p)), ("c", V::Scalar(lo)), ("V", V::Str(v.to_string())), ("global", V::Scalar((hi > 1e6) as u8 as f64)), ("note", V::Str("semua lintasan dari dalam x'Px <= c menuju titik asal".into()))]))
}
