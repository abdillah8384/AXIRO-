//! Membaca hasil menurut label, harga bayangan, kelonggaran, perbaikan model tak layak, dan
//! penulisan ulang persamaan dalam bentuk yang bisa dibaca.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use super::bilevel::{fix, Vals};
use super::bnb::{self, Opts};
use super::dsl::{Section, Stmt};
use super::expr::{Ctx, NOT_KKT, V};
use super::program::{Lin, Program, Row, St, INF};
use super::sets::{label, number, text, tuple, Dom, Key, World};
use super::{Model, Record};
use crate::bytecode::Value;
use crate::tensor::Tensor;

type R<T> = Result<T, String>;

pub fn data(v: &Value) -> R<Vec<f64>> {
    Ok(match v { Value::Scalar(x) => vec![*x], Value::Tensor(t) => t.data.clone().into(), Value::Nd(a) => a.data.clone().into(), _ => return Err("nilai bukan angka".into()) })
}

fn clean(e: String) -> String { e.replace(NOT_KKT, "") }

/// Nilai variabel dari hasil `solve`, kembali ke urutan anggota domain.
fn values(m: &Model, s: &Record) -> R<Vals> {
    let w = m.world();
    m.tpl.levels.iter().flat_map(|l| &l.vars).map(|v| {
        let x = s.get(&v.name)?;
        let d = data(&x)?;
        let t = match w.doms.get(&v.name) { Some(k) => { let f = k.unshape(&d); Tensor::from_vec(f.len(), 1, f) } None => if let Value::Tensor(t) = x { t } else { Tensor::from_vec(1, 1, d) } };
        Ok((v.name.clone(), t))
    }).collect()
}

pub fn keys(a: &[Value]) -> R<Vec<Key>> {
    a.iter().map(|v| match v { Value::Str(s) => Ok(text(s)), Value::Scalar(x) => number(*x).ok_or_else(|| format!("label {} bukan bilangan bulat", x)), _ => Err("label harus angka bulat atau teks".into()) }).collect()
}

/// look(s, "P", "g1", 3)
pub fn look(s: &Record, name: &str, k: &[Value]) -> R<f64> {
    let v = s.get(name)?;
    let k = keys(k)?;
    let Some(d) = s.world.as_ref().and_then(|w| w.doms.get(name)) else { return Err(format!("'{}' tidak berindeks himpunan; ambil langsung dengan s.{}[...]", name, name)) };
    if k.len() != d.arity { return Err(format!("'{}' punya {} indeks, tetapi diberi {}", name, d.arity, k.len())); }
    let p = d.find(&k).ok_or_else(|| format!("{}[{}] tidak ada", name, tuple(&k)))?;
    Ok(d.unshape(&data(&v)?)[p])
}

/// Baris [label..., nilai] untuk semua nilai yang tidak nol.
pub fn table(s: &Record, name: &str, all: bool) -> R<Value> {
    let v = data(&s.get(name)?)?;
    let Some(d) = s.world.as_ref().and_then(|w| w.doms.get(name)) else { return Err(format!("'{}' tidak berindeks himpunan", name)) };
    let f = d.unshape(&v);
    Ok(Value::List(f.iter().enumerate().filter(|(_, x)| all || x.abs() > 1e-9).map(|(i, x)| Value::List(d.key(i).into_iter().map(label).chain([Value::Scalar(*x)]).collect())).collect()))
}

pub fn members(w: &World, name: &str) -> R<Value> {
    let s = w.sets.get(name).ok_or_else(|| format!("himpunan '{}' tidak ada (tersedia: {})", name, { let mut v: Vec<_> = w.sets.keys().cloned().collect(); v.sort(); v.join(", ") }))?;
    Ok(Value::List(s.iter().map(|k| if k.len() == 1 { label(k[0]) } else { Value::List(k.iter().map(|k| label(*k)).collect()) }).collect()))
}

fn built(m: &Model, tweak: impl FnOnce(&mut Ctx)) -> R<Ctx> {
    if m.tpl.levels.len() != 1 { return Err("hanya untuk model satu level".into()); }
    let s = &m.tpl.levels[0];
    let mut c = Ctx::new(&m.caps);
    tweak(&mut c);
    c.declare(s, &m.caps).map_err(clean)?;
    let rows = c.stmts(s).map_err(clean)?;
    let obj = c.objective(s).map_err(clean)?;
    c.finalize(rows, obj, None).map_err(clean)?;
    Ok(c)
}

/// Selesaikan `p` dengan mesin yang sesuai strukturnya.
fn quick(p: &Program, limit: f64) -> R<(St, Vec<f64>)> {
    if let Some(l) = p.milp() {
        let r = axiro_solver::engine(if l.int.iter().any(|b| *b) { "bnc" } else { "simplex" }).unwrap().solve(&l, limit)?;
        use axiro_solver::Status as S;
        match r.status { S::Infeasible => return Ok((St::Infeasible, vec![])), S::Optimal | S::Feasible => { let mut x = r.x; x.truncate(p.n()); return Ok((if r.status == S::Optimal { St::Optimal } else { St::Feasible }, x)) }, S::Unbounded => return Ok((St::Unbounded, vec![])), _ => {} }
    }
    let r = bnb::solve(p, &[], &Opts { time_limit: limit, ..Default::default() })?;
    Ok((r.st, r.x))
}

fn cons(s: &Section) -> HashMap<usize, String> { s.stmts.iter().filter_map(|c| if let Stmt::Con { label, line, .. } = c { Some((*line, label.clone())) } else { None }).collect() }

/// Susun nilai per baris model menjadi satu medan per kendala.
fn gather(m: &Model, who: &[(usize, u32, u32, f64)], v: &[f64], add: bool) -> (Vec<(String, Value)>, World) {
    let w = m.world();
    let mut out = World { sets: w.sets.clone(), ..Default::default() };
    let mut f = vec![];
    for st in &m.tpl.levels[0].stmts {
        let Stmt::Con { label, line, .. } = st else { continue };
        let mine = who.iter().zip(v).filter(|x| x.0 .0 == *line);
        match w.cons.get(line) {
            Some(d) => {
                let mut x = vec![if add { 0.0 } else { INF }; d.n];
                for (t, y) in mine { let e = &mut x[t.1 as usize]; *e = if add { *e + y } else { e.min(*y) }; }
                x.iter_mut().for_each(|e| if !e.is_finite() { *e = 0.0; });
                f.push((label.clone(), d.shape(&x, 0.0)));
                out.doms.insert(label.clone(), d.clone());
            }
            None => { let x: Vec<f64> = mine.map(|x| *x.1).collect(); f.push((label.clone(), if x.len() == 1 { Value::Scalar(x[0]) } else { Value::Tensor(Tensor::from_vec(x.len(), 1, x)) })); }
        }
    }
    (f, out)
}

/// Harga bayangan tiap kendala dan biaya tereduksi tiap variabel. Variabel bulat dikunci pada nilai solusi.
pub fn duals(m: &Model, s: &Record) -> R<Record> {
    let vals = values(m, s)?;
    let c = built(m, |_| {})?;
    let sec = &m.tpl.levels[0];
    let mut p = c.p.clone();
    let mut at: HashMap<String, Vec<usize>> = HashMap::new();
    for (n, t) in &vals {
        let Some(V::A { d, .. }) = c.env.get(n) else { continue };
        let ix: Vec<usize> = d.iter().map(|e| e.t[0].0).collect();
        for (i, x) in ix.iter().zip(&t.data) { if p.int[*i] { p.lo[*i] = x.round(); p.hi[*i] = x.round(); } }
        at.insert(n.clone(), ix);
    }
    if !p.bilins.is_empty() || !p.nls.is_empty() || !p.psd.is_empty() { return Err("harga bayangan tidak tersedia untuk model nonlinear atau matriks".into()); }
    // Biner bantu (semi, pwl, or, ->) dan pasangan "salah satunya nol" dikunci pada pilihan terbaiknya
    if !p.pairs.is_empty() || (0..p.n()).any(|i| p.int[i] && p.lo[i] != p.hi[i]) {
        let (_, x) = quick(&p, 60.0)?;
        if x.is_empty() { return Err("harga bayangan: solusi yang diberikan tidak layak untuk model ini".into()); }
        for i in 0..p.n() { if p.int[i] { p.lo[i] = x[i].round(); p.hi[i] = p.lo[i]; } }
        for q in std::mem::take(&mut p.pairs) {
            let (zero, free) = if q.p.eval(&x).abs() <= q.q.eval(&x).abs() { (q.p, q.q) } else { (q.q, q.p) };
            p.rows.push(Row { e: zero, eq: true });
            p.rows.push(Row { e: free.scale(-1.0), eq: false });
        }
    }
    p.int.iter_mut().for_each(|b| *b = false);
    let r = p.solve_relax(&p.lo, &p.hi, &[], 120.0);
    if r.st != St::Optimal { return Err(format!("harga bayangan tidak dapat dihitung (status {})", r.st.name())); }
    // Urutan `std_rows`: kesamaan (variabel terkunci lalu baris), kemudian pertidaksamaan (batas lalu baris)
    let n = p.n();
    let (mut eq, mut le): (Vec<(bool, usize, f64)>, Vec<(bool, usize, f64)>) = (vec![], vec![]);
    for i in 0..n {
        if p.hi[i] - p.lo[i] <= 1e-11 { eq.push((true, i, -1.0)); continue; }
        if p.lo[i] > -1e20 { le.push((true, i, 1.0)); }
        if p.hi[i] < 1e20 { le.push((true, i, -1.0)); }
    }
    for (k, r) in p.rows.iter().enumerate() {
        if r.e.is_const() { continue; }
        let g = r.e.t.iter().map(|v| v.1.abs()).fold(0.0, f64::max);
        if r.eq { eq.push((false, k, 1.0 / g)); } else { le.push((false, k, 1.0 / g)); }
    }
    let sgn = if sec.max { -1.0 } else { 1.0 };
    let (mut y, mut rc) = (vec![0.0; p.rows.len()], vec![0.0; n]);
    let big = r.dual.iter().fold(1.0f64, |a, b| a.max(b.abs()));
    for ((bound, i, w), z) in eq.iter().chain(&le).zip(&r.dual) {
        // Derau titik-dalam dibuang: 8 angka penting
        let z = if z.abs() < 1e-7 * big { 0.0 } else { format!("{:.7e}", z).parse().unwrap_or(*z) };
        if *bound { rc[*i] += sgn * w * z; } else { y[*i] = -sgn * w * z; }
    }
    let who = &c.who;
    let v: Vec<f64> = who.iter().zip(&y).map(|(t, y)| t.3 * y).collect();
    let (mut f, mut w) = gather(m, who, &v, true);
    f.insert(0, ("status".into(), Value::Str("optimal".into())));
    let mw = m.world();
    for v in &sec.vars {
        let x: Vec<f64> = at[&v.name].iter().map(|i| rc[*i]).collect();
        let n = format!("rc_{}", v.name);
        f.push((n.clone(), match mw.doms.get(&v.name) { Some(d) => { w.doms.insert(n, d.clone()); d.shape(&x, 0.0) } None if x.len() == 1 => Value::Scalar(x[0]), None => Value::Tensor(Tensor::from_vec(x.len(), 1, x)) }));
    }
    Ok(Record { fields: f, world: Some(Arc::new(w)) })
}

/// Sisa ruang tiap kendala pada solusi (0 = aktif, negatif = dilanggar).
pub fn slacks(m: &Model, s: &Record) -> R<Record> {
    if m.tpl.levels.len() != 1 { return Err("slacks(): hanya untuk model satu level".into()); }
    let mut c = Ctx::new(&fix(&m.caps, &values(m, s)?));
    let rows = c.stmts(&m.tpl.levels[0]).map_err(clean)?;
    let v: Vec<f64> = rows.iter().map(|r| if r.eq { -r.e.c.abs() } else { -r.e.c }).map(|x| if x.abs() < 1e-9 { 0.0 } else { x }).collect();
    let (f, w) = gather(m, &c.who, &v, false);
    Ok(Record { fields: f, world: Some(Arc::new(w)) })
}

/// Pelonggaran kendala terkecil (jumlah mutlak) yang membuat model layak.
pub fn repair(m: &Model, limit: f64) -> R<Record> {
    let c = built(m, |c| c.elastic = true)?;
    let (st, x) = quick(&c.p, limit)?;
    if x.is_empty() {
        return Err(if st == St::Infeasible { "repair(): batas variabel saja sudah bertentangan; periksa 'in lo..hi' dan tipe bulat".to_string() } else { format!("repair(): gagal ({})", st.name()) });
    }
    let mut l = vec![];
    let mut sum = 0.0;
    for (n, i, up) in &c.softs {
        if x[*i] > 1e-6 { sum += x[*i]; l.push(Value::Str(format!("{}: sisi kiri {} {:.6}", n, if *up > 0.0 { "terlalu besar" } else { "terlalu kecil" }, x[*i]))); }
    }
    let f = vec![("status".into(), Value::Str(if l.is_empty() { "layak".into() } else { "perlu_dilonggarkan".into() })), ("total".into(), Value::Scalar(sum)), ("detail".into(), Value::List(l.into())), ("bukti".into(), Value::Str(if st == St::Optimal { "optimal" } else { "terbaik yang ditemukan" }.into()))];
    Ok(Record { fields: f, world: None })
}

/// Kendala yang saling bertentangan, sampai ke anggota berindeksnya.
pub fn conflict(m: &Model, limit: f64) -> Option<Vec<String>> {
    if m.tpl.levels.len() != 1 { return None; }
    let t0 = std::time::Instant::now();
    let left = || limit - t0.elapsed().as_secs_f64();
    let bad = |s: &[(usize, u32)]| -> Option<bool> {
        let set: HashSet<_> = s.iter().copied().collect();
        let mut c = Ctx::new(&m.caps);
        c.only = Some(set);
        let sec = &m.tpl.levels[0];
        c.declare(sec, &m.caps).ok()?;
        let rows = c.stmts(sec).ok()?;
        c.finalize(rows, Lin::konst(0.0), None).ok()?;
        if c.p.rows.iter().any(|r: &Row| r.e.is_const() && if r.eq { r.e.c.abs() > 1e-8 } else { r.e.c > 1e-8 }) { return Some(true); }
        quick(&c.p, left().clamp(0.05, 2.0)).ok().map(|r| r.0 == St::Infeasible)
    };
    let mut c = Ctx::new(&m.caps);
    let sec = &m.tpl.levels[0];
    c.declare(sec, &m.caps).ok()?;
    c.stmts(sec).ok()?;
    let mut all: Vec<(usize, u32)> = c.who.iter().map(|w| (w.0, w.1)).collect();
    all.dedup();
    if bad(&all) != Some(true) { return None; }
    // Buang potongan besar dulu, lalu makin kecil
    let mut size = all.len().div_ceil(2);
    loop {
        let mut k = 0;
        while k < all.len() {
            if left() < 0.0 { return if all.len() <= 30 { Some(named(m, &all)) } else { None }; }
            let e = (k + size).min(all.len());
            let rest: Vec<_> = all[..k].iter().chain(&all[e..]).copied().collect();
            if bad(&rest) == Some(true) { all = rest; } else { k = e; }
        }
        if size <= 1 { break; }
        size = size.min(all.len().max(1)).div_ceil(2);
    }
    Some(named(m, &all))
}

fn named(m: &Model, l: &[(usize, u32)]) -> Vec<String> {
    let (n, w) = (cons(&m.tpl.levels[0]), m.world());
    l.iter().map(|(a, i)| match w.cons.get(a) { Some(d) => format!("{}[{}]", n[a], tuple(&d.key(*i as usize))), None => n[a].clone() }).collect()
}

/// Tulis persamaan yang benar-benar dikirim ke solver, dengan nama dan label asli.
pub fn explain(m: &Model, only: Option<&str>, max: usize) -> R<String> {
    let c = built(m, |_| {})?;
    let w = m.world();
    let mut nm: HashMap<usize, String> = HashMap::new();
    for v in &m.tpl.levels[0].vars {
        let Some(V::A { r, c, d }) = c.env.get(&v.name) else { continue };
        for (i, e) in d.iter().enumerate() {
            let k: Option<&Arc<Dom>> = w.doms.get(&v.name);
            nm.insert(e.t[0].0, match k { Some(k) => format!("{}[{}]", v.name, tuple(&k.key(i))), None if r * c == 1 => v.name.clone(), None if *c == 1 => format!("{}[{}]", v.name, i), None => format!("{}[{}, {}]", v.name, i / c, i % c) });
        }
    }
    let side = |t: &[(usize, f64)]| {
        let mut s = String::new();
        for (j, (i, a)) in t.iter().enumerate() {
            if j == 12 { s += &format!(" + ... ({} suku)", t.len()); break; }
            s += if j == 0 { if *a < 0.0 { "-" } else { "" } } else if *a < 0.0 { " - " } else { " + " };
            if (a.abs() - 1.0).abs() > 1e-12 { s += &format!("{} ", a.abs()); }
            s += &nm.get(i).cloned().unwrap_or_else(|| format!("bantu{}", i));
        }
        if t.is_empty() { s += "0"; }
        s
    };
    let sec = &m.tpl.levels[0];
    let mut out = String::new();
    let sg = if sec.max { -1.0 } else { 1.0 };
    if only.is_none() { out += &format!("{} {}{}\n", if sec.max { "max" } else { "min" }, side(&c.p.obj.scale(sg).t), if c.p.quad.is_empty() { String::new() } else { format!(" + {} suku kuadrat", c.p.quad.len()) }); }
    let (names, mut n, mut skip) = (cons(sec), 0, 0);
    for ((line, i, _, s), r) in c.who.iter().zip(&c.p.rows) {
        let l = &names[line];
        if only.is_some_and(|o| o != l) { continue; }
        if n == max { skip += 1; continue; }
        n += 1;
        let tag = match w.cons.get(line) { Some(d) => format!("{}[{}]", l, tuple(&d.key(*i as usize))), None => l.clone() };
        let e = r.e.scale(*s);
        out += &format!("{}: {} {} {}\n", tag, side(&e.t), if r.eq { "==" } else if *s < 0.0 { ">=" } else { "<=" }, if e.c == 0.0 { 0.0 } else { -e.c });
    }
    if n == 0 { if let Some(o) = only { return Err(format!("kendala '{}' tidak ada", o)); } }
    if skip > 0 { out += &format!("... {} kendala lagi\n", skip); }
    Ok(out.trim_end().to_string())
}

/// `k` solusi terbaik yang berbeda pilihan binernya, urut dari yang terbaik.
pub fn pool(m: &Model, k: usize, limit: f64) -> R<Vec<Value>> {
    let mut c = built(m, |_| {})?;
    let sec = &m.tpl.levels[0];
    let bin: Vec<usize> = sec.vars.iter().filter(|v| v.int).flat_map(|v| match c.env.get(&v.name) { Some(V::A { d, .. }) => d.iter().map(|e| e.t[0].0).collect(), _ => vec![] }).filter(|i| c.p.lo[*i] >= 0.0 && c.p.hi[*i] <= 1.0).collect();
    if bin.is_empty() { return Err("pool(): model harus punya variabel biner".into()); }
    let (w, sgn, t0) = (m.world(), if sec.max { -1.0 } else { 1.0 }, std::time::Instant::now());
    let mut out = vec![];
    while out.len() < k {
        let left = limit - t0.elapsed().as_secs_f64();
        if left <= 0.0 { break; }
        let (st, x) = quick(&c.p, left)?;
        if x.is_empty() { break; }
        let mut f = vec![("status".to_string(), Value::Str(st.name().into())), ("obj".to_string(), Value::Scalar(sgn * c.p.eval_obj(&x)))];
        for (n, t) in super::bilevel::values(&c, sec, &x) { f.push((n.clone(), match w.doms.get(&n) { Some(d) => d.shape(&t.data, 0.0), None if t.data.len() == 1 => Value::Scalar(t.data[0]), None => Value::Tensor(t) })); }
        out.push(Value::Record(Arc::new(Record { fields: f, world: Some(w.clone()) })));
        // Kombinasi biner ini tidak boleh muncul lagi
        let ones = bin.iter().filter(|i| x[**i] > 0.5).count() as f64;
        c.p.rows.push(Row { e: Lin::from_terms(bin.iter().map(|i| (*i, if x[*i] > 0.5 { 1.0 } else { -1.0 })).collect(), 1.0 - ones), eq: false });
    }
    Ok(out)
}
