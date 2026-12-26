//! Mesin optimasi matematika (AML) yang tertanam di AXIRO di atas `axiro-solver`.
//!
//! Dipakai dari bahasa AXIRO lewat blok `model ... end` dan fungsi `solve(model)`.

pub mod advisor;
pub mod alur;
pub mod bilevel;
pub mod bnb;
pub mod dsl;
pub mod expr;
pub mod funs;
pub mod gabung;
pub mod index;
pub mod nlp;
mod paper;
pub mod program;
pub mod report;
pub mod sets;
pub mod trilevel;
pub mod units;

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use crate::bytecode::Value;
use crate::plugin::{AxiroLibrary, LibraryRegistry};
use crate::tensor::Tensor;
use bilevel::{fix, solve_level, Caps, Vals};
use bnb::{Opts, Sol};
use dsl::Template;
use expr::{Ctx, V, WORLD};
use sets::{cells, text, Cell, World};
use program::{St, INF};

/// Model yang datanya sudah terikat dengan nilai variabel AXIRO saat blok dieksekusi.
#[derive(Clone, Debug)]
pub struct Model { pub tpl: Arc<Template>, pub caps: Caps, /** Data luar sebelum diolah, urut menurut `tpl.captures` */ pub raw: Arc<Vec<Value>> }

/// Hasil `solve()`; medannya diakses dengan titik: `s.obj`, `s.status`, `s.x`, ...
#[derive(Clone, Debug)]
pub struct Record { pub fields: Vec<(String, Value)>, /** himpunan dan domain asal, untuk mengambil hasil menurut label */ pub world: Option<Arc<World>> }

impl Record {
    pub fn get(&self, k: &str) -> Result<Value, String> {
        if let Some((_, v)) = self.fields.iter().find(|f| f.0 == k) { return Ok(v.clone()); }
        let st = self.fields.iter().find(|f| f.0 == "status").map(|f| show(&f.1)).unwrap_or_default();
        Err(format!("hasil solve() tidak punya medan '{}' (status: {}, tersedia: {})", k, st,
            self.fields.iter().map(|f| f.0.as_str()).collect::<Vec<_>>().join(", ")))
    }
}

/// Teks ringkas untuk print().
pub fn show(v: &Value) -> String {
    match v {
        Value::Str(s) => s.clone(),
        Value::Scalar(x) => format!("{}", x),
        Value::Tensor(t) => {
            let row = |r: usize| (0..t.cols).map(|c| format!("{:.6}", t.data[r * t.cols + c])).collect::<Vec<_>>().join(", ");
            if t.cols == 1 { format!("[{}]", t.data.iter().map(|x| format!("{:.6}", x)).collect::<Vec<_>>().join(", ")) }
            else { format!("[{}]", (0..t.rows).map(|r| format!("[{}]", row(r))).collect::<Vec<_>>().join(", ")) }
        }
        Value::Record(r) => r.fields.iter().map(|(k, v)| format!("  {:<10} = {}", k, show(v))).collect::<Vec<_>>().join("\n"),
        Value::Model(m) => format!("<model {} ({} level)>", m.tpl.name, m.tpl.levels.len()),
        Value::Nd(x) => x.show(),
        Value::List(l) => format!("[{}]", l.iter().map(show).collect::<Vec<_>>().join(", ")),
        other => format!("{:?}", other),
    }
}

pub fn bind(tpl: &Arc<Template>, vals: Vec<Value>) -> Result<Value, String> {
    let raw = Arc::new(vals.clone());
    let mut caps = HashMap::new();
    let mut world = World::default();
    for (n, v) in tpl.captures.iter().zip(vals) {
        let t = match v {
            Value::Scalar(x) => Tensor::from_vec(1, 1, vec![x]),
            Value::Tensor(t) => t,
            Value::Nd(a) => { world.dims.insert(n.clone(), a.dims.clone()); Tensor::from_vec(a.data.len(), 1, a.data.clone().into()) }
            Value::Str(s) => { world.raw.insert(n.clone(), Arc::new(vec![vec![Cell::Text(text(&s))]])); continue; }
            v @ Value::List(_) => {
                let c = cells(&v).ok_or_else(|| format!("model {}: list '{}' harus berisi angka, teks, atau baris tabel yang sama panjang", tpl.name, n))?;
                let k = c.first().map(|r| r.len()).unwrap_or(1);
                let d: Option<Vec<f64>> = c.iter().flatten().map(|x| if let Cell::Num(v) = x { Some(*v) } else { None }).collect();
                match d { Some(d) => Tensor::from_vec(c.len(), k, d), None => { world.raw.insert(n.clone(), Arc::new(c)); continue; } }
            }
            _ => return Err(format!("model {}: '{}' harus angka, tensor, array, atau list", tpl.name, n)),
        };
        if let Some(i) = t.data.iter().position(|v| !v.is_finite()) { return Err(format!("model {}: '{}' memuat NaN/inf (elemen ke-{})", tpl.name, n, i)); }
        caps.insert(n.clone(), V::K(t));
    }
    caps.insert(WORLD.into(), V::W(Arc::new(world)));
    let mut c = Ctx::new(&caps);
    drop(caps);
    units::check(tpl)?;
    c.prepare(tpl)?;
    let mut caps = std::mem::take(&mut c.env);
    caps.insert(WORLD.into(), V::W(c.world().clone()));
    Ok(Value::Model(Arc::new(Model { tpl: tpl.clone(), caps, raw })))
}

impl Model {
    pub fn world(&self) -> Arc<World> { match self.caps.get(WORLD) { Some(V::W(w)) => w.clone(), _ => Default::default() } }
}

/// Pelanggaran kendala asli, dihitung ulang dari teks model dengan semua variabel konstan.
fn recheck(m: &Model, vals: &Vals) -> Result<f64, String> {
    let env = fix(&m.caps, vals);
    let mut c = Ctx::new(&env);
    let mut worst = 0.0f64;
    let levels = &m.tpl.levels;
    for s in levels.iter().rev() {
        for r in c.stmts(s)? { worst = worst.max(if r.eq { r.e.c.abs() } else { r.e.c }); }
        for v in &s.vars {
            let (_, _, lo, hi) = expr::decl_info(&mut Ctx::new(&m.caps), v)?;
            let t = &vals.iter().find(|x| x.0 == v.name).unwrap().1;
            for (i, x) in t.data.iter().enumerate() { if v.semi && x.abs() < 1e-6 { continue; } worst = worst.max(lo[i] - x).max(x - hi[i]); }
        }
    }
    Ok(worst)
}

/// Kendala lunak yang dilanggar pada solusi, berikut besarnya.
fn soft(c: &Ctx, x: &[f64], extra: &mut Vec<(String, Value)>) {
    if c.softs.is_empty() || x.is_empty() { return; }
    let l = c.softs.iter().filter(|s| x[s.1] > 1e-7).map(|s| Value::Str(format!("{} {:+.6}", s.0, s.2 * x[s.1]))).collect();
    extra.push(("soft".into(), Value::List(l)));
}

/// Titik awal dan pemanggil balik dari program pengguna.
#[derive(Default)]
pub struct Ext<'a> {
    pub start: Option<&'a Record>,
    /// Dipanggil untuk tiap calon solusi; mengembalikan kendala tambahan dalam bentuk teks, atau "stop"
    pub check: Option<&'a mut dyn FnMut(Record) -> Result<Vec<String>, String>>,
    /// Selisih relatif yang diminta; kosong = bawaan mesin
    pub gap: Option<f64>,
}

/// Titik awal per kolom; NaN bila tidak diketahui.
fn start_of(m: &Model, c: &Ctx, s: Option<&Record>) -> Result<Vec<f64>, String> {
    let w = m.world();
    let mut x = vec![f64::NAN; c.p.n()];
    for v in &m.tpl.levels[0].vars {
        let Some(V::A { d, .. }) = c.env.get(&v.name) else { continue };
        let val = match s.and_then(|s| s.fields.iter().find(|f| f.0 == v.name)) {
            Some((_, y)) => { let y = report::data(y)?; Some(match w.doms.get(&v.name) { Some(k) if y.len() == k.dims().iter().product::<usize>() => k.unshape(&y), _ => y }) }
            None => w.start.get(&v.name).cloned(),
        };
        let Some(val) = val else { continue };
        if val.len() != d.len() && val.len() != 1 { return Err(format!("titik awal '{}' berisi {} nilai, seharusnya {}", v.name, val.len(), d.len())); }
        for (i, e) in d.iter().enumerate() { x[e.t[0].0] = val[if val.len() == 1 { 0 } else { i }]; }
    }
    Ok(x)
}

/// Kendala tambahan dari teks, memakai nama variabel, himpunan, dan data model.
fn extra_rows(c: &Ctx, text: &str) -> Result<Vec<(Vec<(usize, f64)>, f64)>, String> {
    let bad = |e: String| format!("kendala dari callback \"{}\": {}", text, e);
    let t = dsl::parse_model("callback", &[(1, text.to_string()), (2, "var bantu_callback".into())]).map_err(bad)?;
    let mut q = Ctx::new(&c.env);
    q.p = c.p.clone();
    q.prepare(&t).map_err(bad)?;
    let n = q.p.n();
    let rows = q.stmts(&t.levels[0]).map_err(bad)?;
    if q.p.n() != n || !q.p.psd.is_empty() { return Err(bad("harus linear".into())); }
    let mut out = vec![];
    for r in rows { out.push((r.e.t.clone(), -r.e.c)); if r.eq { out.push((r.e.t.iter().map(|&(i, a)| (i, -a)).collect(), r.e.c)); } }
    Ok(out)
}

/// Model satu level: pilih mesin dari struktur masalah, atau pakai mesin yang diminta.
fn single(m: &Model, engine: &str, o: &Opts, extra: &mut Vec<(String, Value)>, ext: &mut Ext) -> Result<(Sol, Vals, &'static str), String> {
    let s0 = &m.tpl.levels[0];
    let mut c = Ctx::new(&m.caps);
    let clean = |e: String| e.replace(expr::NOT_KKT, "");
    c.declare(s0, &m.caps).map_err(clean)?;
    let rows = c.stmts(s0).map_err(clean)?;
    let obj = c.objective(s0).map_err(clean)?;
    c.finalize(rows, obj, None).map_err(clean)?;
    let start = start_of(m, &c, ext.start)?;
    let begun = start.iter().any(|v| v.is_finite());
    let sig = c.p.signature();
    // --- solver terpasang ---
    let curved = !c.p.nls.is_empty() || c.p.bilins.iter().any(|b| b.branch);
    let shown = |c: &Ctx, r: Sol, extra: &mut Vec<(String, Value)>, n: &'static str| { let v = if r.x.is_empty() { Vec::new() } else { bilevel::values(c, s0, &r.x) }; soft(c, &r.x, extra); (r, v, n) };
    if engine == "gabung" || (matches!(engine, "auto" | "best") && ext.check.is_none() && curved && outside_pays(&c.p)) {
        match gabung::pair(&c.p) {
            Some((a, b)) => {
                // Solver global yang terpasang mendapat separuh waktu bila pasangan ini belum tuntas
                let third = if engine == "gabung" { None } else { axiro_bridge::ranked(&c.p.external()).into_iter().find(|e| e.can.contains('G')) };
                let t0 = Instant::now();
                let r = gabung::solve(&c.p, &Opts { start: start.clone(), time_limit: if third.is_some() { 0.5 * o.time_limit } else { o.time_limit }, ..o.clone() }, (a.id, b.id));
                let left = o.time_limit - t0.elapsed().as_secs_f64();
                if let (Some(g), true) = (third, left > 1.0 && !matches!(r.as_ref().map(|r| r.st), Some(St::Optimal | St::Infeasible))) {
                    if let Ok((q, v, _)) = single(m, g.id, &Opts { time_limit: left, ..o.clone() }, extra, ext) {
                        let r = r.clone().unwrap_or(Sol { st: St::Failed, obj: INF, bound: -INF, x: vec![], nodes: 0 });
                        if q.st == St::Infeasible && r.x.is_empty() { return Ok((q, v, g.id)); }
                        let good = matches!(q.st, St::Optimal | St::Feasible | St::LocalOptimal) && !q.x.is_empty();
                        if good || !r.x.is_empty() {
                            // Kedua batas bawah sah untuk masalah yang sama, jadi yang terbesar dipakai
                            let bound = r.bound.max(if q.bound.is_nan() { -INF } else { q.bound });
                            let mut s = if good && q.obj < r.obj { q } else { r };
                            s.bound = bound.min(s.obj);
                            s.st = if s.obj - s.bound <= 1e-6f64.max(o.gap * s.obj.abs()) { St::Optimal } else { St::LocalOptimal };
                            extra.retain(|e| e.0 != "soft");
                            let n: &'static str = Box::leak(format!("{}+{}+{}", a.id, b.id, g.id).into_boxed_str());
                            return Ok(shown(&c, s, extra, n));
                        }
                    }
                    // Waktu sudah habis tanpa solusi: laporkan apa adanya, jangan melampaui batas pengguna
                    if t0.elapsed().as_secs_f64() > 0.9 * o.time_limit && r.as_ref().is_none_or(|r| r.st == St::Failed) { return Ok((Sol { st: St::Failed, obj: INF, bound: f64::NAN, x: vec![], nodes: 0 }, Vec::new(), g.id)); }
                    if let Some(r) = r.filter(|r| r.st != St::Failed) { return Ok(shown(&c, r, extra, Box::leak(format!("{}+{}", a.id, b.id).into_boxed_str()))); }
                } else if let Some(r) = r { if engine == "gabung" || r.st != St::Failed { let n: &'static str = Box::leak(format!("{}+{}", a.id, b.id).into_boxed_str()); return Ok(shown(&c, r, extra, n)); } }
                if engine == "gabung" { return Err("mesin 'gabung' tidak cocok untuk model ini (kendala matriks atau pasangan tak berbatas); pakai \"auto\"".into()); }
            }
            None if engine == "gabung" => return Err("mesin 'gabung' butuh satu solver MILP dan satu solver NLP; jalankan install_solver(\"highs\", \"ipopt\")".into()),
            None => extra.push(("note".into(), Value::Str("Model ini besar. Pasang solver: install_solver(\"highs\", \"ipopt\")".into()))),
        }
    }
    if engine == "auto" && ext.check.is_none() && !begun && !curved && c.p.psd.is_empty() && outside_pays(&c.p) {
        let em = c.p.external();
        match axiro_bridge::ranked(&em).into_iter().find(|e| e.score >= gabung::STRONG || c.p.quad.len() + c.p.socs.len() > 0) {
            // Gagal di solver luar bukan akhir: mesin AXIRO melanjutkan di bawah
            Some(e) => if let Ok(r) = single(m, e.id, o, extra, ext) { if matches!(r.0.st, St::Optimal | St::Feasible | St::Infeasible | St::Unbounded) { return Ok(r); } },
            None => extra.push(("note".into(), Value::Str("Model ini besar. Pasang solver: install_solver(\"highs\")".into()))),
        }
    }
    if engine == "best" || axiro_bridge::catalog::find(engine).is_some() {
        if !c.p.psd.is_empty() { if engine == "best" { return single(m, "auto", o, extra, ext); } return Err(format!("solver luar '{}' belum bisa menerima kendala matriks (<<, >>); pakai \"auto\"", engine)); }
        let mut em = c.p.external();
        if begun { em.x0 = start.iter().map(|v| if v.is_finite() { *v } else { 0.0 }).collect(); em.x0.resize(em.lo.len(), 0.0); }
        // "best": solver luar terpasang dengan peringkat tertinggi; tanpa solver luar, mesin AXIRO
        let id = if engine == "best" { axiro_bridge::ranked(&em).first().map(|e| e.id) } else { axiro_bridge::catalog::find(engine).map(|e| e.id) };
        let Some(id) = id else { return single(m, "auto", o, extra, ext) };
        use axiro_bridge::Status as B;
        let r = axiro_bridge::solve_gap(id, &em, o.time_limit, Some(o.gap))?;
        let mut st = match r.status { B::Optimal => St::Optimal, B::Feasible => St::Feasible, B::Infeasible => St::Infeasible, B::Unbounded => St::Unbounded, B::Failed => St::Failed };
        let mut x = r.x;
        x.truncate(c.p.n());
        for (i, v) in x.iter_mut().enumerate() { if c.p.int[i] && (*v - v.round()).abs() < 1e-5 { *v = v.round(); } }
        if x.is_empty() { return Ok((Sol { st, obj: INF, bound: r.bound.map_or(f64::NAN, |b| b + c.p.obj.c), x, nodes: 0 }, Vec::new(), id)); }
        // Jawaban solver luar tidak dipercaya begitu saja: hitung ulang kendala dan nilai tujuannya
        if c.p.violation(&x) > 1e-5 { st = St::Inaccurate; }
        else if st == St::Optimal && (!em.convex && !axiro_bridge::catalog::find(id).unwrap().can.contains('G')) { st = St::LocalOptimal; }
        let obj = c.p.eval_obj(&x);
        let bound = r.bound.map_or(f64::NAN, |b| (b + c.p.obj.c).min(obj));
        return Ok(shown(&c, Sol { st, obj, bound, x, nodes: 0 }, extra, id));
    }
    let pick = if engine == "auto" { sig.route().0 } else { engine };
    let conic = |c: &Ctx, extra: &mut Vec<(String, Value)>| -> Result<(Sol, Vals, &'static str), String> {
        let r = bnb::solve(&c.p, &[], &Opts { start: start.clone(), ..o.clone() })?;
        let v = if r.x.is_empty() { Vec::new() } else { bilevel::values(c, s0, &r.x) };
        soft(c, &r.x, extra);
        if let (Some(v), false) = (c.margin, r.x.is_empty()) { extra.push(("margin".into(), scalar(r.x[v]))); }
        let n = if !c.p.nls.is_empty() { "axiro-nlp" } else if !c.p.psd.is_empty() { "axiro-sdp" } else if c.p.is_discrete() { "axiro-bnb" } else { "axiro-ipm" };
        Ok((r, v, n))
    };
    // Pasangan "salah satunya nol" yang terbatas dikerjakan branch-and-cut; selain itu mesin kerucut
    if ext.check.is_some() && (c.p.milp().is_none() || !matches!(engine, "auto" | "bnc")) { return Err(format!("solve_with() hanya untuk model linear dan bilangan bulat dengan mesin AXIRO; model ini {}", sig.class())); }
    let paired = !c.p.pairs.is_empty() || ext.check.is_some();
    let (lp, pick) = match c.p.milp() { Some(q) if paired && matches!(engine, "auto" | "bnc") => (Some(q), "bnc"), _ => (c.p.linear(), pick) };
    let Some(lp) = lp else {
        if engine != "auto" && engine != "ipm" { return Err(format!("engine '{}' hanya untuk model linear; model ini {}. Pakai \"auto\"", engine, sig.class())); }
        if engine == "ipm" && c.p.is_discrete() { return Err("engine 'ipm' hanya untuk model cembung tanpa variabel bulat; pakai \"auto\"".into()); }
        return conic(&c, extra);
    };
    let Some(e) = axiro_solver::engine(pick) else { return conic(&c, extra) };
    let r = if pick == "bnc" {
        use axiro_solver::bnc::{self, Hook, Reply};
        let mut fail: Option<String> = None;
        let mut calls = 0usize;
        let mut added = 0usize;
        let mut ask = |x: &[f64], obj: f64, lb: f64, nodes: usize| -> Reply {
            let Some(f) = ext.check.as_deref_mut() else { return Reply::default() };
            calls += 1;
            let sg = if s0.max { -1.0 } else { 1.0 };
            let w = m.world();
            let mut rec = vec![("status".to_string(), Value::Str("candidate".into())), ("obj".into(), scalar(sg * (obj + c.p.obj.c))), ("bound".into(), scalar(sg * (lb + c.p.obj.c))), ("nodes".into(), scalar(nodes as f64))];
            for (n, t) in bilevel::values(&c, s0, x) { rec.push((n.clone(), match w.doms.get(&n) { Some(d) => d.shape(&t.data, 0.0), None if t.data.len() == 1 => scalar(t.data[0]), None => Value::Tensor(t) })); }
            let mut out = Reply::default();
            match f(Record { fields: rec, world: Some(w) }) {
                Ok(l) => for t in l { if t.trim() == "stop" { out.stop = true; } else { match extra_rows(&c, &t) { Ok(r) => { added += r.len(); out.cuts.extend(r); } Err(e) => { fail = Some(e); out.stop = true; } } } },
                Err(e) => { fail = Some(e); out.stop = true; }
            }
            out
        };
        let has = true;
        let mut hook = Hook { start: if begun { start.clone() } else { vec![] }, lazy: if has { Some(&mut ask) } else { None } };
        let r = bnc::solve_with(&lp, &bnc::Opts { time_limit: o.time_limit, rel_gap: o.rel_gap, ..Default::default() }, &mut hook);
        drop(hook);
        if let Some(e) = fail { return Err(e); }
        if calls > 0 { extra.push(("callbacks".into(), scalar(calls as f64))); extra.push(("lazy".into(), scalar(added as f64))); }
        r
    } else { e.solve(&lp, o.time_limit)? };
    use axiro_solver::Status as S;
    if engine == "auto" && matches!(r.status, S::Numerical | S::IterLimit) { return conic(&c, extra); }
    let st = match r.status {
        S::Optimal => St::Optimal,
        S::Infeasible => St::Infeasible,
        S::Unbounded => St::Unbounded,
        S::Feasible => St::Feasible,
        S::Inaccurate | S::IterLimit | S::TimeLimit if !r.x.is_empty() && c.p.violation(&r.x) <= 1e-6 => St::Feasible,
        _ => St::Failed,
    };
    let usable = matches!(st, St::Optimal | St::Feasible);
    let mut x = if usable { r.x } else { Vec::new() };
    x.truncate(c.p.n());
    soft(&c, &x, extra);
    extra.push(("solver_iters".into(), scalar(r.iters as f64)));
    if r.cuts > 0 { extra.push(("cuts".into(), scalar(r.cuts as f64))); }
    let v = if x.is_empty() { Vec::new() } else { bilevel::values(&c, s0, &x) };
    // Metode orde pertama dan simplex yang berhenti dini tidak memberi batas yang sah
    let bound = if pick == "bnc" { r.bound + c.p.obj.c } else if st == St::Optimal { r.obj + c.p.obj.c } else { f64::NAN };
    Ok((Sol { st, obj: r.obj + c.p.obj.c, bound, x, nodes: r.nodes }, v, r.engine))
}

fn scalar(v: f64) -> Value { Value::Scalar(v) }

/// Model yang cukup besar sehingga menjalankan solver luar (sekitar 10 ms per panggilan) lebih cepat.
fn outside_pays(p: &program::Program) -> bool {
    let ints = p.int.iter().filter(|b| **b).count() + p.pairs.len();
    let curved = p.nls.len() + p.bilins.iter().filter(|b| b.branch).count();
    p.n() + p.rows.len() > 400 || ints > 25 || curved > 12
}

pub fn solve_model(m: &Model, engine: &str, time_limit: f64) -> Result<Record, String> { solve_ext(m, engine, time_limit, &mut Ext::default()) }

pub fn solve_ext(m: &Model, engine: &str, time_limit: f64, ext: &mut Ext) -> Result<Record, String> {
    if m.tpl.levels.len() > 1 && (ext.start.is_some() || ext.check.is_some()) { return Err("titik awal dan callback hanya untuk model satu level".into()); }
    let t0 = Instant::now();
    let mut o = Opts { time_limit, ..Default::default() };
    if let Some(g) = ext.gap { o.gap = g; o.rel_gap = g; }
    let lv = &m.tpl.levels;
    let mut extra: Vec<(String, Value)> = Vec::new();
    let known: &[&str] = match lv.len() { 1 => &["auto", "simplex", "ipm", "pdhg", "bnc", "exact", "gabung"], 2 => &["auto", "exact", "implicit"], _ => &["auto", "exact"] };
    let outside = lv.len() == 1 && (engine == "best" || axiro_bridge::catalog::find(engine).is_some());
    if !known.contains(&engine) && !outside { return Err(if lv.len() > 1 && axiro_bridge::catalog::find(engine).is_some() { format!("solver luar '{}' hanya untuk model satu level; model {} level memakai mesin AXIRO", engine, lv.len()) } else { format!("engine '{}' tidak tersedia untuk model {} level (pilihan: {})", engine, lv.len(), if lv.len() == 1 { format!("{}, best, atau solver luar: {}", known.join(", "), axiro_bridge::catalog::ALL.iter().map(|e| e.id).collect::<Vec<_>>().join(", ")) } else { known.join(", ") }) }); }

    let (mut sol, vals, name): (Sol, Vals, &str) = match lv.len() {
        1 if engine != "exact" => single(m, engine, &o, &mut extra, ext)?,
        1 => {
            let (s, v) = solve_level(&lv[0], &m.caps, &o).map_err(|e| e.replace(expr::NOT_KKT, ""))?;
            let n = if s.nodes > 1 { "axiro-bnb" } else { "axiro-ipm" };
            (s, v, n)
        }
        2 => bilevel::solve(&lv[0], &lv[1], &m.caps, &o, engine)?,
        _ => {
            let t = trilevel::solve(&lv[0], &lv[1], &lv[2], &m.caps, &o)?;
            extra.push(("worst_case".into(), scalar(t.worst)));
            extra.push(("iters".into(), scalar(t.iters as f64)));
            if !t.hist.is_empty() {
                let h = t.hist.iter().flat_map(|&(a, b)| [a, b]).collect();
                extra.push(("history".into(), Value::Tensor(Tensor::from_vec(t.hist.len(), 2, h))));
            }
            (t.sol, t.vals, "trilevel-ccg")
        }
    };

    // Model tanpa tujuan dengan << atau >>: kelonggaran nol berarti tidak ada solusi yang tegas
    let mut vals = vals;
    if let Some(p) = extra.iter().position(|e| e.0 == "margin") { if let Value::Scalar(v) = extra[p].1 { if v < 1e-6 { sol.st = St::Infeasible; vals.clear(); } sol.obj = 0.0; sol.bound = f64::NAN; } }

    // --- Verifikasi independen ---
    if !vals.is_empty() {
        let viol = recheck(m, &vals)?;
        let mut bad = viol > 1e-4;
        extra.push(("viol".into(), scalar(viol.max(0.0))));
        if lv.len() == 2 {
            let up: Vals = vals.iter().filter(|v| lv[0].vars.iter().any(|d| d.name == v.0)).cloned().collect();
            let env = fix(&m.caps, &vals);
            let mut c = Ctx::new(&env);
            c.stmts(&lv[1])?;
            let f = c.objective(&lv[1])?.c;
            let (best, _) = solve_level(&lv[1], &fix(&m.caps, &up), &o)?;
            let sgn = if lv[1].max { -1.0 } else { 1.0 };
            extra.push(("lower_obj".into(), scalar(sgn * f)));
            if best.st == St::Optimal {
                extra.push(("lower_gap".into(), scalar((f - best.obj).max(0.0))));
                bad |= f - best.obj > 1e-4 * (1.0 + best.obj.abs());
            } else { bad = true; }
        }
        if bad && matches!(sol.st, St::Optimal | St::LocalOptimal) { sol.st = St::Inaccurate; }
    }

    let world = m.world();
    let sgn = if lv[0].max { -1.0 } else { 1.0 };
    let mut f: Vec<(String, Value)> = vec![("status".into(), Value::Str(sol.st.name().into()))];
    if !vals.is_empty() {
        f.push(("obj".into(), scalar(sgn * sol.obj)));
        if !sol.bound.is_nan() {
            f.push(("bound".into(), scalar(sgn * sol.bound)));
            f.push(("gap".into(), scalar(((sol.obj - sol.bound) / (1e-9 + sol.obj.abs().max(1.0))).max(0.0))));
        }
        for (n, t) in vals {
            let v = match world.doms.get(&n) { Some(d) => d.shape(&t.data, 0.0), None if t.data.len() == 1 => scalar(t.data[0]), None => Value::Tensor(t) };
            f.push((n, v));
        }
    }
    f.extend(extra);
    // Tidak layak: sebutkan kendala yang saling bertentangan, supaya pengguna tahu yang harus dilonggarkan
    if sol.st == St::Infeasible {
        if let Some(c) = advisor::conflict(m, 5.0).filter(|c| !c.is_empty()) {
            f.push(("conflict".into(), Value::List(c.into_iter().map(Value::Str).collect())));
        }
    }
    f.push(("engine".into(), Value::Str(name.into())));
    f.push(("nodes".into(), scalar(sol.nodes as f64)));
    f.push(("time_ms".into(), scalar((t0.elapsed().as_secs_f64() * 1e6).round() / 1e3)));
    Ok(Record { fields: f, world: Some(world) })
}

pub struct AxiroEngineLib;

fn tensor(a: &[Value], i: usize, f: &str) -> Result<Tensor, String> {
    match a.get(i) {
        Some(Value::Tensor(t)) => Ok(t.clone()),
        Some(Value::Scalar(v)) => Ok(Tensor::from_vec(1, 1, vec![*v])),
        _ => Err(format!("{}: argumen {} harus Tensor", f, i + 1)),
    }
}
fn index(a: &[Value], i: usize, f: &str) -> Result<usize, String> {
    match a.get(i) {
        Some(Value::Scalar(v)) if *v >= 0.0 && v.fract() == 0.0 => Ok(*v as usize),
        _ => Err(format!("{}: argumen {} harus bilangan bulat >= 0", f, i + 1)),
    }
}

impl AxiroLibrary for AxiroEngineLib {
    fn name(&self) -> &'static str { "axiro-engine" }
    fn register(&self, r: &mut LibraryRegistry) {
        r.register_fn("solve", |a| {
            let Some(Value::Model(m)) = a.first() else { return Err("solve(model [, engine] [, batas_detik] [, titik_awal]): argumen pertama harus hasil blok 'model'".into()) };
            let engine = match a.get(1) { None => "auto", Some(Value::Str(s)) => s.as_str(), _ => return Err("solve: engine harus string".into()) };
            let tl = match a.get(2) { None => 60.0, Some(Value::Scalar(v)) if *v > 0.0 => *v, _ => return Err("solve: batas waktu harus angka > 0".into()) };
            // Sesudah batas waktu: titik awal (hasil solve) dan/atau selisih relatif yang diminta, mis. 1e-5
            let (mut start, mut gap) = (None, None);
            for v in a.iter().skip(3) { match v { Value::Record(r) => start = Some(&**r), Value::Scalar(g) if *g > 0.0 && *g < 1.0 => gap = Some(*g), _ => return Err("solve: sesudah batas waktu, isi dengan hasil solve() sebelumnya (titik awal) atau gap relatif antara 0 dan 1, mis. 1e-5".into()) } }
            Ok(Value::Record(Arc::new(solve_ext(m, engine, tl, &mut Ext { start, check: None, gap })?)))
        });
        r.register_fn("axiro_engine_info", |_| Ok(Value::Str(
            "AXIRO Engine 1.0.1 (MIT, Rust, tanpa solver luar) | LP: simplex / ipm / pdhg | QP, SOCP: ipm | MILP: branch-and-cut | MIQP, relu: B&B tanpa Big-M | Bilinear: McCormick spasial | Bi-level: KKT-B&B / implisit | Tri-level: C&CG".into())));
        r.register_fn("scenarios", alur::scenarios);
        r.register_fn("save_results", alur::save);
        r.register_fn("install_solver", |a| {
            if a.is_empty() { return Err("install_solver(\"highs\", \"ipopt\", \"scip\")".into()); }
            let mut t = vec![];
            for v in a {
                let Value::Str(s) = v else { return Err("install_solver: nama solver harus teks".into()) };
                if s.eq_ignore_ascii_case(axiro_physics::ID) { t.push(format!("{s}: {}", axiro_physics::install()?)); continue; }
                let has = axiro_bridge::catalog::find(s).is_some_and(|e| axiro_bridge::locate(e, &axiro_bridge::Config::load()).is_some());
                t.push(format!("{}: {}", s, if has { "sudah terpasang".to_string() } else { axiro_bridge::install::install(s)? }));
            }
            Ok(Value::Str(t.join("\n")))
        });
        r.register_fn("solvers", |_| {
            let mut t = String::from("Mesin AXIRO (selalu tersedia): auto, simplex, ipm, pdhg, bnc, exact\nGabungan solver terpasang (MILP + NLP) untuk MINLP: gabung\nSolver luar:");
            for f in axiro_bridge::scan() { t += &format!("\n  {:<9} {:<17} {:<34} {}", f.entry.id, f.entry.name, f.entry.license, match &f.path { Some(p) => format!("terpasang: {}", p), None if !f.callable => format!("hanya tautan: {}", f.entry.url), None => format!("belum ada, unduh: {}", f.entry.url) }); }
            Ok(Value::Str(t))
        });
        // --- hasil menurut label, harga bayangan, dan pemeriksaan model ---
        fn rec<'a>(a: &'a [Value], i: usize, f: &str) -> Result<&'a Record, String> { match a.get(i) { Some(Value::Record(r)) => Ok(r), _ => Err(format!("{}: argumen {} harus hasil solve()", f, i + 1)) } }
        fn mdl<'a>(a: &'a [Value], f: &str) -> Result<&'a Model, String> { match a.first() { Some(Value::Model(m)) => Ok(m), _ => Err(format!("{}: argumen pertama harus nama blok model", f)) } }
        fn txt<'a>(a: &'a [Value], i: usize, f: &str) -> Result<&'a str, String> { match a.get(i) { Some(Value::Str(s)) => Ok(s), _ => Err(format!("{}: argumen {} harus nama dalam tanda kutip", f, i + 1)) } }
        r.register_fn("look", |a| Ok(scalar(report::look(rec(a, 0, "look")?, txt(a, 1, "look")?, &a[2..])?)));
        r.register_fn("table", |a| report::table(rec(a, 0, "table")?, txt(a, 1, "table")?, matches!(a.get(2), Some(Value::Str(s)) if s == "all")));
        r.register_fn("members", |a| { let w = match a.first() { Some(Value::Model(m)) => m.world(), Some(Value::Record(r)) => r.world.clone().unwrap_or_default(), _ => return Err("members(Model, \"G\")".into()) }; report::members(&w, txt(a, 1, "members")?) });
        r.register_fn("duals", |a| Ok(Value::Record(Arc::new(report::duals(mdl(a, "duals")?, rec(a, 1, "duals")?)?))));
        r.register_fn("slacks", |a| Ok(Value::Record(Arc::new(report::slacks(mdl(a, "slacks")?, rec(a, 1, "slacks")?)?))));
        r.register_fn("repair", |a| Ok(Value::Record(Arc::new(report::repair(mdl(a, "repair")?, if let Some(Value::Scalar(t)) = a.get(1) { *t } else { 60.0 })?))));
        r.register_fn("pool", |a| { let k = match a.get(1) { Some(Value::Scalar(k)) if *k >= 1.0 => *k as usize, _ => return Err("pool(Model, jumlah [, batas_detik])".into()) }; Ok(Value::List(report::pool(mdl(a, "pool")?, k, if let Some(Value::Scalar(t)) = a.get(2) { *t } else { 60.0 })?.into())) });
        r.register_fn("explain", |a| Ok(Value::Str(report::explain(mdl(a, "explain")?, match a.get(1) { Some(Value::Str(s)) => Some(s), _ => None }, a.iter().find_map(|v| if let Value::Scalar(n) = v { Some(*n as usize) } else { None }).unwrap_or(100))?)));
        r.register_fn("analyze", |a| {
            let Some(Value::Model(m)) = a.first() else { return Err("analyze(model): argumen harus hasil blok 'model'".into()) };
            Ok(Value::Record(Arc::new(advisor::analyze(m)?.record())))
        });
        r.register_fn("get", |a| {
            let t = tensor(a, 0, "get")?;
            let i = index(a, 1, "get")?;
            let k = if a.len() > 2 { let c = index(a, 2, "get")?; if c >= t.cols { return Err("get: kolom di luar ukuran".into()); } i * t.cols + c } else { i };
            t.data.get(k).map(|v| scalar(*v)).ok_or_else(|| format!("get: indeks di luar ukuran {}x{}", t.rows, t.cols))
        });
        r.register_fn("rows", |a| Ok(scalar(tensor(a, 0, "rows")?.rows as f64)));
        r.register_fn("cols", |a| Ok(scalar(tensor(a, 0, "cols")?.cols as f64)));
        r.register_fn("transpose", |a| Ok(Value::Tensor(tensor(a, 0, "transpose")?.transpose())));
        r.register_fn("fill", |a| {
            let (n, m) = (index(a, 0, "fill")?, index(a, 1, "fill")?);
            let Some(Value::Scalar(v)) = a.get(2) else { return Err("fill(baris, kolom, nilai)".into()) };
            Ok(Value::Tensor(Tensor::from_vec(n, m, vec![*v; n * m])))
        });
        r.register_fn("randn_seed", |a| {
            let (n, m, s) = (index(a, 0, "randn_seed")?, index(a, 1, "randn_seed")?, index(a, 2, "randn_seed")?);
            Ok(Value::Tensor(Tensor::randn(n, m, s as u64)))
        });
        r.register_fn("slice_rows", |a| {
            let t = tensor(a, 0, "slice_rows")?;
            let (i, j) = (index(a, 1, "slice_rows")?, index(a, 2, "slice_rows")?);
            if i >= j || j > t.rows { return Err(format!("slice_rows(X, awal, akhir): rentang {}..{} di luar {} baris", i, j, t.rows)); }
            Ok(Value::Tensor(Tensor::from_vec(j - i, t.cols, t.data[i * t.cols..j * t.cols].to_vec())))
        });
        r.register_fn("hcat", |a| {
            let mut x = tensor(a, 0, "hcat")?;
            for k in 1..a.len().max(2) {
                let y = tensor(a, k, "hcat")?;
                if x.rows != y.rows { return Err("hcat: jumlah baris harus sama".into()); }
                let mut d = Vec::with_capacity(x.data.len() + y.data.len());
                for i in 0..x.rows { d.extend(&x.data[i * x.cols..(i + 1) * x.cols]); d.extend(&y.data[i * y.cols..(i + 1) * y.cols]); }
                x = Tensor::from_vec(x.rows, x.cols + y.cols, d);
            }
            Ok(Value::Tensor(x))
        });
    }
}

#[cfg(test)]
mod tests;
