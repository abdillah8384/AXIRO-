//! Penasihat model: tanda tangan masalah, mesin yang dipilih, dan peringatan pemodelan.
//! Seluruhnya deterministik; tidak ada bagian yang diputuskan oleh LLM.

use super::expr::{Ctx, NOT_KKT};
use super::program::{Program, INF};
use super::{Model, Record};
use crate::bytecode::Value;
use axiro_solver::route::Signature;

#[derive(Clone, Debug)]
pub struct Advice { pub name: String, pub sig: Signature, pub engine: &'static str, pub reason: String, pub warnings: Vec<String> }

impl Advice {
    pub fn record(&self) -> Record {
        let n = |v: usize| Value::Scalar(v as f64);
        let mut f: Vec<(String, Value)> = vec![
            ("class".into(), Value::Str(self.sig.class().into())), ("levels".into(), n(self.sig.levels)), ("vars".into(), n(self.sig.n)),
            ("integers".into(), n(self.sig.n_int)), ("cons".into(), n(self.sig.m)), ("nnz".into(), n(self.sig.nnz)),
            ("sparsity".into(), Value::Scalar((self.sig.sparsity() * 1e4).round() / 1e4)), ("engine".into(), Value::Str(self.engine.into())), ("reason".into(), Value::Str(self.reason.clone())),
        ];
        f.push(("warnings".into(), Value::Str(if self.warnings.is_empty() { "-".into() } else { self.warnings.join(" | ") })));
        Record { fields: f, world: None }
    }
}

/// Bangun bentuk standar satu level dengan level lain dianggap tetap pada nilai layak di kotaknya.
fn build(m: &Model) -> Result<(Program, usize), String> {
    let lv = &m.tpl.levels;
    let mut c = Ctx::new(&m.caps);
    for s in lv { c.declare(s, &m.caps)?; }
    let mut rows = vec![];
    for s in lv { rows.extend(c.stmts(s)?); }
    let user = c.p.n();
    let last = lv.last().unwrap();
    let mut obj = if lv[0].obj.is_some() { c.objective(&lv[0])? } else { Default::default() };
    if lv.len() > 1 { let e = c.objective(last)?; obj = obj.axpy(1.0, &e); }
    c.finalize(rows, obj, None)?;
    Ok((c.p, user))
}

pub fn analyze(m: &Model) -> Result<Advice, String> {
    let lv = m.tpl.levels.len();
    let mut warnings = vec![];
    let (p, _) = match build(m) {
        Ok(v) => v,
        Err(e) if lv > 1 && e.contains(NOT_KKT) => {
            let mut c = Ctx::new(&m.caps);
            for s in &m.tpl.levels { c.declare(s, &m.caps)?; }
            let n = c.p.n();
            let sig = Signature { levels: lv, n, ..Default::default() };
            let (engine, reason) = sig.route();
            return Ok(Advice { name: m.tpl.name.clone(), sig, engine, reason, warnings });
        }
        Err(e) => return Err(e.replace(NOT_KKT, "")),
    };
    let mut sig = p.signature();
    sig.levels = lv;
    let (engine, reason) = sig.route();

    // --- Big-M: biner berkoefisien jauh lebih besar daripada koefisien lain di barisnya ---
    let is_bin = |i: usize| p.int[i] && p.lo[i] >= 0.0 && p.hi[i] <= 1.0;
    let mut bigm = 0.0f64;
    let mut loose = 0;
    let mut hint = 0.0f64;
    for r in &p.rows {
        for &(i, a) in &r.e.t {
            if !is_bin(i) || r.eq { continue; }
            let others = r.e.t.iter().filter(|v| v.0 != i).map(|v| v.1.abs()).fold(0.0, f64::max);
            if others == 0.0 || a.abs() < 1e3 * others { continue; }
            bigm = bigm.max(a.abs());
            // M terkecil yang masih sah menurut batas variabel lain
            let mut rest = r.e.clone();
            rest.t.retain(|v| v.0 != i);
            let h = rest.range(&p.lo, &p.hi).1;
            if h.is_finite() && h.max(0.0) < 0.5 * a.abs() { loose += 1; hint = hint.max(h.max(0.0)); }
        }
    }
    if loose > 0 { warnings.push(format!("Big-M terlalu longgar: ada koefisien {:.3e} pada variabel biner, padahal batas variabel hanya membutuhkan sekitar {:.4}. Kecilkan M agar relaksasi lebih kuat.", bigm, hint)); }
    else if bigm >= 1e5 { warnings.push(format!("Ada koefisien {:.3e} pada variabel biner (Big-M). Beri batas atas pada variabel kontinu di baris yang sama agar M yang lebih kecil dapat dihitung.", bigm)); }

    if sig.cmin > 0.0 && sig.cmax / sig.cmin > 1e7 { warnings.push(format!("Skala buruk: koefisien kendala terentang dari {:.1e} sampai {:.1e}. Ganti satuan, misalnya kW menjadi MW.", sig.cmin, sig.cmax)); }

    // --- Tak terbatas: variabel yang memperbaiki tujuan tanpa batas dan tanpa kendala ---
    if lv == 1 {
        let mut used = vec![false; p.n()];
        for r in &p.rows { for t in &r.e.t { used[t.0] = true; } }
        for s in &p.socs { for t in s.e.t.iter().chain(&s.t.t) { used[t.0] = true; } }
        for q in &p.pairs { for t in q.p.t.iter().chain(&q.q.t) { used[t.0] = true; } }
        for q in &p.quad { for t in &q.1.t { used[t.0] = true; } }
        if p.obj.t.iter().any(|&(i, a)| !used[i] && ((a > 0.0 && p.lo[i] == -INF) || (a < 0.0 && p.hi[i] == INF))) {
            warnings.push("Tujuan pasti tak terbatas: ada variabel tanpa batas yang tidak muncul di kendala mana pun.".into());
        }
    }
    // --- Tak layak: satu baris saja sudah bertentangan dengan batas variabel ---
    for r in &p.rows {
        let (l, h) = r.e.range(&p.lo, &p.hi);
        let t = 1e-9 * (1.0 + r.e.c.abs());
        if l > t || (r.eq && h < -t) { warnings.push("Pasti tidak layak: ada kendala yang tidak mungkin dipenuhi pada batas variabel yang diberikan.".into()); break; }
    }
    if p.int.iter().enumerate().any(|(i, b)| *b && !(p.lo[i].is_finite() && p.hi[i].is_finite())) { warnings.push("Ada variabel bulat tanpa batas hingga; pohon pencarian bisa sangat besar. Tambahkan 'in bawah..atas'.".into()); }
    let w = m.world();
    for s in &m.tpl.levels { for c in &s.stmts { if let super::dsl::Stmt::Con { label, line, .. } = c { if w.cons.get(line).is_some_and(|d| d.n == 0) { warnings.push(format!("Kendala '{}' (baris {}) tidak punya anggota: himpunannya kosong atau syaratnya tidak pernah terpenuhi.", label, line)); } } } }
    Ok(Advice { name: m.tpl.name.clone(), sig, engine, reason, warnings })
}

pub use super::report::conflict;
