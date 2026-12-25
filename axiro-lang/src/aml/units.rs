//! Pemeriksaan satuan fisik di blok model: `var P[G] in 0..100 unit "MW"`.
//!
//! Yang tidak diberi satuan dianggap tidak diketahui dan tidak pernah menimbulkan galat; angka yang
//! ditulis langsung dianggap tanpa satuan bila dikalikan, dan mengikuti pasangannya bila dijumlahkan.

use std::collections::{BTreeMap, HashMap};

use super::dsl::{Ast, Prep, Stmt, Template};

/// Faktor terhadap satuan dasar dan pangkat tiap dimensi.
#[derive(Clone, Debug, PartialEq)]
pub struct Unit { k: f64, d: BTreeMap<String, f64>, text: String }
#[derive(Clone, Debug)]
enum U { Free, Num, Is(Unit) }

fn base(n: &str) -> Option<(f64, Vec<(&'static str, f64)>)> {
    let w = |k: f64| (k, vec![("kg", 1.0), ("m", 2.0), ("s", -3.0)]);
    let j = |k: f64| (k, vec![("kg", 1.0), ("m", 2.0), ("s", -2.0)]);
    Some(match n {
        "1" | "pu" | "p.u." | "rad" | "-" => (1.0, vec![]), "%" => (0.01, vec![]), "deg" => (std::f64::consts::PI / 180.0, vec![]),
        "m" => (1.0, vec![("m", 1.0)]), "g" => (1e-3, vec![("kg", 1.0)]), "s" => (1.0, vec![("s", 1.0)]), "A" => (1.0, vec![("A", 1.0)]), "K" => (1.0, vec![("K", 1.0)]), "mol" => (1.0, vec![("mol", 1.0)]),
        "min" => (60.0, vec![("s", 1.0)]), "h" | "jam" => (3600.0, vec![("s", 1.0)]), "day" | "hari" => (86400.0, vec![("s", 1.0)]), "year" | "tahun" => (31_536_000.0, vec![("s", 1.0)]),
        "ton" => (1000.0, vec![("kg", 1.0)]), "L" => (1e-3, vec![("m", 3.0)]), "ha" => (1e4, vec![("m", 2.0)]),
        "W" => w(1.0), "VA" | "var" | "VAr" => w(1.0), "J" => j(1.0), "Wh" | "VAh" => j(3600.0), "cal" => j(4.184), "BTU" => j(1055.06), "MMBTU" => j(1.05506e9),
        "N" => (1.0, vec![("kg", 1.0), ("m", 1.0), ("s", -2.0)]), "Pa" => (1.0, vec![("kg", 1.0), ("m", -1.0), ("s", -2.0)]), "bar" => (1e5, vec![("kg", 1.0), ("m", -1.0), ("s", -2.0)]),
        "Hz" => (1.0, vec![("s", -1.0)]), "rpm" => (std::f64::consts::PI / 30.0, vec![("s", -1.0)]), "C" => (1.0, vec![("A", 1.0), ("s", 1.0)]), "Ah" => (3600.0, vec![("A", 1.0), ("s", 1.0)]),
        "V" => (1.0, vec![("kg", 1.0), ("m", 2.0), ("s", -3.0), ("A", -1.0)]), "ohm" => (1.0, vec![("kg", 1.0), ("m", 2.0), ("s", -3.0), ("A", -2.0)]), "S" => (1.0, vec![("kg", -1.0), ("m", -2.0), ("s", 3.0), ("A", 2.0)]),
        "F" => (1.0, vec![("kg", -1.0), ("m", -2.0), ("s", 4.0), ("A", 2.0)]), "H" => (1.0, vec![("kg", 1.0), ("m", 2.0), ("s", -2.0), ("A", -2.0)]), "T" => (1.0, vec![("kg", 1.0), ("s", -2.0), ("A", -1.0)]),
        _ => return None,
    })
}

pub fn parse(s: &str) -> Result<Unit, String> {
    let bad = |m: &str| format!("satuan \"{}\": {}", s, m);
    let (mut k, mut d) = (1.0, BTreeMap::new());
    let mut sg = 1.0;
    let mut cur = String::new();
    let mut put = |tok: &str, sg: f64| -> Result<(), String> {
        let (n, p) = match tok.split_once('^') { Some((n, p)) => (n.trim(), p.trim().parse::<f64>().map_err(|_| bad("pangkat harus angka"))?), None => (tok.trim(), 1.0) };
        if n.is_empty() { return Err(bad("nama satuan kosong")); }
        let p = p * sg;
        if let Ok(v) = n.parse::<f64>() { k *= v.powf(p); return Ok(()); }
        let hit = base(n).or_else(|| {
            let c = n.chars().next()?;
            let f = match c { 'G' => 1e9, 'M' => 1e6, 'k' => 1e3, 'c' => 1e-2, 'm' => 1e-3, 'u' | 'µ' => 1e-6, 'n' => 1e-9, 'T' => 1e12, _ => return None };
            let r = &n[c.len_utf8()..];
            if ["min", "h", "day", "year", "ton", "%", "pu", "1", "-", "jam", "hari", "tahun"].contains(&r) { return None; }
            base(r).map(|(k, d)| (k * f, d))
        });
        match hit { Some((f, v)) => { k *= f.powf(p); for (a, b) in v { *d.entry(a.to_string()).or_insert(0.0) += b * p; } } None => *d.entry(n.to_string()).or_insert(0.0) += p }
        Ok(())
    };
    for c in s.chars() {
        match c { '*' | '.' | '·' if c != '.' || cur != "p" && cur != "p.u" => { put(&cur, sg)?; cur.clear(); } '/' => { put(&cur, sg)?; cur.clear(); sg = -1.0; } '(' | ')' => {} c => cur.push(c) }
        if c == '*' && sg < 0.0 && !s.contains('(') { sg = 1.0; }
    }
    put(&cur, sg)?;
    d.retain(|_, v| v.abs() > 1e-9);
    Ok(Unit { k, d, text: s.trim().to_string() })
}

impl Unit {
    fn pow(&self, p: f64) -> Unit { Unit { k: self.k.powf(p), d: self.d.iter().map(|(a, b)| (a.clone(), b * p)).collect(), text: format!("({})^{}", self.text, p) } }
    fn mul(&self, o: &Unit) -> Unit { let mut d = self.d.clone(); for (a, b) in &o.d { *d.entry(a.clone()).or_insert(0.0) += b; } d.retain(|_, v| v.abs() > 1e-9); Unit { k: self.k * o.k, d, text: format!("{}*{}", self.text, o.text) } }
}

struct Chk { u: HashMap<String, U> }
impl Chk {
    fn same(&self, a: U, b: U) -> Result<U, String> {
        Ok(match (a, b) {
            (U::Is(x), U::Is(y)) => {
                if x.d != y.d { return Err(format!("satuan tidak cocok: {} dengan {}", x.text, y.text)); }
                let r = y.k / x.k;
                if (r - 1.0).abs() > 1e-9 { return Err(format!("satuan {} dan {} sejenis tetapi berbeda skala; buat param k = {} unit \"({})/({})\" lalu kalikan dengan yang bersatuan {}", x.text, y.text, (r * 1e12).round() / 1e12, x.text, y.text, y.text)); }
                U::Is(x)
            }
            (U::Is(x), _) | (_, U::Is(x)) => U::Is(x),
            (U::Num, U::Num) => U::Num,
            _ => U::Free,
        })
    }
    fn of(&self, a: &Ast) -> Result<U, String> {
        Ok(match a {
            Ast::Num(_) | Ast::Loc(_) | Ast::Text(_) | Ast::SetFn(..) | Ast::Cmp(..) | Ast::And(..) | Ast::Or(..) | Ast::Not(_) | Ast::Mem(..) => U::Num,
            Ast::Id(n) => self.u.get(n).cloned().unwrap_or(U::Free),
            Ast::Neg(x) => self.of(x)?,
            Ast::Index(x, _) => self.of(x)?,
            Ast::Else(x, y) | Ast::If(_, x, y) => { let (p, q) = (self.of(x)?, self.of(y)?); self.same(p, q)? }
            Ast::Red(k, _, x) => match *k { "count" => U::Num, "prod" => U::Free, _ => self.of(x)? },
            Ast::Block(r) => { for x in r.iter().flatten() { self.of(x)?; } U::Free }
            Ast::Bin(o, x, y) => {
                let (p, q) = (self.of(x)?, self.of(y)?);
                match *o {
                    "+" | "-" => self.same(p, q)?,
                    "^" => match (p, &**y) { (U::Is(u), Ast::Num(e)) => U::Is(u.pow(*e)), (U::Num, _) => U::Num, _ => U::Free },
                    o => match (p, q) {
                        (U::Free, _) | (_, U::Free) => U::Free,
                        (U::Num, U::Num) => U::Num,
                        (U::Is(x), U::Num) => U::Is(x),
                        (U::Num, U::Is(y)) => U::Is(if o == "/" { y.pow(-1.0) } else { y }),
                        (U::Is(x), U::Is(y)) => U::Is(if o == "/" { let mut u = x.mul(&y.pow(-1.0)); u.text = format!("{}/({})", x.text, y.text); u } else { x.mul(&y) }),
                    },
                }
            }
            Ast::Call(f, v) => {
                let u = self.of(&v[0])?;
                match f.as_str() {
                    "sum" | "mean" | "abs" | "relu" | "norm1" | "T" | "trace" | "diag" | "round" | "floor" | "ceil" => u,
                    "min" | "max" => { let mut a = u; for x in &v[1..] { let b = self.of(x)?; a = self.same(a, b)?; } a }
                    "sqrt" => if let U::Is(x) = u { U::Is(x.pow(0.5)) } else { u },
                    "sumsq" => if let U::Is(x) = u { U::Is(x.pow(2.0)) } else { u },
                    "exp" | "log" | "sin" | "cos" | "tan" | "tanh" | "atan" | "sinh" | "cosh" | "sigmoid" => { if let U::Is(x) = u { if !x.d.is_empty() { return Err(format!("{}() butuh nilai tanpa satuan, bukan {}", f, x.text)); } } U::Num }
                    _ => U::Free,
                }
            }
        })
    }
}

/// Periksa seluruh model; satuan fungsi tujuan dikembalikan bila diketahui.
pub fn check(t: &Template) -> Result<Option<String>, String> {
    let mut c = Chk { u: HashMap::new() };
    let at = |l: usize, e: String| format!("model {}, baris {}: {}", t.name, l, e);
    for (l, p) in &t.prep { if let Prep::Param { name, unit: Some(u), .. } = p { c.u.insert(name.clone(), U::Is(parse(u).map_err(|e| at(*l, e))?)); } }
    for v in t.levels.iter().flat_map(|s| &s.vars) { if let Some(u) = &v.unit { c.u.insert(v.name.clone(), U::Is(parse(u).map_err(|e| at(v.line, e))?)); } }
    if c.u.is_empty() { return Ok(None); }
    let mut goal = None;
    for s in &t.levels {
        for v in &s.vars { for b in v.lo.iter().chain(&v.hi) { let (a, b) = (c.of(&Ast::Id(v.name.clone())).unwrap(), c.of(b).map_err(|e| at(v.line, e))?); c.same(a, b).map_err(|e| at(v.line, format!("batas {}: {}", v.name, e)))?; } }
        for st in &s.stmts {
            match st {
                Stmt::Let { name, line, e, .. } => { let u = c.of(e).map_err(|e| at(*line, e))?; c.u.insert(name.clone(), u); }
                Stmt::Con { label, line, first, rest, alts, .. } => {
                    for (f, r) in std::iter::once((first, rest)).chain(alts.iter().map(|a| (&a.0, &a.1))) {
                        let tag = |e| at(*line, format!("kendala '{}': {}", label, e));
                        let mut u = c.of(f).map_err(tag)?;
                        for (_, x) in r { let v = c.of(x).map_err(tag)?; u = c.same(u, v).map_err(tag)?; }
                    }
                }
            }
        }
        if let Some(o) = &s.obj { if let U::Is(u) = c.of(o).map_err(|e| format!("model {}, fungsi tujuan: {}", t.name, e))? { goal.get_or_insert(u.text); } }
    }
    Ok(goal)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn units_combine() {
        let p = |s: &str| parse(s).unwrap();
        assert_eq!(p("MW").mul(&p("h")).d, p("MWh").d);
        assert!((p("MW").mul(&p("h")).k - p("MWh").k).abs() < 1e-3);
        assert!((p("m/s^2").mul(&p("kg")).k / p("N").k - 1.0).abs() < 1e-12);
        assert_eq!(p("$/MWh").mul(&p("MWh")).d, p("$").d);
        assert_eq!(p("kPa").d, p("bar").d);
        assert!((p("V").mul(&p("A")).k - 1.0).abs() < 1e-12 && p("V").mul(&p("A")).d == p("W").d);
    }
}
