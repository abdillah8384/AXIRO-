//! Notasi gaya buku di blok `model`: `g in unit`, `sum[g] b[g] P[g, t]`, `P[g, t] - P[g, t-1] <= R[g] for t >= 1`.
//!
//! Bagian ini hanya menerjemahkan teksnya ke notasi himpunan ([`super::dsl`]), sehingga kedua notasi memakai
//! mesin, pemeriksaan data, dan solver yang sama.

use std::collections::HashMap;

use super::dsl::{join, FUNCS, RESERVED};

#[derive(Clone, Debug, PartialEq)]
enum Tok { Num(f64), Id(String), Op(&'static str) }

#[derive(Clone, Debug)]
enum Ast {
    Num(f64),
    Id(String),
    Neg(Box<Ast>),
    Bin(&'static str, Box<Ast>, Box<Ast>),
    Call(String, Vec<Ast>),
    Index(Box<Ast>, Vec<Ast>),
    /// sum[i, j in S, k < n | syarat] suku
    Sum(Vec<Item>, Option<Box<Ast>>, Box<Ast>),
    /// Perbandingan, hanya di dalam syarat
    Cmp(&'static str, Box<Ast>, Box<Ast>),
}
/// Satu indeks: nama dan himpunannya. `None` = himpunan yang sudah dikenal model.
#[derive(Clone, Debug)]
struct Item { pub name: String, pub set: Option<Set> }
#[derive(Clone, Debug)]
enum Set {
    /// n berarti 0..n-1; larik berarti isinya
    Of(Box<Ast>),
    /// dari a sampai sebelum b
    Span(Box<Ast>, Box<Ast>),
}
#[derive(Clone, Debug)]
struct VarDecl { pub name: String, pub shape: Vec<Ast>, pub lo: Option<Ast>, pub hi: Option<Ast>, pub int: bool }

const WORDS: &[&str] = &["in", "for", "binary", "integer", "from", "until", "free"];
const OPS: &[&str] = &["<=", ">=", "==", "!=", "..", "<", ">", "|", "&", "+", "-", "*", "/", "@", "^", "(", ")", "[", "]", ",", "="];

fn lex(s: &str) -> Result<Vec<Tok>, String> {
    let b = s.as_bytes();
    let mut i = 0;
    let mut out = Vec::new();
    'o: while i < b.len() {
        let c = b[i] as char;
        if c.is_ascii_whitespace() { i += 1; continue; }
        if c.is_ascii_digit() || (c == '.' && i + 1 < b.len() && b[i + 1].is_ascii_digit()) {
            let st = i;
            while i < b.len() && b[i].is_ascii_digit() { i += 1; }
            if i < b.len() && b[i] == b'.' && !(i + 1 < b.len() && b[i + 1] == b'.') {
                i += 1;
                while i < b.len() && b[i].is_ascii_digit() { i += 1; }
            }
            if i < b.len() && (b[i] == b'e' || b[i] == b'E') {
                let mut j = i + 1;
                if j < b.len() && (b[j] == b'+' || b[j] == b'-') { j += 1; }
                if j < b.len() && b[j].is_ascii_digit() {
                    i = j;
                    while i < b.len() && b[i].is_ascii_digit() { i += 1; }
                }
            }
            out.push(Tok::Num(s[st..i].parse().map_err(|_| format!("angka tidak valid '{}'", &s[st..i]))?));
            continue;
        }
        if c.is_ascii_alphabetic() || c == '_' || s[i..].starts_with(char::is_alphabetic) {
            let st = i;
            while let Some(c) = s[i..].chars().next().filter(|c| c.is_alphanumeric() || *c == '_') { i += c.len_utf8(); }
            out.push(Tok::Id(s[st..i].to_string()));
            continue;
        }
        for op in OPS {
            if s[i..].starts_with(op) { out.push(Tok::Op(op)); i += op.len(); continue 'o; }
        }
        return Err(format!("karakter tidak dikenal di dalam model: '{}'", s[i..].chars().next().unwrap()));
    }
    Ok(out)
}

struct P<'a> { t: &'a [Tok], i: usize }

impl P<'_> {
    fn peek(&self) -> Option<&Tok> { self.t.get(self.i) }
    fn eat(&mut self, op: &str) -> bool {
        if matches!(self.peek(), Some(Tok::Op(o)) if *o == op) { self.i += 1; true } else { false }
    }
    fn need(&mut self, op: &str) -> Result<(), String> {
        if self.eat(op) { Ok(()) } else { Err(format!("diharapkan '{}'", op)) }
    }
    fn any(&mut self, ops: &[&'static str]) -> Option<&'static str> {
        ops.iter().copied().find(|o| self.eat(o))
    }
    fn list(&mut self, close: &str) -> Result<Vec<Ast>, String> {
        let mut v = Vec::new();
        if self.eat(close) { return Ok(v); }
        loop {
            v.push(self.expr()?);
            if self.eat(close) { return Ok(v); }
            self.need(",")?;
        }
    }
    fn expr(&mut self) -> Result<Ast, String> {
        let mut a = self.term()?;
        while let Some(o) = self.any(&["+", "-"]) { a = Ast::Bin(o, Box::new(a), Box::new(self.term()?)); }
        Ok(a)
    }
    fn term(&mut self) -> Result<Ast, String> {
        let mut a = self.unary()?;
        loop {
            if let Some(o) = self.any(&["*", "/", "@"]) { a = Ast::Bin(o, Box::new(a), Box::new(self.unary()?)); continue; }
            // c[i] x[i] dan 2 x: dua suku berdampingan berarti dikalikan
            let near = match self.peek() { Some(Tok::Id(n)) => !WORDS.contains(&n.as_str()), Some(Tok::Num(_)) => true, Some(Tok::Op("(")) => true, _ => false };
            if !near { return Ok(a); }
            a = Ast::Bin("*", Box::new(a), Box::new(self.unary()?));
        }
    }
    fn unary(&mut self) -> Result<Ast, String> {
        if self.eat("-") { return Ok(Ast::Neg(Box::new(self.unary()?))); }
        if self.eat("+") { return self.unary(); }
        let a = self.postfix()?;
        if self.eat("^") { return Ok(Ast::Bin("^", Box::new(a), Box::new(self.unary()?))); }
        Ok(a)
    }
    /// Isi kurung siku sum[...]: i, j in S, k < n, t from 1 until T | syarat
    fn items(&mut self) -> Result<(Vec<Item>, Option<Box<Ast>>), String> {
        let mut v: Vec<Item> = vec![];
        loop {
            // a <= i < b dan i <= b
            let mark = self.i;
            if let Ok(lo) = self.expr() {
                let low = if self.eat("<=") { Some(lo.clone()) } else { None };
                let name = match (&low, self.peek().cloned(), &lo) { (Some(_), Some(Tok::Id(n)), _) if matches!(self.t.get(self.i + 1), Some(Tok::Op("<" | "<="))) => { self.i += 1; Some((n, true)) } (Some(_), _, Ast::Id(n)) => Some((n.clone(), false)), _ => None };
                if let Some((n, both)) = name {
                    let plus = if both { !self.eat("<") && self.eat("<=") } else { true };
                    let hi = self.expr()?;
                    let hi = if plus { Ast::Bin("+", Box::new(hi), Box::new(Ast::Num(1.0))) } else { hi };
                    v.push(Item { name: n, set: Some(Set::Span(Box::new(if both { lo } else { Ast::Num(0.0) }), Box::new(hi))) });
                    if self.eat("|") { let c = self.cond()?; self.need("]")?; return Ok((v, Some(Box::new(c)))); }
                    if self.eat("]") { return Ok((v, None)); }
                    self.need(",")?;
                    continue;
                }
            }
            self.i = mark;
            let Some(Tok::Id(n)) = self.peek().cloned() else { return Err("indeks ditulis sum[i], sum[i in n], atau sum[i < n]".into()) };
            self.i += 1;
            v.push(Item { name: n, set: None });
            let set = self.set()?;
            if let Some(q) = set { for w in v.iter_mut().rev().take_while(|w| w.set.is_none()) { w.set = Some(q.clone()); } }
            if self.eat("|") { let c = self.cond()?; self.need("]")?; return Ok((v, Some(Box::new(c)))); }
            if self.eat("]") { return Ok((v, None)); }
            self.need(",")?;
        }
    }
    fn word(&mut self, w: &str) -> bool { if matches!(self.peek(), Some(Tok::Id(n)) if n == w) { self.i += 1; true } else { false } }
    fn set(&mut self) -> Result<Option<Set>, String> {
        if self.eat("<") { return Ok(Some(Set::Of(Box::new(self.expr()?)))); }
        if self.word("from") { let a = self.expr()?; if !self.word("until") { return Err("rentang ditulis: from a until b".into()); } return Ok(Some(Set::Span(Box::new(a), Box::new(self.expr()?)))); }
        if self.word("in") { return Ok(Some(Set::Of(Box::new(self.expr()?)))); }
        Ok(None)
    }
    /// a < b & c != d, atau dipisah koma
    fn cond(&mut self) -> Result<Ast, String> {
        let mut all: Option<Ast> = None;
        loop {
            let mut a = self.expr()?;
            let mut one: Option<Ast> = None;
            while let Some(o) = self.any(&["<=", ">=", "==", "!=", "<", ">", "="]) {
                let b = self.expr()?;
                let c = Ast::Cmp(if o == "=" { "==" } else { o }, Box::new(a), Box::new(b.clone()));
                one = Some(match one { Some(p) => Ast::Cmp("&", Box::new(p), Box::new(c)), None => c });
                a = b;
            }
            let c = one.unwrap_or(a);
            all = Some(match all { Some(p) => Ast::Cmp("&", Box::new(p), Box::new(c)), None => c });
            if !self.eat("&") { return Ok(all.unwrap()); }
        }
    }
    fn postfix(&mut self) -> Result<Ast, String> {
        let mut a = match self.peek().cloned() {
            Some(Tok::Num(v)) => { self.i += 1; Ast::Num(v) }
            Some(Tok::Id(n)) => {
                self.i += 1;
                if WORDS.contains(&n.as_str()) { return Err(format!("kata '{}' tidak pada tempatnya", n)); }
                if n == "sum" && self.eat("[") {
                    let (v, c) = self.items()?;
                    // Berlaku untuk seluruh perkalian sesudahnya, seperti sigma di buku
                    return Ok(Ast::Sum(v, c, Box::new(self.term()?)));
                }
                // Nama data diikuti kurung berarti dikalikan: c (x + y)
                let known = FUNCS.contains(&n.as_str());
                if known && self.eat("(") {
                    if !FUNCS.contains(&n.as_str()) {
                        return Err(format!("fungsi '{}' tidak tersedia di dalam model (tersedia: {})", n, FUNCS.join(", ")));
                    }
                    let args = self.list(")")?;
                    let want = if matches!(n.as_str(), "mse" | "dot") { 2 } else { 1 };
                    if args.len() != want { return Err(format!("{}() butuh {} argumen", n, want)); }
                    Ast::Call(n, args)
                } else { Ast::Id(n) }
            }
            Some(Tok::Op("(")) => { self.i += 1; let e = self.expr()?; self.need(")")?; e }
            t => return Err(format!("ekspresi model tidak lengkap{}", t.map(|t| format!(" di dekat {:?}", t)).unwrap_or_default())),
        };
        while self.eat("[") { let v = self.list("]")?; if v.is_empty() { return Err("indeks kosong".into()); } a = Ast::Index(Box::new(a), v); }
        Ok(a)
    }
    fn done(&self) -> Result<(), String> {
        if self.i < self.t.len() { Err(format!("sisa token tidak dikenal: {:?}", self.t[self.i])) } else { Ok(()) }
    }
}

fn parse_expr(t: &[Tok]) -> Result<Ast, String> {
    let mut p = P { t, i: 0 };
    let e = p.expr()?;
    p.done()?;
    Ok(e)
}

/// `P[unit, jam] in 0..Pmax[unit], u[unit, jam] binary`: beberapa variabel dalam satu baris.
/// Variabel tanpa keterangan mengikuti keterangan variabel berikutnya: `x, y >= 0`.
fn parse_vars(t: &[Tok], sets: &mut Vec<(String, Set)>) -> Result<Vec<VarDecl>, String> {
    let mut p = P { t, i: 0 };
    let mut out: Vec<(VarDecl, bool)> = vec![];
    loop {
        let name = match p.peek() { Some(Tok::Id(n)) if !WORDS.contains(&n.as_str()) => n.clone(), _ => return Err("format: var nama[ukuran] in lo..hi".into()) };
        p.i += 1;
        if RESERVED.contains(&name.as_str()) { return Err(format!("nama variabel '{}' sudah dipakai untuk hasil solusi", name)); }
        if FUNCS.contains(&name.as_str()) { return Err(format!("nama variabel '{}' bentrok dengan fungsi", name)); }
        let mut shape = vec![];
        if p.eat("[") && !p.eat("]") {
            loop {
                let e = p.expr()?;
                if let Some(q) = p.set()? {
                    let Ast::Id(n) = &e else { return Err("ditulis nama[i in n, j in m]".into()) };
                    if !sets.iter().any(|s| s.0 == *n) { sets.push((n.clone(), q)); }
                }
                shape.push(e);
                if p.eat("]") { break; }
                p.need(",")?;
            }
        }
        let mut v = VarDecl { name, shape, lo: None, hi: None, int: false };
        let mut said = false;
        while let Some(tk) = p.peek().cloned() {
            if tk == Tok::Op(",") { break; }
            said = true;
            p.i += 1;
            match tk {
                Tok::Id(k) if k == "binary" => { v.int = true; v.lo = Some(Ast::Num(0.0)); v.hi = Some(Ast::Num(1.0)); }
                Tok::Id(k) if k == "integer" => v.int = true,
                Tok::Id(k) if k == "free" => {}
                Tok::Id(k) if k == "in" => { v.lo = Some(p.expr()?); p.need("..")?; v.hi = Some(p.expr()?); }
                Tok::Op(">=") => v.lo = Some(p.expr()?),
                Tok::Op("<=") => v.hi = Some(p.expr()?),
                t => return Err(format!("deklarasi var tidak dikenal di dekat {:?}", t)),
            }
        }
        out.push((v, said));
        if !p.eat(",") { break; }
    }
    p.done()?;
    for k in (0..out.len().saturating_sub(1)).rev() { if !out[k].1 { let n = out[k + 1].0.clone(); let v = &mut out[k].0; v.lo = n.lo; v.hi = n.hi; v.int = n.int; out[k].1 = out[k + 1].1; } }
    Ok(out.into_iter().map(|v| v.0).collect())
}

fn rest_free(r: &[(&'static str, Ast)], sets: &[(String, Set)], dims: &HashMap<String, Vec<Option<String>>>, bound: &mut Vec<String>, f: &mut Vec<String>) { for (_, e) in r { free(e, sets, dims, bound, f); } }

/// Nama yang berdiri sebagai indeks bebas: himpunan yang dinyatakan di model, atau nama ukuran yang dipakai
/// persis di tempatnya, misalnya `P[unit, jam]` untuk `var P[unit, jam]`.
fn free(a: &Ast, sets: &[(String, Set)], dims: &HashMap<String, Vec<Option<String>>>, bound: &mut Vec<String>, out: &mut Vec<String>) {
    let mut add = |n: &String, bound: &Vec<String>| if !bound.contains(n) && !out.contains(n) { out.push(n.clone()); };
    match a {
        Ast::Num(_) => {}
        Ast::Id(n) => if sets.iter().any(|s| s.0 == *n) { add(n, bound) },
        Ast::Neg(x) => free(x, sets, dims, bound, out),
        Ast::Bin(_, x, y) | Ast::Cmp(_, x, y) => { free(x, sets, dims, bound, out); free(y, sets, dims, bound, out); }
        Ast::Call(_, v) => v.iter().for_each(|x| free(x, sets, dims, bound, out)),
        Ast::Index(x, v) => {
            if let Ast::Id(n) = &**x { if let Some(d) = dims.get(n) { for (i, d) in v.iter().zip(d) { if let (Ast::Id(i), Some(d)) = (i, d) { if i == d { add(i, bound); } } } } }
            free(x, sets, dims, bound, out);
            v.iter().for_each(|x| free(x, sets, dims, bound, out));
        }
        Ast::Sum(v, c, x) => {
            let k = bound.len();
            bound.extend(v.iter().map(|i| i.name.clone()));
            free(x, sets, dims, bound, out);
            if let Some(c) = c { free(c, sets, dims, bound, out); }
            bound.truncate(k);
        }
    }
}


// ------------------------------------------------------------------ tulis ulang
fn cx(a: &Ast) -> String {
    match a {
        Ast::Num(v) => if v.fract() == 0.0 && v.abs() < 1e15 { format!("{}", *v as i64) } else { format!("{:?}", v) },
        Ast::Id(n) => n.clone(),
        Ast::Neg(x) => format!("(-{})", cx(x)),
        Ast::Bin(o, x, y) => format!("({} {} {})", cx(x), o, cx(y)),
        Ast::Call(f, v) => format!("{}({})", f, v.iter().map(cx).collect::<Vec<_>>().join(", ")),
        Ast::Index(x, v) => format!("{}[{}]", cx(x), v.iter().map(cx).collect::<Vec<_>>().join(", ")),
        Ast::Sum(v, c, x) => format!("(sum[{}] ({}))", binds(v, c.as_deref()), cx(x)),
        Ast::Cmp("&", x, y) => format!("({}) and ({})", test(x), test(y)),
        Ast::Cmp(o, x, y) => format!("{} {} {}", cx(x), o, cx(y)),
    }
}
fn test(a: &Ast) -> String { if matches!(a, Ast::Cmp(..)) { cx(a) } else { format!("{} != 0", cx(a)) } }
fn group(s: &Set) -> String { match s { Set::Of(a) => format!("members({})", cx(a)), Set::Span(a, b) => format!("({})..({} - 1)", cx(a), cx(b)) } }
fn binds(v: &[Item], c: Option<&Ast>) -> String {
    let b = v.iter().map(|i| match &i.set { Some(s) => format!("{} in {}", i.name, group(s)), None => format!("{} in idx_{}", i.name, i.name) }).collect::<Vec<_>>().join(", ");
    match c { Some(c) => format!("{} | {}", b, test(c)), None => b }
}

type Dims = HashMap<String, Vec<Option<String>>>;
fn names_set(toks: &[Tok]) -> bool {
    let k = toks.iter().take_while(|t| matches!(t, Tok::Id(n) if !WORDS.contains(&n.as_str())) || **t == Tok::Op(",")).count();
    k > 0 && matches!(toks.get(k), Some(Tok::Id(w)) if w == "in" || w == "from")
}
/// Apakah blok ini memakai notasi buku? Kata `set`, `param`, `check`, dan rentang `[i in 1..n]` milik notasi himpunan.
fn paper(lines: &[(usize, String)]) -> bool {
    let first = |l: &str| l.split_whitespace().next().unwrap_or("").to_string();
    if lines.iter().any(|l| matches!(first(&l.1).as_str(), "set" | "param" | "check" | "start")) { return false; }
    let mut shape: Dims = HashMap::new();
    let mut yes = false;
    for (_, l) in lines {
        let body = match l.split_once(':') { Some((a, b)) if !a.contains('"') => b, _ => l.as_str() };
        let Ok(t) = lex(body) else { return false };
        if matches!(t.first(), Some(Tok::Id(k)) if k == "var") {
            // Isi kurung: nama saja, atau `i in n` tanpa rentang
            let (mut i, mut d) = (1, 0);
            while i < t.len() {
                match &t[i] {
                    Tok::Op("[") => { d += 1; if let Tok::Id(n) = &t[i - 1] { let e = t[i..].iter().position(|t| *t == Tok::Op("]")).map_or(t.len(), |k| i + k); let q = &t[i + 1..e]; if q.contains(&Tok::Op("..")) { return false; } shape.insert(n.clone(), q.split(|t| *t == Tok::Op(",")).map(|p| if let [Tok::Id(n)] = p { Some(n.clone()) } else { None }).collect()); } }
                    Tok::Op("]") => d -= 1,
                    Tok::Op(",") if d == 0 => yes = true,
                    Tok::Id(w) if w == "free" => yes = true,
                    _ => {}
                }
                i += 1;
            }
            continue;
        }
        if names_set(&t) { yes = true; }
        for (i, k) in t.iter().enumerate() {
            match k {
                Tok::Id(w) if w == "for" => yes = true,
                Tok::Id(w) if w == "sum" && t.get(i + 1) == Some(&Tok::Op("[")) => { let e = t[i..].iter().position(|t| *t == Tok::Op("]") || *t == Tok::Op("|")).map_or(t.len(), |k| i + k); let q = &t[i + 2..e]; if q.contains(&Tok::Op("..")) { return false; } if !q.iter().any(|t| matches!(t, Tok::Id(w) if w == "in")) { yes = true; } }
                Tok::Id(n) if t.get(i + 1) == Some(&Tok::Op("[")) => if let Some(s) = shape.get(n) { let e = t[i..].iter().position(|t| *t == Tok::Op("]")).map_or(t.len(), |k| i + k); if t[i + 2..e].split(|t| *t == Tok::Op(",")).zip(s).any(|(p, s)| matches!((p, s), ([Tok::Id(a)], Some(b)) if a == b)) { yes = true; } },
                _ => {}
            }
        }
    }
    yes
}

/// Terjemahan ke notasi himpunan, atau `None` bila blok tidak memakai notasi buku.
pub fn rewrite(name: &str, lines: &[(usize, String)]) -> Result<Option<Vec<(usize, String)>>, String> {
    let lines = join(lines).map_err(|e| format!("model {}, {}", name, e))?;
    if !paper(&lines) { return Ok(None); }
    let mut out: Vec<(usize, String)> = vec![];
    let mut sets: Vec<(String, Set)> = vec![];
    let mut dims: Dims = HashMap::new();
    let mut made: Vec<String> = vec![];
    let mut ncon = 0;
    for (ln, line) in &lines {
        let ln = *ln;
        let at = |e: String| format!("model {}, baris {}: {}", name, ln, e);
        if matches!(line.trim_end_matches(':').trim(), "upper" | "leader" | "middle" | "attacker" | "lower" | "follower" | "subject to" | "st" | "s.t.") { out.push((ln, line.clone())); continue; }
        let (label, body) = match line.split_once(':') {
            // Label boleh memuat indeksnya: imbang[t]: ...
            Some((l, r)) if { let n = l.split('[').next().unwrap().trim(); !n.is_empty() && n.chars().all(|c| c.is_alphanumeric() || c == '_') && (!l.contains('[') || l.trim_end().ends_with(']')) && !matches!(n, "min" | "max" | "minimize" | "maximize") } => (Some(l.split('[').next().unwrap().trim().to_string()), r),
            _ => (None, line.as_str()),
        };
        let toks = lex(body).map_err(at)?;
        // Himpunan yang baru disebut
        macro_rules! tell { () => { for (n, s) in &sets { if !made.contains(n) { out.push((ln, format!("set idx_{} = {}", n, group(s)))); made.push(n.clone()); } } } }
        match toks.first() {
            Some(Tok::Id(k)) if k == "var" => {
                let v = parse_vars(&toks[1..], &mut sets).map_err(at)?;
                for v in v {
                    let d: Vec<Option<String>> = v.shape.iter().map(|a| if let Ast::Id(n) = a { Some(n.clone()) } else { None }).collect();
                    // Nama ukuran `P[unit, jam]` sekaligus menjadi indeksnya
                    for n in d.iter().flatten() { if !sets.iter().any(|s| s.0 == *n) { sets.push((n.clone(), Set::Of(Box::new(Ast::Id(n.clone()))))); } }
                    tell!();
                    let mut used: Vec<&String> = vec![];
                    let sh: Vec<String> = v.shape.iter().zip(&d).enumerate().map(|(k, (a, d))| match d { Some(n) if !used.contains(&n) => { used.push(n); format!("{} in idx_{}", n, n) } Some(n) => format!("k{}_ in idx_{}", k, n), None => format!("k{}_ in members({})", k, cx(a)) }).collect();
                    let mut t = format!("var {}", v.name);
                    if !sh.is_empty() { t += &format!("[{}]", sh.join(", ")); }
                    match (&v.lo, &v.hi, v.int) {
                        (Some(Ast::Num(0.0)), Some(Ast::Num(1.0)), true) => t += " binary",
                        (lo, hi, int) => { if int { t += " integer"; } match (lo, hi) { (Some(a), Some(b)) => t += &format!(" in {}..{}", cx(a), cx(b)), (Some(a), None) => t += &format!(" >= {}", cx(a)), (None, Some(b)) => t += &format!(" <= {}", cx(b)), _ => {} } }
                    }
                    out.push((ln, t));
                    dims.insert(v.name.clone(), d);
                }
            }
            // Himpunan: `g in unit`, `i, j in bus`, `t from 1 until T`
            Some(Tok::Id(_)) if label.is_none() && names_set(&toks) => {
                let mut p = P { t: &toks, i: 0 };
                let mut names = vec![];
                loop {
                    let Some(Tok::Id(n)) = p.peek().cloned() else { return Err(at("himpunan ditulis: i, j in n".into())) };
                    p.i += 1;
                    names.push(n);
                    if let Some(q) = p.set().map_err(at)? { for n in names.drain(..) { if sets.iter().any(|s| s.0 == n) { return Err(at(format!("indeks '{}' dinyatakan dua kali", n))); } sets.push((n, q.clone())); } }
                    if !p.eat(",") { break; }
                }
                p.done().map_err(at)?;
                if !names.is_empty() { return Err(at("himpunan ditulis: i, j in n".into())); }
                tell!();
            }
            Some(Tok::Id(n)) if label.is_none() && n != "let" && !dims.contains_key(n) && matches!(toks.get(1), Some(Tok::Op("="))) => {
                let e = parse_expr(&toks[2..]).map_err(at)?;
                let mut f = vec![];
                free(&e, &sets, &dims, &mut vec![], &mut f);
                if !f.is_empty() { return Err(at(format!("'{}' bergantung pada indeks {}; tulis {}[{}] = ...", n, f.join(", "), n, f.join(", ")))); }
                out.push((ln, format!("{} = {}", n, cx(&e))));
            }
            // Singkatan berindeks: aliran[l, t] = ...
            Some(Tok::Id(n)) if label.is_none() && !dims.contains_key(n) && n != "sum" && matches!(toks.get(1), Some(Tok::Op("["))) && toks.iter().position(|t| *t == Tok::Op("]")).is_some_and(|k| toks.get(k + 1) == Some(&Tok::Op("="))) => {
                let mut p = P { t: &toks, i: 2 };
                let (over, c) = p.items().map_err(at)?;
                if c.is_some() { return Err(at("singkatan berindeks tidak memakai syarat".into())); }
                p.need("=").map_err(at)?;
                let e = p.expr().and_then(|e| p.done().map(|_| e)).map_err(at)?;
                let mut f = vec![];
                free(&e, &sets, &dims, &mut over.iter().map(|i| i.name.clone()).collect(), &mut f);
                if !f.is_empty() { return Err(at(format!("indeks {} belum disebut di sebelah kiri '='", f.join(", ")))); }
                known(&over, &sets).map_err(at)?;
                dims.insert(n.clone(), over.iter().map(|i| Some(i.name.clone())).collect());
                out.push((ln, format!("{}[{}] = {}", n, binds(&over, None), cx(&e))));
            }
            Some(Tok::Id(k)) if matches!(k.as_str(), "min" | "max" | "minimize" | "maximize") => {
                let e = if toks.get(1) == Some(&Tok::Op(":")) { &toks[2..] } else { &toks[1..] };
                if matches!(e, [Tok::Id(w)] if w == "worst_case") { out.push((ln, line.clone())); continue; }
                let e = parse_expr(e).map_err(at)?;
                let mut f = vec![];
                free(&e, &sets, &dims, &mut vec![], &mut f);
                if !f.is_empty() { return Err(at(format!("indeks {} pada fungsi tujuan belum dijumlahkan; tulis sum[{}] di depannya", f.join(", "), f.join(", ")))); }
                out.push((ln, format!("{} {}", k, cx(&e))));
            }
            _ => {
                let label = label.unwrap_or_else(|| { ncon += 1; format!("c{}", ncon) });
                // Ekor `for t >= 1, i != j`: batasi indeks; nama indeks saja boleh ditulis sebagai keterangan
                let end = toks.iter().position(|t| matches!(t, Tok::Id(w) if w == "for")).unwrap_or(toks.len());
                let (mut over, mut cond): (Vec<Item>, Option<Ast>) = (vec![], None);
                if end < toks.len() {
                    let mut p = P { t: &toks, i: end + 1 };
                    p.word("all");
                    loop {
                        let mark = p.i;
                        let mut names = vec![];
                        while let Some(Tok::Id(n)) = p.peek().cloned() { p.i += 1; names.push(n); if !matches!((p.peek(), p.t.get(p.i + 1)), (Some(Tok::Op(",")), Some(Tok::Id(_)))) { break; } let k = p.i; p.i += 1; if !matches!(p.t.get(p.i + 1), None | Some(Tok::Op(",")) | Some(Tok::Id(_))) { p.i = k; break; } }
                        let set = if names.is_empty() || matches!(p.peek(), Some(Tok::Op("<"))) { None } else { p.set().map_err(at)? };
                        if let Some(q) = set { over.extend(names.into_iter().map(|n| Item { name: n, set: Some(q.clone()) })); }
                        else if !names.is_empty() && matches!(p.peek(), None | Some(Tok::Op(","))) { over.extend(names.into_iter().map(|n| Item { name: n, set: None })); }
                        else { p.i = mark; let c = p.cond().map_err(at)?; cond = Some(match cond { Some(q) => Ast::Cmp("&", Box::new(q), Box::new(c)), None => c }); }
                        if !p.eat(",") { break; }
                    }
                    p.done().map_err(at)?;
                    known(&over, &sets).map_err(at)?;
                }
                let toks = &toks[..end];
                let (mut text, mut parts, mut start, mut depth) = (String::new(), vec![], 0, 0);
                for (i, t) in toks.iter().enumerate() {
                    match t { Tok::Op("[" | "(") => depth += 1, Tok::Op("]" | ")") => depth -= 1, _ => {} }
                    if depth > 0 { continue; }
                    if let Tok::Op(o @ ("<=" | ">=" | "==" | "=")) = t {
                        let e = parse_expr(&toks[start..i]).map_err(at)?;
                        text += &format!("{} {} ", cx(&e), if *o == "=" { "==" } else { o });
                        parts.push(e);
                        start = i + 1;
                    }
                }
                if parts.is_empty() { return Err(at("kendala harus memuat <=, >=, atau ==".into())); }
                let e = parse_expr(&toks[start..]).map_err(at)?;
                text += &cx(&e);
                parts.push(e);
                // Indeks yang tidak dijumlahkan berlaku untuk semua nilainya
                let mut f = vec![];
                let mut bound: Vec<String> = over.iter().filter(|i| i.set.is_some()).map(|i| i.name.clone()).collect();
                for e in parts.iter().chain(&cond) { free(e, &sets, &dims, &mut bound, &mut f); }
                for n in f { if !over.iter().any(|i| i.name == n) { over.push(Item { name: n, set: None }); } }
                if let (true, Some(c)) = (over.is_empty(), &cond) { return Err(at(format!("syarat '{}' tidak memakai indeks kendala ini", cx(c)))); }
                out.push((ln, if over.is_empty() { format!("{}: {}", label, text) } else { format!("{}[{}]: {}", label, binds(&over, cond.as_ref()), text) }));
            }
        }
    }
    Ok(Some(out))
}
fn known(v: &[Item], sets: &[(String, Set)]) -> Result<(), String> { match v.iter().find(|i| i.set.is_none() && !sets.iter().any(|s| s.0 == i.name)) { Some(i) => Err(format!("'{}' bukan indeks model ini", i.name)), None => Ok(()) } }
