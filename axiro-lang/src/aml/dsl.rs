//! Parser blok `model Nama ... end`.
//!
//! Selain ekspresi matriks, blok model mengenal himpunan dan indeks:
//!
//! ```text
//! set G = 1..3                      set J in N * N = {("a", "b"), ("b", "c")}
//! param cap[(n, m) in J] = data     var P[g in G, t in T | siap[g, t]] in 0..Pmax[g]
//! imbang[t in T | t > 1]: sum[g in G] P[g, t] == D[t]
//! ```

use std::collections::BTreeSet;

use super::sets::{text, Key};

#[derive(Clone, Debug, PartialEq)]
pub enum Tok { Num(f64), Id(String), Text(String), Op(&'static str) }

#[derive(Clone, Debug)]
pub enum Ast {
    Num(f64),
    Id(String),
    Neg(Box<Ast>),
    Bin(&'static str, Box<Ast>, Box<Ast>),
    Call(String, Vec<Ast>),
    Index(Box<Ast>, Vec<Ast>),
    Text(Key),
    /// Indeks yang sedang berjalan (nomor slot)
    Loc(usize),
    /// `sum[...]`, `prod[...]`, `min[...]`, `max[...]`, `mean[...]`, `count[...]`
    Red(&'static str, Box<Over>, Box<Ast>),
    Cmp(&'static str, Box<Ast>, Box<Ast>),
    And(Box<Ast>, Box<Ast>),
    Or(Box<Ast>, Box<Ast>),
    Not(Box<Ast>),
    Mem(Vec<Ast>, Box<SetAst>),
    /// `P[g, t - 1] else P0[g]`: nilai pengganti bila indeks berada di luar domain
    Else(Box<Ast>, Box<Ast>),
    If(Box<Ast>, Box<Ast>, Box<Ast>),
    /// `[a, b; c, d]`: matriks balok
    Block(Vec<Vec<Ast>>),
    /// card, ord, first, last, prev, next, wrap
    SetFn(&'static str, Box<SetAst>, Vec<Ast>),
}

#[derive(Clone, Debug)]
pub enum SetAst {
    Id(String),
    /// `members(n)`: 0..n-1 untuk angka, atau isi lariknya
    Of(Box<Ast>),
    Idx(String, Vec<Ast>),
    Range(Box<Ast>, Box<Ast>, Option<Box<Ast>>),
    List(Vec<Vec<Ast>>),
    /// `{ i in I, j in J | syarat }` atau `{ (j, i) for (i, j) in L }`
    Comp(Box<Over>, Option<Vec<Ast>>),
    Op(&'static str, Box<SetAst>, Box<SetAst>),
}

#[derive(Clone, Debug)]
pub enum Pat { New(usize), Is(Ast), Any }

/// `(a, n, m) in J`. `count` terisi bila tulisannya juga sah sebagai ukuran angka (`var x[n, 3]`).
#[derive(Clone, Debug)]
pub struct Bind { pub pat: Option<Vec<Pat>>, pub set: Option<SetAst>, pub count: Option<Ast> }

#[derive(Clone, Debug, Default)]
pub struct Over { pub binds: Vec<Bind>, pub cond: Option<Ast> }

#[derive(Clone, Debug)]
pub struct VarDecl { pub name: String, pub line: usize, pub over: Option<Over>, pub shape: Vec<Ast>, pub lo: Option<Ast>, pub hi: Option<Ast>, pub int: bool, pub semi: bool, pub sym: bool, pub unit: Option<String> }

pub type Chain = (Ast, Vec<(&'static str, Ast)>);

#[derive(Clone, Debug)]
pub enum Stmt {
    Let { name: String, line: usize, over: Option<Over>, e: Ast },
    /// rantai: e0 op1 e1 op2 e2 ... ; `alts` = pilihan lain (`or`), `when` = syarat biner (`y == 1 -> ...`)
    Con { label: String, line: usize, over: Option<Over>, first: Ast, rest: Vec<(&'static str, Ast)>, alts: Vec<Chain>, when: Option<(Ast, f64)>, soft: Option<Ast> },
}

#[derive(Clone, Debug, Default)]
pub struct Section { pub vars: Vec<VarDecl>, pub stmts: Vec<Stmt>, pub max: bool, pub obj: Option<Ast>, pub worst: bool }

/// Bagian yang hanya bergantung pada data; dihitung sekali ketika model dibuat.
#[derive(Clone, Debug)]
pub enum Prep {
    Set { name: String, over: Option<Over>, within: Option<SetAst>, def: Option<SetAst> },
    Param { name: String, over: Option<Over>, def: Option<Ast>, table: bool, default: Option<Ast>, unit: Option<String> },
    /// Titik awal pencarian: `start P[g in G] = ...`
    Start { name: String, over: Option<Over>, e: Ast },
    Check { over: Option<Over>, cond: Ast, text: String },
    /// Domain variabel atau ekspresi berindeks
    Dom { name: String, over: Over, shape: Vec<Ast> },
    Con { over: Over },
    Let { name: String, e: Ast },
}

#[derive(Clone, Debug)]
pub struct Template {
    pub name: String,
    /// 1, 2, atau 3 level (upper, [middle], lower)
    pub levels: Vec<Section>,
    pub prep: Vec<(usize, Prep)>,
    pub captures: Vec<String>,
    /// Notasi buku: indeks angka langsung menjadi posisi (mulai 0) di array data
    pub paper: bool,
}

pub const RESERVED: &[&str] = &[
    "obj", "status", "bound", "gap", "nodes", "time_ms", "engine", "viol", "lower_obj", "lower_gap", "worst_case", "soft", "margin", "callbacks", "lazy",
];
pub const FUNCS: &[&str] = &[
    "sum", "mean", "sumsq", "mse", "dot", "norm1", "abs", "relu", "exp", "log", "sqrt", "T", "min", "max", "round", "floor", "ceil", "pwl",
    "sin", "cos", "tan", "tanh", "atan", "sinh", "cosh", "sigmoid", "sign", "asin", "acos", "sat", "trace", "eye", "zeros", "diag",
];
const REDS: &[&str] = &["sum", "prod", "min", "max", "mean", "count"];
const SETFN: &[&str] = &["card", "ord", "first", "last", "prev", "next", "wrap"];
const OPS: &[&str] = &["<<", ">>", "<=", ">=", "==", "!=", "->", "..", "+", "-", "*", "/", "@", "^", "(", ")", "[", "]", "{", "}", ",", "=", "<", ">", "|", "&", ":", ";", "'"];

pub fn lex(s: &str) -> Result<Vec<Tok>, String> {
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
        if c.is_ascii_alphabetic() || c == '_' {
            let st = i;
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') { i += 1; }
            out.push(Tok::Id(s[st..i].to_string()));
            continue;
        }
        if c == '"' {
            let e = s[i + 1..].find('"').ok_or("tanda kutip belum ditutup")?;
            out.push(Tok::Text(s[i + 1..i + 1 + e].to_string()));
            i += e + 2;
            continue;
        }
        for op in OPS {
            if s[i..].starts_with(op) { out.push(Tok::Op(op)); i += op.len(); continue 'o; }
        }
        return Err(format!("karakter tidak dikenal di dalam model: '{}'", s[i..].chars().next().unwrap()));
    }
    Ok(out)
}

struct P<'a> { t: &'a [Tok], i: usize, scope: Vec<String> }

impl P<'_> {
    fn new<'a>(t: &'a [Tok], scope: &[String]) -> P<'a> { P { t, i: 0, scope: scope.to_vec() } }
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
        while let Some(o) = self.any(&["*", "/", "@"]) { a = Ast::Bin(o, Box::new(a), Box::new(self.unary()?)); }
        Ok(a)
    }
    fn unary(&mut self) -> Result<Ast, String> {
        if self.eat("-") { return Ok(Ast::Neg(Box::new(self.unary()?))); }
        if self.eat("+") { return self.unary(); }
        let a = self.postfix()?;
        if self.eat("^") { return Ok(Ast::Bin("^", Box::new(a), Box::new(self.unary()?))); }
        Ok(a)
    }
    fn word(&mut self, w: &str) -> bool {
        if matches!(self.peek(), Some(Tok::Id(o)) if o == w) { self.i += 1; true } else { false }
    }
    fn slot(&self, n: &str) -> Option<usize> { self.scope.iter().rposition(|s| s == n) }
    fn is(&self, op: &str) -> bool { matches!(self.peek(), Some(Tok::Op(o)) if *o == op) }
    fn postfix(&mut self) -> Result<Ast, String> {
        let mut a = match self.peek().cloned() {
            Some(Tok::Num(v)) => { self.i += 1; Ast::Num(v) }
            Some(Tok::Text(s)) => { self.i += 1; return Ok(Ast::Text(text(&s))); }
            Some(Tok::Id(n)) => {
                self.i += 1;
                if let Some(k) = self.slot(&n) {
                    if self.is("[") { return Err(format!("'{}' adalah indeks, bukan data yang bisa diberi [...]", n)); }
                    return Ok(Ast::Loc(k));
                }
                let red = REDS.iter().find(|r| **r == n);
                if let (Some(r), true) = (red, self.is("[")) {
                    self.i += 1;
                    let keep = self.scope.len();
                    let over = self.over("]")?;
                    let body = if *r == "count" { Ast::Num(1.0) } else { self.term()? };
                    self.scope.truncate(keep);
                    return Ok(Ast::Red(r, Box::new(over), Box::new(body)));
                }
                if self.eat("(") {
                    if n == "if" {
                        let c = self.cond()?;
                        self.need(",")?;
                        let x = self.expr()?;
                        self.need(",")?;
                        let y = self.expr()?;
                        self.need(")")?;
                        return Ok(Ast::If(Box::new(c), Box::new(x), Box::new(y)));
                    }
                    if let Some(f) = SETFN.iter().find(|f| **f == n) {
                        let s = self.set()?;
                        let mut v = vec![];
                        while self.eat(",") { v.push(self.expr()?); }
                        self.need(")")?;
                        let ok = match *f { "card" | "first" | "last" => v.is_empty(), "ord" => v.len() == 1, "wrap" => v.len() == 2, _ => v.len() == 1 || v.len() == 2 };
                        if !ok { return Err(format!("cara pakai: {}", match *f { "card" | "first" | "last" => format!("{}(T)", f), "ord" => "ord(T, t)".into(), "wrap" => "wrap(T, t, geser)".into(), _ => format!("{}(T, t) atau {}(T, t, langkah)", f, f) })); }
                        return Ok(Ast::SetFn(f, Box::new(s), v));
                    }
                    if !FUNCS.contains(&n.as_str()) {
                        return Err(format!("fungsi '{}' tidak tersedia di dalam model (tersedia: {}, if, {})", n, FUNCS.join(", "), SETFN.join(", ")));
                    }
                    let args = self.list(")")?;
                    let want = match n.as_str() { "mse" | "dot" | "zeros" => 2, "pwl" => 3, "min" | "max" if !args.is_empty() => args.len(), _ => 1 };
                    if args.len() != want { return Err(format!("{}() butuh {} argumen", n, want)); }
                    Ast::Call(n, args)
                } else { Ast::Id(n) }
            }
            Some(Tok::Op("[")) => {
                self.i += 1;
                let mut rows = vec![vec![]];
                loop {
                    rows.last_mut().unwrap().push(self.expr()?);
                    if self.eat("]") { break; }
                    if self.eat(";") { rows.push(vec![]); continue; }
                    self.need(",")?;
                }
                if rows.iter().any(|r| r.len() != rows[0].len()) { return Err("tiap baris matriks [a, b; c, d] harus punya jumlah kolom yang sama".into()); }
                Ast::Block(rows)
            }
            Some(Tok::Op("(")) => { self.i += 1; let e = self.expr()?; self.need(")")?; e }
            t => return Err(format!("ekspresi model tidak lengkap{}", t.map(|t| format!(" di dekat {}", show(&t))).unwrap_or_default())),
        };
        loop {
            if self.eat("[") { a = Ast::Index(Box::new(a), self.list("]")?); }
            else if self.eat("'") { a = Ast::Call("T".into(), vec![a]); }
            else { break; }
        }
        if self.word("else") { a = Ast::Else(Box::new(a), Box::new(self.unary()?)); }
        Ok(a)
    }

    // --- syarat ---
    fn cond(&mut self) -> Result<Ast, String> {
        let mut a = self.both()?;
        while self.word("or") { a = Ast::Or(Box::new(a), Box::new(self.both()?)); }
        Ok(a)
    }
    fn both(&mut self) -> Result<Ast, String> {
        let mut a = self.not()?;
        while self.word("and") { a = Ast::And(Box::new(a), Box::new(self.not()?)); }
        Ok(a)
    }
    /// Sesudah satu syarat hanya boleh ada penghubung atau penutup.
    fn closed(&self) -> bool {
        match self.peek() { None => true, Some(Tok::Op(o)) => ["]", ")", "}", ",", ":"].contains(o), Some(Tok::Id(w)) => w == "and" || w == "or", _ => false }
    }
    fn not(&mut self) -> Result<Ast, String> {
        if self.word("not") { return Ok(Ast::Not(Box::new(self.not()?))); }
        let st = self.i;
        // (a, b) in S
        if self.eat("(") {
            if let Ok(v) = self.list(")") {
                if v.len() > 1 && self.word("in") { return Ok(Ast::Mem(v, Box::new(self.set()?))); }
                if v.len() > 1 && self.word("not") && self.word("in") { return Ok(Ast::Not(Box::new(Ast::Mem(v, Box::new(self.set()?))))); }
            }
            self.i = st;
        }
        let first = self.compare();
        if first.is_ok() && self.closed() { return first; }
        let end = self.i;
        self.i = st;
        if self.eat("(") {
            if let Ok(c) = self.cond() { if self.eat(")") && self.closed() { return Ok(c); } }
        }
        self.i = end;
        first.and_then(|_| Err(format!("syarat tidak lengkap di dekat {}", self.peek().map(show).unwrap_or_default())))
    }
    fn compare(&mut self) -> Result<Ast, String> {
        let a = self.expr()?;
        if self.word("in") { return Ok(Ast::Mem(vec![a], Box::new(self.set()?))); }
        if self.word("not") { if !self.word("in") { return Err("diharapkan 'not in'".into()); } return Ok(Ast::Not(Box::new(Ast::Mem(vec![a], Box::new(self.set()?))))); }
        let (mut l, mut out) = (a, None);
        while let Some(o) = self.any(&["<=", ">=", "==", "!=", "<", ">"]) {
            let r = self.expr()?;
            let c = Ast::Cmp(o, Box::new(l), Box::new(r.clone()));
            out = Some(match out { None => c, Some(p) => Ast::And(Box::new(p), Box::new(c)) });
            l = r;
        }
        if self.is("=") { return Err("syarat memakai '==' untuk sama dengan".into()); }
        Ok(out.unwrap_or(l))
    }

    // --- himpunan ---
    fn set(&mut self) -> Result<SetAst, String> {
        let mut a = self.set_term()?;
        while let Some(o) = self.any(&["+", "-", "&"]) { a = SetAst::Op(o, Box::new(a), Box::new(self.set_term()?)); }
        Ok(a)
    }
    fn set_term(&mut self) -> Result<SetAst, String> {
        let mut a = self.set_atom()?;
        while self.eat("*") { a = SetAst::Op("*", Box::new(a), Box::new(self.set_atom()?)); }
        Ok(a)
    }
    fn set_atom(&mut self) -> Result<SetAst, String> {
        if self.eat("{") { return self.braces(); }
        let st = self.i;
        if let Ok(a) = self.expr() {
            if self.eat("..") {
                let b = self.expr()?;
                let by = if self.word("step") { Some(Box::new(self.expr()?)) } else { None };
                return Ok(SetAst::Range(Box::new(a), Box::new(b), by));
            }
        }
        self.i = st;
        if self.eat("(") { let s = self.set()?; self.need(")")?; return Ok(s); }
        match self.peek().cloned() {
            Some(Tok::Id(n)) if n == "members" && self.t.get(self.i + 1) == Some(&Tok::Op("(")) => { self.i += 2; let e = self.expr()?; self.need(")")?; Ok(SetAst::Of(Box::new(e))) }
            Some(Tok::Id(n)) if self.slot(&n).is_none() => {
                self.i += 1;
                Ok(if self.eat("[") { SetAst::Idx(n, self.list("]")?) } else { SetAst::Id(n) })
            }
            t => Err(format!("diharapkan himpunan (nama, 1..n, atau {{...}}){}", t.map(|t| format!(" di dekat {}", show(&t))).unwrap_or_default())),
        }
    }
    /// Isi `{ ... }` sesudah kurung buka: daftar anggota atau himpunan bersyarat.
    fn braces(&mut self) -> Result<SetAst, String> {
        if self.eat("}") { return Ok(SetAst::List(vec![])); }
        let (st, keep) = (self.i, self.scope.len());
        // Cari 'for' atau 'in' pada kedalaman ini
        let (mut d, mut k, mut has_for, mut has_in) = (0i32, self.i, None, false);
        while let Some(t) = self.t.get(k) {
            match t {
                Tok::Op("(" | "[" | "{") => d += 1,
                Tok::Op("}") if d == 0 => break,
                Tok::Op(")" | "]" | "}") => d -= 1,
                Tok::Op("|") if d == 0 => break,
                Tok::Id(w) if d == 0 && w == "for" => { has_for = Some(k); break; }
                Tok::Id(w) if d == 0 && w == "in" => has_in = true,
                _ => {}
            }
            k += 1;
        }
        if let Some(f) = has_for {
            self.i = f + 1;
            let o = self.over("}")?;
            let end = self.i;
            self.i = st;
            let e = self.member()?;
            if self.i != f { return Err("format: { anggota for i in I | syarat }".into()); }
            self.i = end;
            self.scope.truncate(keep);
            return Ok(SetAst::Comp(Box::new(o), Some(e)));
        }
        if has_in || matches!(self.t.get(k), Some(Tok::Op("|"))) {
            let o = self.over("}")?;
            self.scope.truncate(keep);
            return Ok(SetAst::Comp(Box::new(o), None));
        }
        let mut v = vec![];
        loop {
            v.push(self.member()?);
            if self.eat("}") { return Ok(SetAst::List(v)); }
            self.need(",")?;
        }
    }
    fn member(&mut self) -> Result<Vec<Ast>, String> {
        let st = self.i;
        if self.eat("(") { let v = self.list(")")?; if v.len() > 1 { return Ok(v); } self.i = st; }
        Ok(vec![self.expr()?])
    }
    /// `g in G, (a, n, m) in J, T | syarat`; nama indeks baru ditambahkan ke `scope`.
    fn over(&mut self, close: &str) -> Result<Over, String> {
        let mut o = Over::default();
        loop {
            o.binds.push(self.bind()?);
            if self.eat("|") { o.cond = Some(self.cond()?); self.need(close)?; return Ok(o); }
            if self.eat(close) { return Ok(o); }
            self.need(",")?;
        }
    }
    fn fresh(&mut self, n: &str) -> Result<usize, String> {
        if FUNCS.contains(&n) || SETFN.contains(&n) || n == "if" { return Err(format!("'{}' tidak boleh menjadi nama indeks", n)); }
        self.scope.push(n.to_string());
        Ok(self.scope.len() - 1)
    }
    fn bind(&mut self) -> Result<Bind, String> {
        let st = self.i;
        if self.eat("(") {
            // Pola (a, n, m) in J
            let (mut d, mut k) = (1, self.i);
            while d > 0 { match self.t.get(k) { Some(Tok::Op("(" | "[" | "{")) => d += 1, Some(Tok::Op(")" | "]" | "}")) => d -= 1, None => return Err("kurung belum ditutup".into()), _ => {} } k += 1; }
            if matches!(self.t.get(k), Some(Tok::Id(w)) if w == "in") {
                let mut pat = vec![];
                loop {
                    let next = self.t.get(self.i + 1);
                    match (self.peek().cloned(), next) {
                        (Some(Tok::Id(n)), Some(Tok::Op("," | ")"))) => { self.i += 1; pat.push(if n == "_" { Pat::Any } else if let Some(s) = self.slot(&n) { Pat::Is(Ast::Loc(s)) } else { Pat::New(self.fresh(&n)?) }); }
                        _ => { let e = self.expr()?; pat.push(Pat::Is(e)); }
                    }
                    if self.eat(")") { break; }
                    self.need(",")?;
                }
                self.i += 1; // in
                return Ok(Bind { pat: Some(pat), set: Some(self.set()?), count: None });
            }
            self.i = st;
        }
        if let (Some(Tok::Id(n)), Some(Tok::Id(w))) = (self.peek().cloned(), self.t.get(self.i + 1)) {
            if w == "in" {
                self.i += 2;
                if self.slot(&n).is_some() { return Err(format!("indeks '{}' sudah dipakai di luar; pakai nama lain", n)); }
                let set = self.set()?;
                let pat = if n == "_" { Pat::Any } else { Pat::New(self.fresh(&n)?) };
                return Ok(Bind { pat: Some(vec![pat]), set: Some(set), count: None });
            }
        }
        let stop = |p: &Self| matches!(p.peek(), Some(Tok::Op("," | "|" | "]" | "}")));
        let count = self.expr().ok().filter(|_| stop(self)).map(|e| (e, self.i));
        self.i = st;
        let set = self.set().map(|s| (s, self.i, stop(self)));
        match (set, count) {
            (Ok((s, i, true)), c) => { self.i = i; Ok(Bind { pat: None, set: Some(s), count: c.map(|c| c.0) }) }
            (_, Some((e, i))) => { self.i = i; Ok(Bind { pat: None, set: None, count: Some(e) }) }
            (Err(e), _) => Err(e),
            _ => Err(format!("daftar indeks tidak dikenal di dekat {}", self.peek().map(show).unwrap_or_default())),
        }
    }

    fn done(&self) -> Result<(), String> {
        if self.i < self.t.len() { Err(format!("sisa tulisan tidak dikenal: {}", show(&self.t[self.i]))) } else { Ok(()) }
    }
}

fn show(t: &Tok) -> String { match t { Tok::Num(v) => format!("'{}'", v), Tok::Id(n) => format!("'{}'", n), Tok::Text(s) => format!("\"{}\"", s), Tok::Op(o) => format!("'{}'", o) } }

pub fn parse_expr(t: &[Tok], scope: &[String]) -> Result<Ast, String> {
    let mut p = P::new(t, scope);
    let e = p.expr()?;
    p.done()?;
    Ok(e)
}

fn own_name(n: &str, what: &str) -> Result<(), String> {
    if (n != "T" && FUNCS.contains(&n)) || SETFN.contains(&n) || REDS.contains(&n) || n == "if" { return Err(format!("nama {} '{}' bentrok dengan fungsi", what, n)); }
    Ok(())
}

fn parse_var(t: &[Tok], line: usize) -> Result<VarDecl, String> {
    let mut p = P::new(t, &[]);
    let name = match p.peek() { Some(Tok::Id(n)) => n.clone(), _ => return Err("format: var nama[ukuran] in lo..hi".into()) };
    p.i += 1;
    if RESERVED.contains(&name.as_str()) { return Err(format!("nama variabel '{}' sudah dipakai untuk hasil solusi", name)); }
    own_name(&name, "variabel")?;
    let over = if p.eat("[") { if p.eat("]") { None } else { Some(p.over("]")?) } } else { None };
    let shape = match &over { Some(o) if o.cond.is_none() && o.binds.iter().all(|b| b.count.is_some()) => o.binds.iter().map(|b| b.count.clone().unwrap()).collect(), _ => vec![] };
    let mut v = VarDecl { name, line, over, shape, lo: None, hi: None, int: false, semi: false, sym: false, unit: None };
    while let Some(tk) = p.peek().cloned() {
        p.i += 1;
        match tk {
            Tok::Id(k) if k == "binary" => { v.int = true; v.lo = Some(Ast::Num(0.0)); v.hi = Some(Ast::Num(1.0)); }
            Tok::Id(k) if k == "integer" => v.int = true,
            Tok::Id(k) if k == "semi" => v.semi = true,
            Tok::Id(k) if k == "symmetric" => v.sym = true,
            Tok::Id(k) if k == "unit" => match p.peek().cloned() { Some(Tok::Text(u)) => { p.i += 1; v.unit = Some(u); } _ => return Err("format: unit \"MW\"".into()) },
            Tok::Id(k) if k == "in" => { v.lo = Some(p.expr()?); p.need("..")?; v.hi = Some(p.expr()?); }
            Tok::Op(">=") => v.lo = Some(p.expr()?),
            Tok::Op("<=") => v.hi = Some(p.expr()?),
            t => return Err(format!("deklarasi var tidak dikenal di dekat {}", show(&t))),
        }
    }
    if v.semi && (v.lo.is_none() || v.hi.is_none()) { return Err(format!("var {}: 'semi' butuh batas, mis. var {} semi in 10..50 (nilainya 0 atau di antara 10 dan 50)", v.name, v.name)); }
    Ok(v)
}

fn parse_set(t: &[Tok]) -> Result<Prep, String> {
    let mut p = P::new(t, &[]);
    let Some(Tok::Id(name)) = p.peek().cloned() else { return Err("format: set Nama = 1..n".into()) };
    p.i += 1;
    own_name(&name, "himpunan")?;
    let over = if p.eat("[") { Some(p.over("]")?) } else { None };
    let within = if p.word("in") { Some(p.set()?) } else { None };
    let def = if p.eat("=") { Some(p.set()?) } else { None };
    p.done()?;
    if over.is_some() && def.is_none() { return Err(format!("set {}[...] butuh isi, mis. set {}[n in N] = {{m for (n, m) in Saluran}}", name, name)); }
    Ok(Prep::Set { name, over, within, def })
}

fn parse_param(t: &[Tok]) -> Result<Prep, String> {
    let mut p = P::new(t, &[]);
    let Some(Tok::Id(name)) = p.peek().cloned() else { return Err("format: param nama[g in G] = data".into()) };
    p.i += 1;
    own_name(&name, "param")?;
    let over = if p.eat("[") { Some(p.over("]")?) } else { None };
    let (mut def, mut table, mut default, mut unit) = (None, false, None, None);
    loop {
        if p.eat("=") { def = Some(p.expr()?); }
        else if p.word("from") { def = Some(p.expr()?); table = true; }
        else if p.word("default") { default = Some(p.expr()?); }
        else if p.word("unit") { match p.peek().cloned() { Some(Tok::Text(u)) => { p.i += 1; unit = Some(u); } _ => return Err("format: unit \"MW\"".into()) } }
        else { break; }
    }
    p.done()?;
    Ok(Prep::Param { name, over, def, table, default, unit })
}

/// Pecah `e0 op e1 op e2` pada kedalaman kurung nol.
fn parse_chain(t: &[Tok], scope: &[String]) -> Result<Chain, String> {
    let (mut parts, mut start, mut op, mut d) = (Vec::new(), 0, "", 0);
    for (i, k) in t.iter().enumerate() {
        match k {
            Tok::Op("(" | "[" | "{") => d += 1,
            Tok::Op(")" | "]" | "}") => d -= 1,
            Tok::Op(o @ ("<=" | ">=" | "==" | "<<" | ">>")) if d == 0 => { parts.push((op, parse_expr(&t[start..i], scope)?)); op = o; start = i + 1; }
            Tok::Op("<" | ">" | "!=") if d == 0 => return Err("kendala memakai <=, >=, atau == (tanda < , > , != hanya untuk syarat data)".into()),
            Tok::Op("=") if d == 0 => return Err("kendala memakai '==' untuk sama dengan".into()),
            _ => {}
        }
    }
    parts.push((op, parse_expr(&t[start..], scope)?));
    if parts.len() < 2 { return Err("kendala harus memuat <=, >=, atau == (<< dan >> untuk matriks definit)".into()); }
    let first = parts.remove(0).1;
    Ok((first, parts))
}

/// Posisi token `hit` pertama pada kedalaman kurung nol.
fn top(t: &[Tok], hit: impl Fn(&Tok) -> bool) -> Option<usize> {
    let mut d = 0;
    for (i, k) in t.iter().enumerate() {
        match k { Tok::Op("(" | "[" | "{") => d += 1, Tok::Op(")" | "]" | "}") => d -= 1, _ => {} }
        if d == 0 && hit(k) { return Some(i); }
    }
    None
}

fn set_ids(s: &SetAst, out: &mut BTreeSet<String>) {
    match s {
        SetAst::Id(n) => { out.insert(n.clone()); }
        SetAst::Of(a) => idents(a, out),
        SetAst::Idx(n, v) => { out.insert(n.clone()); v.iter().for_each(|x| idents(x, out)); }
        SetAst::Range(a, b, c) => { idents(a, out); idents(b, out); if let Some(c) = c { idents(c, out); } }
        SetAst::List(v) => v.iter().flatten().for_each(|x| idents(x, out)),
        SetAst::Comp(o, e) => { over_ids(o, out); e.iter().flatten().for_each(|x| idents(x, out)); }
        SetAst::Op(_, a, b) => { set_ids(a, out); set_ids(b, out); }
    }
}
fn over_ids(o: &Over, out: &mut BTreeSet<String>) {
    for b in &o.binds {
        if let Some(s) = &b.set { set_ids(s, out); }
        if let Some(c) = &b.count { idents(c, out); }
        for p in b.pat.iter().flatten() { if let Pat::Is(e) = p { idents(e, out); } }
    }
    if let Some(c) = &o.cond { idents(c, out); }
}

fn idents(a: &Ast, out: &mut BTreeSet<String>) {
    match a {
        Ast::Num(_) => {}
        Ast::Id(n) => { out.insert(n.clone()); }
        Ast::Neg(x) => idents(x, out),
        Ast::Bin(_, x, y) => { idents(x, out); idents(y, out); }
        Ast::Call(_, v) => v.iter().for_each(|x| idents(x, out)),
        Ast::Index(x, v) => { idents(x, out); v.iter().for_each(|x| idents(x, out)); }
        Ast::Text(_) | Ast::Loc(_) => {}
        Ast::Red(_, o, x) => { over_ids(o, out); idents(x, out); }
        Ast::Cmp(_, x, y) | Ast::And(x, y) | Ast::Or(x, y) | Ast::Else(x, y) => { idents(x, out); idents(y, out); }
        Ast::Not(x) => idents(x, out),
        Ast::Block(r) => r.iter().flatten().for_each(|x| idents(x, out)),
        Ast::If(c, x, y) => { idents(c, out); idents(x, out); idents(y, out); }
        Ast::Mem(v, s) | Ast::SetFn(_, s, v) => { set_ids(s, out); v.iter().for_each(|x| idents(x, out)); }
    }
}

/// Gabungkan baris yang belum selesai: kurung masih terbuka, atau berakhir/berawal dengan operator.
pub fn join(lines: &[(usize, String)]) -> Result<Vec<(usize, String)>, String> {
    let depth = |s: &str| { let (mut d, mut q) = (0i32, false); for c in s.chars() { match c { '"' => q = !q, '(' | '[' | '{' if !q => d += 1, ')' | ']' | '}' if !q => d -= 1, _ => {} } } d };
    let tail = |s: &str| { let s = s.trim_end(); ["+", "-", "*", "/", ",", "=", "<=", ">=", "<<", ">>", "|", "->", "]:"].iter().any(|e| s.ends_with(e)) || [" or", " and", " else"].iter().any(|e| s.ends_with(e)) };
    let head = |s: &str| ["+", "*", "/", "<=", ">=", "<<", ">>", "==", "->", "|", ")", "]", "}"].iter().any(|e| s.starts_with(e)) || ["or ", "and ", "else "].iter().any(|e| s.starts_with(e));
    let mut out: Vec<(usize, String)> = Vec::new();
    let mut d = 0;
    for (n, l) in lines {
        match out.last_mut() {
            Some(p) if d > 0 || tail(&p.1) || head(l) => { p.1.push(' '); p.1.push_str(l); }
            _ => { d = 0; out.push((*n, l.clone())); }
        }
        d += depth(l);
    }
    if d > 0 { return Err(format!("baris {}: kurung belum ditutup", out.last().unwrap().0)); }
    Ok(out)
}

/// Mengurai baris-baris isi blok. `lines` berisi (nomor baris, teks tanpa komentar).
pub fn parse_model(name: &str, lines: &[(usize, String)]) -> Result<Template, String> {
    let book = super::paper::rewrite(name, lines)?;
    let paper = book.is_some();
    let lines = book.as_deref().unwrap_or(lines);
    let mut up = Section::default();
    let mut mid: Option<Section> = None;
    let mut low: Option<Section> = None;
    let mut cur = 0;
    let mut ncon = 0;
    let mut prep: Vec<(usize, Prep)> = Vec::new();
    let mut seen: BTreeSet<String> = BTreeSet::new();
    for (ln, line) in &join(lines).map_err(|e| format!("model {}, {}", name, e))? {
        let ln = *ln;
        let at = |e: String| format!("model {}, baris {}: {}", name, ln, e);
        match line.trim_end_matches(':').trim() {
            "upper" | "leader" => { cur = 0; continue; }
            "middle" | "attacker" => { cur = 1; mid.get_or_insert_with(Section::default); continue; }
            "lower" | "follower" => { cur = 2; low.get_or_insert_with(Section::default); continue; }
            "subject to" | "st" | "s.t." => continue,
            _ => {}
        }
        let s = match cur { 0 => &mut up, 1 => mid.as_mut().unwrap(), _ => low.as_mut().unwrap() };
        let mut over: Option<Over> = None;
        let mut scope: Vec<String> = vec![];
        // [label:] di depan kendala
        let (mut label, body) = match line.split_once(':') {
            Some((l, r)) if !l.trim().is_empty() && l.trim().chars().all(|c| c.is_ascii_alphanumeric() || c == '_') => (Some(l.trim().to_string()), r),
            _ => (None, line.as_str()),
        };
        // `min: ...` sama dengan `min ...`
        let named = matches!(label.as_deref(), Some("min" | "max" | "minimize" | "maximize"));
        let body = if named { label = None; line.as_str() } else { body };
        let all = lex(body).map_err(at)?;
        let mut toks = &all[..];
        let second = toks.get(1);
        // Baris yang hanya memuat data
        match toks.first() {
            Some(Tok::Id(k)) if k == "set" && label.is_none() && matches!(second, Some(Tok::Id(_))) => { prep.push((ln, parse_set(&toks[1..]).map_err(at)?)); continue; }
            Some(Tok::Id(k)) if k == "param" && label.is_none() && matches!(second, Some(Tok::Id(_))) => { prep.push((ln, parse_param(&toks[1..]).map_err(at)?)); continue; }
            Some(Tok::Id(k)) if k == "check" && label.is_none() && !matches!(second, None | Some(Tok::Op("=" | ":"))) => {
                let mut p = P::new(&toks[1..], &[]);
                let o = if p.eat("[") { let o = p.over("]").map_err(at)?; p.eat(":"); Some(o) } else { None };
                let c = p.cond().map_err(at)?;
                p.done().map_err(at)?;
                prep.push((ln, Prep::Check { over: o, cond: c, text: body.trim()["check".len()..].trim().to_string() }));
                continue;
            }
            Some(Tok::Id(k)) if k == "start" && label.is_none() && matches!(second, Some(Tok::Id(_))) => {
                let mut p = P::new(&toks[1..], &[]);
                let Some(Tok::Id(n)) = p.peek().cloned() else { unreachable!() };
                p.i += 1;
                let mut o = if p.eat("[") { Some(p.over("]").map_err(at)?) } else { None };
                // start x[1] = 5: angka di sini adalah label, bukan ukuran
                for b in o.iter_mut().flat_map(|o| &mut o.binds) { if b.set.is_none() { if let Some(e) = b.count.take() { b.set = Some(SetAst::List(vec![vec![e]])); } } }
                p.need("=").map_err(at)?;
                let e = p.expr().map_err(at)?;
                p.done().map_err(at)?;
                prep.push((ln, Prep::Start { name: n, over: o, e }));
                continue;
            }
            _ => {}
        }
        // nama[t in T | syarat]:  atau  nama[t in T] = ekspresi
        let open = match (toks.first(), second) { (Some(Tok::Op("[")), _) => Some(0), (Some(Tok::Id(_)), Some(Tok::Op("["))) => Some(1), _ => None };
        let mut indexed_let = None;
        if let (Some(o), None) = (open, &label) {
            let (mut d, mut j) = (0, o);
            while j < toks.len() { match toks[j] { Tok::Op("(" | "[" | "{") => d += 1, Tok::Op(")" | "]" | "}") => d -= 1, _ => {} } j += 1; if d == 0 { break; } }
            let after = toks.get(j);
            if matches!(after, Some(Tok::Op(":" | "="))) {
                let mut p = P::new(&toks[o + 1..j], &[]);
                over = Some(p.over("]").map_err(at)?);
                scope = p.scope;
                let nm = if let (1, Tok::Id(n)) = (o, &toks[0]) { Some(n.clone()) } else { None };
                if after == Some(&Tok::Op(":")) { label = Some(nm.unwrap_or_else(|| { ncon += 1; format!("c{}", ncon) })); } else { indexed_let = Some(nm.ok_or_else(|| at("format: nama[i in I] = ekspresi".into()))?); }
                toks = &toks[j + 1..];
            } else if o == 1 && toks[2..j.max(3) - 1].iter().any(|t| matches!(t, Tok::Id(w) if w == "in")) && !matches!(&toks[0], Tok::Id(n) if REDS.contains(&n.as_str())) {
                return Err(at("sesudah nama[indeks] harus ada ':' (kendala) atau '=' (ekspresi)".into()));
            }
        }
        if let Some(n) = indexed_let {
            own_name(&n, "ekspresi").map_err(at)?;
            prep.push((ln, Prep::Dom { name: n.clone(), over: over.clone().unwrap(), shape: vec![] }));
            s.stmts.push(Stmt::Let { name: n, line: ln, over, e: parse_expr(toks, &scope).map_err(at)? });
            continue;
        }
        let objective = |k: &str| matches!(k, "min" | "max" | "minimize" | "maximize") && over.is_none()
            && !(matches!(toks.get(1), Some(Tok::Op("[" | "("))) && top(toks, |t| matches!(t, Tok::Op("<=" | ">=" | "==" | "<<" | ">>"))).is_some());
        match toks.first() {
            Some(Tok::Id(k)) if k == "var" && over.is_none() => {
                let v = parse_var(&toks[1..], ln).map_err(at)?;
                if let Some(o) = &v.over { prep.push((ln, Prep::Dom { name: v.name.clone(), over: o.clone(), shape: v.shape.clone() })); }
                s.vars.push(v);
            }
            Some(Tok::Id(k)) if k == "let" && over.is_none() => match (toks.get(1), toks.get(2)) {
                (Some(Tok::Id(n)), Some(Tok::Op("="))) => { let e = parse_expr(&toks[3..], &[]).map_err(at)?; prep.push((ln, Prep::Let { name: n.clone(), e: e.clone() })); s.stmts.push(Stmt::Let { name: n.clone(), line: ln, over: None, e }) }
                _ => return Err(at("format: nama = ekspresi".into())),
            },
            // `let` boleh dihilangkan
            Some(Tok::Id(n)) if label.is_none() && matches!(toks.get(1), Some(Tok::Op("="))) => { let e = parse_expr(&toks[2..], &[]).map_err(at)?; prep.push((ln, Prep::Let { name: n.clone(), e: e.clone() })); s.stmts.push(Stmt::Let { name: n.clone(), line: ln, over: None, e }) }
            Some(Tok::Id(k)) if objective(k) => {
                if s.obj.is_some() || s.worst { return Err(at("hanya boleh satu fungsi tujuan per level".into())); }
                s.max = k.starts_with("max");
                let e = if toks.get(1) == Some(&Tok::Op(":")) { &toks[2..] } else { &toks[1..] };
                if matches!(e, [Tok::Id(w)] if w == "worst_case") {
                    if cur != 1 || !s.max { return Err(at("'max worst_case' hanya untuk level middle".into())); }
                    s.worst = true;
                } else {
                    s.obj = Some(parse_expr(e, &[]).map_err(at)?);
                }
            }
            _ => {
                // [y == 1 ->] e0 op e1 [op e2] [or ...] [soft biaya]
                let label = label.unwrap_or_else(|| { ncon += 1; format!("c{}", ncon) });
                if over.is_some() && !seen.insert(label.clone()) { return Err(at(format!("nama kendala '{}' dipakai dua kali", label))); }
                let mut soft = None;
                if let Some(i) = top(toks, |t| matches!(t, Tok::Id(w) if w == "soft")) { soft = Some(parse_expr(&toks[i + 1..], &scope).map_err(at)?); toks = &toks[..i]; }
                let mut when = None;
                if let Some(i) = top(toks, |t| *t == Tok::Op("->")) {
                    let (a, r) = parse_chain(&toks[..i], &scope).map_err(|_| at("syarat '->' ditulis: variabel_biner == 1 -> kendala".into()))?;
                    match r[..] { [("==", Ast::Num(v))] if v == 0.0 || v == 1.0 => when = Some((a, v)), _ => return Err(at("syarat '->' ditulis: variabel_biner == 1 -> kendala (atau == 0)".into())) }
                    toks = &toks[i + 1..];
                }
                let mut parts = vec![];
                loop {
                    let k = top(toks, |t| matches!(t, Tok::Id(w) if w == "or"));
                    parts.push(parse_chain(&toks[..k.unwrap_or(toks.len())], &scope).map_err(at)?);
                    match k { Some(k) => toks = &toks[k + 1..], None => break }
                }
                if let Some(o) = &over { prep.push((ln, Prep::Con { over: o.clone() })); }
                let (first, rest) = parts.remove(0);
                s.stmts.push(Stmt::Con { label, line: ln, over, first, rest, alts: parts, when, soft });
            }
        }
    }
    let levels: Vec<Section> = match (mid, low) {
        (None, None) => vec![up],
        (None, Some(l)) => vec![up, l],
        (Some(m), Some(l)) => vec![up, m, l],
        (Some(_), None) => return Err(format!("model {}: level middle butuh level lower", name)),
    };
    if levels.len() == 2 && (levels[0].obj.is_none() || levels[1].obj.is_none()) {
        return Err(format!("model {}: bi-level butuh fungsi tujuan di upper dan lower", name));
    }
    if levels.len() == 3 {
        if !levels[1].worst { return Err(format!("model {}: level middle pada tri-level ditulis 'max worst_case'", name)); }
        if levels[2].obj.is_none() || levels[0].max || levels[2].max {
            return Err(format!("model {}: tri-level memakai bentuk min (upper) - max worst_case (middle) - min (lower)", name));
        }
    }

    let mut own: BTreeSet<String> = BTreeSet::new();
    let mut used: BTreeSet<String> = BTreeSet::new();
    // `set G = G` dan `param b[G]` mengambil data program yang bernama sama
    let mut force: BTreeSet<String> = BTreeSet::new();
    for (ln, p) in &prep {
        let mut ids = BTreeSet::new();
        let mut decl = None;
        match p {
            Prep::Set { name, over, within, def } => { over.iter().for_each(|o| over_ids(o, &mut ids)); within.iter().chain(def).for_each(|s| set_ids(s, &mut ids)); if def.is_none() { ids.insert(name.clone()); } decl = Some(name); }
            Prep::Param { name, over, def, default, .. } => { over.iter().for_each(|o| over_ids(o, &mut ids)); def.iter().chain(default).for_each(|e| idents(e, &mut ids)); if def.is_none() { ids.insert(name.clone()); } decl = Some(name); }
            Prep::Check { over, cond, .. } => { over.iter().for_each(|o| over_ids(o, &mut ids)); idents(cond, &mut ids); }
            Prep::Dom { over, .. } | Prep::Con { over } => over_ids(over, &mut ids),
            Prep::Start { over, e, .. } => { over.iter().for_each(|o| over_ids(o, &mut ids)); idents(e, &mut ids); }
            Prep::Let { .. } => {}
        }
        if let Some(n) = decl {
            if ids.contains(n) && !own.contains(n) { force.insert(n.clone()); }
            if !own.insert(n.clone()) { return Err(format!("model {}, baris {}: '{}' dideklarasikan dua kali", name, ln, n)); }
        }
        used.extend(ids);
    }
    for s in &levels {
        for v in &s.vars {
            if !own.insert(v.name.clone()) { return Err(format!("model {}: variabel '{}' dideklarasikan dua kali", name, v.name)); }
            v.lo.iter().chain(&v.hi).for_each(|a| idents(a, &mut used));
        }
        for st in &s.stmts {
            match st {
                Stmt::Let { name, e, .. } => { idents(e, &mut used); own.insert(name.clone()); }
                Stmt::Con { first, rest, alts, when, soft, .. } => {
                    for (f, r) in std::iter::once((first, rest)).chain(alts.iter().map(|a| (&a.0, &a.1))) { idents(f, &mut used); r.iter().for_each(|r| idents(&r.1, &mut used)); }
                    when.iter().map(|w| &w.0).chain(soft).for_each(|e| idents(e, &mut used));
                }
            }
        }
        if let Some(o) = &s.obj { idents(o, &mut used); }
    }
    if levels.iter().all(|s| s.vars.is_empty()) { return Err(format!("model {}: belum ada 'var'", name)); }
    let captures = used.difference(&own).cloned().chain(force).collect::<BTreeSet<_>>().into_iter().collect();
    Ok(Template { name: name.to_string(), levels, prep, captures, paper })
}
