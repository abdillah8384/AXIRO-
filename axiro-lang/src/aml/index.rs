//! Evaluasi himpunan, indeks, syarat, dan jumlah berindeks di dalam blok model.
//!
//! Ekspresi berindeks ditumpuk langsung menjadi daftar suku (kolom, koefisien), jadi model besar dan
//! jarang dibangun tanpa pernah menulis matriks penuhnya.

use std::sync::Arc;

use super::dsl::{Ast, Bind, Over, Pat, Prep, SetAst, Template};
use super::funs::Fun;
use super::expr::{Ctx, V, NOT_KKT};
use super::program::Lin;
use super::sets::{is_text, number, tuple, word, Cell, Dom, Key, Set, World, LIMIT, NONE};
use crate::tensor::Tensor;

type R<T> = Result<T, String>;
type Terms = Vec<(usize, f64)>;

/// Himpunan asal sebuah label, untuk menentukan posisinya di array data tanpa label.
pub enum Root { No, Slot(usize), Own(Option<Arc<Set>>) }
pub enum Place { At(usize), Out(String), Member(bool) }
/// Nilai di sisi syarat: angka atau label.
enum Side { Num(f64), Key(Key) }

fn uses(a: &Ast, hit: &mut dyn FnMut(&str) -> bool) -> bool {
    match a {
        Ast::Num(_) | Ast::Text(_) | Ast::Loc(_) => false,
        Ast::Id(n) => hit(n),
        Ast::Neg(x) | Ast::Not(x) => uses(x, hit),
        Ast::Bin(_, x, y) | Ast::Cmp(_, x, y) | Ast::And(x, y) | Ast::Or(x, y) | Ast::Else(x, y) => uses(x, hit) || uses(y, hit),
        Ast::Call(_, v) => v.iter().any(|x| uses(x, hit)),
        Ast::Index(x, v) => uses(x, hit) || v.iter().any(|x| uses(x, hit)),
        _ => true,
    }
}
fn moving(a: &Ast) -> bool {
    match a {
        Ast::Num(_) | Ast::Text(_) | Ast::Id(_) => false,
        Ast::Neg(x) | Ast::Not(x) => moving(x),
        Ast::Bin(_, x, y) | Ast::Cmp(_, x, y) => moving(x) || moving(y),
        Ast::Call(_, v) => v.iter().any(moving),
        Ast::Index(x, v) => moving(x) || v.iter().any(moving),
        _ => true,
    }
}
/// Himpunan yang isinya tidak bergantung pada indeks lain.
fn still(s: &SetAst) -> bool {
    match s {
        SetAst::Id(_) => true,
        SetAst::Of(a) => !moving(a),
        SetAst::Idx(_, v) => !v.iter().any(moving),
        SetAst::Range(a, b, c) => !moving(a) && !moving(b) && !c.as_ref().is_some_and(|c| moving(c)),
        SetAst::List(v) => !v.iter().flatten().any(moving),
        SetAst::Comp(..) => false,
        SetAst::Op(_, a, b) => still(a) && still(b),
    }
}

fn as_set(a: &Ast) -> Option<SetAst> {
    match a { Ast::Id(n) => Some(SetAst::Id(n.clone())), Ast::Bin(o @ ("*" | "+" | "-"), l, r) => Some(SetAst::Op(o, Box::new(as_set(l)?), Box::new(as_set(r)?))), _ => None }
}

impl Ctx {
    pub fn unknown(&self, n: &str) -> String {
        if let Some(s) = self.world.sets.get(n) { return format!("'{}' adalah himpunan {}, bukan angka; pakai card({}) atau indeks 'i in {}'", n, s.show(), n, n); }
        if self.world.raw.contains_key(n) { return format!("'{}' memuat teks; pakai lewat 'set' atau 'param'", n); }
        let near = self.env.keys().chain(self.world.sets.keys()).filter(|k| !k.starts_with('#') && k.eq_ignore_ascii_case(n)).min();
        match near { Some(k) => format!("'{}' tidak dikenal di dalam model (maksud Anda '{}'?)", n, k), None => format!("'{}' tidak dikenal di dalam model", n) }
    }

    // --- label dan posisi ---

    pub fn key(&mut self, a: &Ast) -> R<(Key, Root)> {
        Ok(match a {
            Ast::Loc(i) => (self.loc[*i], Root::Slot(*i)),
            Ast::Text(k) => (*k, Root::No),
            Ast::Num(v) => (number(*v).ok_or_else(|| format!("indeks {} bukan bilangan bulat", v))?, Root::No),
            Ast::Bin(o @ ("+" | "-"), x, y) => {
                let ((p, rp), (q, rq)) = (self.key(x)?, self.key(y)?);
                let r = if matches!(rp, Root::No) { rq } else { rp };
                if p == NONE || q == NONE { return Ok((NONE, r)); }
                if is_text(p) || is_text(q) { return Err(format!("label \"{}\" berupa teks, tidak bisa digeser dengan + atau -; pakai next(T, t) atau prev(T, t)", word(if is_text(p) { p } else { q }))); }
                (if *o == "+" { p + q } else { p - q }, r)
            }
            Ast::SetFn(f, s, v) if !matches!(*f, "card" | "ord") => {
                let set = self.set(s)?;
                if set.arity > 1 { return Err(format!("{}() hanya untuk himpunan label tunggal", f)); }
                let n = set.len() as i64;
                let p = match *f {
                    "first" => 0,
                    "last" => n - 1,
                    _ => {
                        let (k, _) = self.key(&v[0])?;
                        let i = set.find1(k).ok_or_else(|| format!("{}(): {} bukan anggota {}", f, word(k), set.show()))? as i64;
                        let d = match v.get(1) { Some(e) => self.key(e)?.0, None => 1 };
                        match *f { "prev" => i - d, "next" => i + d, _ => (i + d).rem_euclid(n) }
                    }
                };
                let k = if p >= 0 && p < n { set.get(p as usize)[0] } else { NONE };
                (k, Root::Own(set.root(0)))
            }
            _ => match self.side(a)? {
                Side::Key(k) => (k, Root::No),
                Side::Num(v) => (number(v).ok_or_else(|| format!("indeks {} bukan bilangan bulat", v))?, Root::No),
            },
        })
    }

    /// Posisi `nama[indeks]` di dalam datanya.
    pub fn place(&mut self, n: &str, ix: &[Ast]) -> R<Place> {
        let mut ks = std::mem::take(&mut self.buf);
        ks.clear();
        let world = self.world.clone();
        if let Some(d) = world.doms.get(n) {
            for a in ix { let k = self.key(a)?.0; ks.push(k); }
            if ks.len() != d.arity { return Err(format!("'{}' punya {} indeks, tetapi ditulis dengan {}", n, d.arity, ks.len())); }
            let p = d.find(&ks);
            let r = match p { Some(p) => Place::At(p), None => Place::Out(self.outside(n, d, &ks)) };
            self.buf = ks;
            return Ok(r);
        }
        if let Some(s) = world.sets.get(n) {
            for a in ix { let k = self.key(a)?.0; ks.push(k); }
            if ks.len() != s.arity && !s.is_empty() { return Err(format!("anggota himpunan '{}' terdiri dari {} label, tetapi ditulis dengan {}", n, s.arity, ks.len())); }
            let r = Place::Member(s.find(&ks).is_some());
            self.buf = ks;
            return Ok(r);
        }
        // Data tanpa label: posisi mulai dari 0, atau urutan label di himpunannya
        let dims = match (world.dims.get(n), self.env.get(n)) {
            (Some(d), _) => d.clone(),
            (_, Some(V::K(t))) => vec![t.rows, t.cols],
            (_, Some(V::A { r, c, .. })) => vec![*r, *c],
            _ => return Err(self.unknown(n)),
        };
        let total: usize = dims.iter().product();
        let flat: Vec<usize> = if ix.len() == dims.len() { dims.clone() }
            else if ix.len() == 1 && dims.iter().filter(|d| **d != 1).count() <= 1 { vec![total] }
            else { return Err(format!("indeks tidak cocok: '{}' berukuran {}, tetapi ditulis dengan {} indeks", n, size(&dims), ix.len())) };
        let mut p = 0;
        for (a, d) in ix.iter().zip(&flat) {
            let (k, root) = self.key(a)?;
            let set = match root { Root::No => None, Root::Slot(i) => { let r = self.root[i].clone(); if r.is_none() { return Err(format!("posisi label {} di '{}' tidak dapat ditentukan; beri label dengan 'param {}[...] = {}'", word(k), n, n, n)); } r } Root::Own(s) => s };
            let i = match set {
                Some(s) if !s.natural() && !self.world.paper => {
                    if s.len() != *d { return Err(format!("'{}' berukuran {}, tetapi himpunan {} punya {} anggota; beri label dengan 'param {}[...] = {}'", n, size(&dims), s.show(), s.len(), n, n)); }
                    match s.find1(k) { Some(i) => i, None => return Ok(Place::Out(format!("{}[{}]: {} di luar himpunan {}. Batasi dengan syarat '| ...' atau tulis '{}[...] else 0'", n, word(k), word(k), s.show(), n))) }
                }
                _ if is_text(k) => return Err(format!("'{}' tidak berlabel, jadi tidak bisa diindeks dengan \"{}\"; tulis 'param {}[...] = {}'", n, word(k), n, n)),
                _ if k < 0 || k as usize >= *d => return Ok(Place::Out(format!("indeks di luar ukuran: {}[{}], ukuran {}", n, word(k), size(&dims)))),
                _ => k as usize,
            };
            p = p * d + i;
        }
        self.buf = ks;
        Ok(Place::At(p))
    }

    fn outside(&self, n: &str, d: &Dom, k: &[Key]) -> String {
        let mut a = 0;
        for s in &d.sets {
            let t = &k[a..a + s.arity];
            if s.find(t).is_none() { return format!("{}[{}]: {} di luar himpunan {}. {}", n, tuple(k), tuple(t), s.show(), if self.world.paper { format!("Batasi indeksnya di akhir baris, misalnya `for i {}`", if t[0] < 0 { ">= 1".to_string() } else { format!("< {}", s.len()) }) } else { format!("Batasi dengan syarat '| ...' atau tulis '{}[...] else 0'", n) }); }
            a += s.arity;
        }
        format!("{}[{}] tidak ada karena syarat pada deklarasinya. Tulis '{}[...] else 0' bila memang boleh kosong", n, tuple(k), n)
    }

    // --- himpunan ---

    pub fn set(&mut self, s: &SetAst) -> R<Arc<Set>> {
        Ok(match s {
            SetAst::Id(n) => match self.world.sets.get(n) {
                Some(s) => s.clone(),
                None if self.world.fam.contains_key(n) => return Err(format!("himpunan '{}' berindeks; tulis {}[...]", n, n)),
                None => {
                    let known = self.env.contains_key(n) || self.world.raw.contains_key(n);
                    return Err(match self.env.get(n) { Some(V::K(t)) if t.data.len() == 1 => format!("'{}' adalah angka, bukan himpunan; tulis 1..{}", n, n), _ if known => format!("'{}' belum menjadi himpunan; tambahkan baris 'set {}'", n, n), _ => format!("himpunan '{}' tidak dikenal", n) });
                }
            },
            SetAst::Of(a) => {
                let bad = |v: f64| if v >= 0.0 && v.fract() == 0.0 && v <= LIMIT as f64 { Ok(v as i64) } else { Err(format!("isi himpunan indeks harus bilangan bulat >= 0, bukan {}", v)) };
                let list = match &**a { Ast::Id(n) => match self.env.get(n) { Some(V::K(t)) if t.data.len() > 1 => Some(t.data.to_vec()), _ => None }, _ => None };
                let k: Vec<Key> = match list { Some(l) => l.into_iter().map(bad).collect::<R<_>>()?, None => (0..bad(self.num(a)?.ok_or("ukuran himpunan harus angka")?)?).collect() };
                Arc::new(Set::new(1, k, vec![]))
            }
            SetAst::Idx(n, v) => {
                let mut k = vec![];
                for a in v { k.push(self.key(a)?.0); }
                let Some(f) = self.world.fam.get(n) else { return Err(format!("himpunan berindeks '{}' tidak dikenal", n)) };
                if k.len() != f.0 { return Err(format!("himpunan '{}' punya {} indeks, tetapi ditulis dengan {}", n, f.0, k.len())); }
                match f.2.get(&k[..]) { Some(s) => s.clone(), None => Arc::new(Set::new(f.1, vec![], vec![])) }
            }
            SetAst::Range(a, b, by) => {
                // `N * 1..3` terbaca (N * 1)..3; kembalikan ke hasil kali himpunan bila N memang himpunan
                let w = self.world.clone();
                let named = |e: &Ast| uses(e, &mut |n| w.sets.contains_key(n));
                if let Ast::Bin(o @ ("*" | "+" | "-"), l, r) = &**a { if named(l) { if let Some(l) = as_set(l) { return self.set(&SetAst::Op(o, Box::new(l), Box::new(SetAst::Range(r.clone(), b.clone(), by.clone())))); } } }
                if let Ast::Bin(o @ ("*" | "+" | "-"), l, r) = &**b { if named(r) { if let Some(r) = as_set(r) { return self.set(&SetAst::Op(o, Box::new(SetAst::Range(a.clone(), l.clone(), None)), Box::new(r))); } } }
                let (x, y) = (self.key(a)?.0, self.key(b)?.0);
                let d = match by { Some(e) => self.key(e)?.0, None => 1 };
                if is_text(x) || is_text(y) { return Err("rentang a..b hanya untuk bilangan bulat".into()); }
                if d == 0 { return Err("langkah rentang tidak boleh 0".into()); }
                let n = if (d > 0 && x > y) || (d < 0 && x < y) { 0 } else { ((y - x) / d + 1) as usize };
                if n > LIMIT { return Err(format!("rentang {}..{} terlalu besar", x, y)); }
                Arc::new(Set::new(1, (0..n as i64).map(|i| x + i * d).collect(), vec![]))
            }
            SetAst::List(v) => {
                let ar = v.first().map(|t| t.len()).unwrap_or(0);
                let mut k = vec![];
                for t in v { if t.len() != ar { return Err("semua anggota himpunan harus punya jumlah label yang sama".into()); } for a in t { k.push(self.key(a)?.0); } }
                Arc::new(Set::new(ar, k, vec![]))
            }
            SetAst::Comp(o, e) => {
                let (base, rb) = (self.cur.len(), self.curoot.len());
                let (mut k, mut ar, mut roots) = (vec![], 0, vec![]);
                self.each(o, &mut |c| {
                    match e {
                        None => { if ar == 0 { ar = c.cur.len() - base; roots = c.curoot[rb..].to_vec(); } k.extend_from_slice(&c.cur[base..]); }
                        Some(e) => {
                            ar = e.len();
                            for a in e { let (v, r) = c.key(a)?; if v == NONE { return Err("anggota himpunan memakai label yang tidak ada".into()); } if roots.len() < ar { roots.push(match r { Root::Slot(i) => c.root[i].clone(), Root::Own(s) => s, Root::No => None }); } k.push(v); }
                        }
                    }
                    if k.len() > LIMIT { return Err("himpunan melebihi 50 juta label".into()); }
                    Ok(true)
                })?;
                Arc::new(Set::new(ar, k, roots))
            }
            SetAst::Op(op, a, b) => {
                let (x, y) = (self.set(a)?, self.set(b)?);
                let roots = |s: &Arc<Set>| (0..s.arity).map(|c| s.root(c)).collect::<Vec<_>>();
                if *op == "*" {
                    if x.len().saturating_mul(y.len()) > LIMIT { return Err("hasil kali himpunan melebihi 50 juta anggota".into()); }
                    let mut k = Vec::with_capacity(x.len() * y.len() * (x.arity + y.arity));
                    for p in x.iter() { for q in y.iter() { k.extend_from_slice(p); k.extend_from_slice(q); } }
                    let mut r = roots(&x);
                    r.extend(roots(&y));
                    return Ok(Arc::new(Set::new(x.arity + y.arity, k, r)));
                }
                if x.arity != y.arity && !x.is_empty() && !y.is_empty() { return Err(format!("'{}' antara himpunan {} label dan {} label", op, x.arity, y.arity)); }
                let mut k: Vec<Key> = vec![];
                match *op {
                    "+" => { x.iter().chain(y.iter()).for_each(|t| k.extend_from_slice(t)); }
                    "-" => x.iter().filter(|t| y.find(t).is_none()).for_each(|t| k.extend_from_slice(t)),
                    _ => x.iter().filter(|t| y.find(t).is_some()).for_each(|t| k.extend_from_slice(t)),
                }
                let same = |a: &Option<Arc<Set>>, b: &Option<Arc<Set>>| matches!((a, b), (Some(a), Some(b)) if Arc::ptr_eq(a, b));
                let r = if *op == "+" { roots(&x).iter().zip(roots(&y)).map(|(a, b)| if same(a, &b) { b } else { None }).collect() } else { roots(&x) };
                Arc::new(Set::new(if x.is_empty() { y.arity } else { x.arity }, k, r))
            }
        })
    }

    fn bind_set(&mut self, b: &Bind) -> R<Arc<Set>> {
        let w = self.world.clone();
        let named = b.count.as_ref().is_none_or(|c| uses(c, &mut |n| w.sets.contains_key(n) || w.fam.contains_key(n)));
        match (&b.set, &b.count) {
            (Some(s), _) if named => self.set(s),
            (_, Some(c)) => match self.num(c)? {
                Some(v) if v >= 0.0 && v.fract() == 0.0 && v <= LIMIT as f64 => Ok(Arc::new(Set::new(1, (0..v as i64).collect(), vec![]))),
                Some(v) => Err(format!("ukuran harus bilangan bulat positif, bukan {}", v)),
                None => Err("ukuran harus bilangan bulat positif atau nama himpunan (tambahkan baris 'set ...' untuk daftar label)".into()),
            },
            _ => Err("himpunan indeks tidak dikenal".into()),
        }
    }

    /// Jalankan `f` untuk tiap kombinasi indeks. `f` mengembalikan `false` untuk berhenti.
    pub fn each(&mut self, o: &Over, f: &mut dyn FnMut(&mut Ctx) -> R<bool>) -> R<bool> { self.walk(o, 0, f) }

    fn put(&mut self, slot: usize, k: Key) { self.loc[slot] = k; }

    fn walk(&mut self, o: &Over, i: usize, f: &mut dyn FnMut(&mut Ctx) -> R<bool>) -> R<bool> {
        let Some(b) = o.binds.get(i) else {
            if let Some(c) = &o.cond { if !self.cond(c)? { return Ok(true); } }
            return f(self);
        };
        let set = self.bind_set(b)?;
        if set.is_empty() { return Ok(true); }
        let ar = set.arity;
        let none = vec![];
        let pat = b.pat.as_ref().unwrap_or(&none);
        if b.pat.is_some() && pat.len() != ar { return Err(format!("anggota himpunan {} terdiri dari {} label, jadi tulis ({}) in ...", set.show(), ar, (0..ar).map(|k| ["i", "j", "k", "l", "m", "n"][k % 6]).collect::<Vec<_>>().join(", "))); }
        let first = pat.iter().filter_map(|p| if let Pat::New(s) = p { Some(*s) } else { None }).min().unwrap_or(usize::MAX);
        let (mut mask, mut want, mut later) = (0u64, vec![], vec![]);
        for (c, p) in pat.iter().enumerate() {
            match p {
                Pat::New(s) => { if self.loc.len() <= *s { self.loc.resize(*s + 1, NONE); self.root.resize(*s + 1, None); } self.root[*s] = set.root(c); }
                Pat::Is(Ast::Loc(s)) if *s >= first => later.push((c, *s)),
                Pat::Is(e) if c < 64 => { mask |= 1 << c; want.push(self.key(e)?.0); }
                Pat::Is(_) => return Err("terlalu banyak label dalam satu pasangan".into()),
                Pat::Any => {}
            }
        }
        for c in 0..ar { let r = set.root(c); self.curoot.push(r); }
        let base = self.cur.len();
        let mut go = |me: &mut Ctx, k: &[Key]| -> R<bool> {
            for (c, p) in pat.iter().enumerate() { if let Pat::New(s) = p { me.put(*s, k[c]); } }
            if later.iter().any(|(c, s)| k[*c] != me.loc[*s]) { return Ok(true); }
            me.cur.truncate(base);
            me.cur.extend_from_slice(k);
            me.walk(o, i + 1, f)
        };
        let mut on = true;
        if mask == 0 { for k in set.iter() { if !go(self, k)? { on = false; break; } } }
        else { for p in set.matching(mask, &want) { if !go(self, set.get(p as usize))? { on = false; break; } } }
        self.cur.truncate(base);
        let l = self.curoot.len() - ar;
        self.curoot.truncate(l);
        Ok(on)
    }

    /// Domain sebuah deklarasi berindeks.
    pub fn dom(&mut self, o: &Over) -> R<Dom> {
        let fixed = o.binds.iter().any(|b| b.pat.iter().flatten().any(|p| matches!(p, Pat::Is(_))));
        let free: Vec<bool> = o.binds.iter().map(|b| match (&b.set, &b.count) { (Some(s), _) => still(s), (None, Some(c)) => !moving(c), _ => false }).collect();
        let mut sets = vec![];
        for (b, f) in o.binds.iter().zip(&free) { sets.push(if *f { Some(self.bind_set(b)?) } else { None }); }
        for (b, s) in o.binds.iter().zip(&sets) {
            if let (Some(p), Some(s)) = (&b.pat, s) { if p.len() != s.arity && !s.is_empty() { return Err(format!("anggota himpunan {} terdiri dari {} label, tetapi polanya {}", s.show(), s.arity, p.len())); } }
        }
        if o.cond.is_none() && !fixed && free.iter().all(|f| *f) { return Dom::full(sets.into_iter().flatten().collect()); }
        let (mut keys, mut cols): (Vec<Key>, Vec<Vec<Key>>) = (vec![], vec![vec![]; o.binds.len()]);
        let mut arity = vec![];
        for (b, s) in o.binds.iter().zip(&sets) { arity.push(s.as_ref().map(|s| s.arity).or(b.pat.as_ref().map(|p| p.len())).ok_or("himpunan yang bergantung pada indeks lain harus diberi nama indeks, mis. [n in N, m in Tetangga[n]]")?); }
        let base = self.cur.len();
        self.each(o, &mut |c| {
            let t = &c.cur[base..];
            let mut a = 0;
            for (i, n) in arity.iter().enumerate() { if sets[i].is_none() { cols[i].extend_from_slice(&t[a..a + n]); } a += n; }
            keys.extend_from_slice(t);
            if keys.len() > 4 * LIMIT { return Err("domain melebihi 50 juta anggota".into()); }
            Ok(true)
        })?;
        let sets: Vec<Arc<Set>> = sets.into_iter().zip(cols).zip(&arity).map(|((s, c), a)| s.unwrap_or_else(|| Arc::new(Set::new(*a, c, vec![])))).collect();
        Ok(Dom::sparse(sets, &keys))
    }

    /// Slot indeks untuk tiap kolom label domain, sekaligus memasang himpunan asalnya.
    pub fn enter(&mut self, o: &Over, d: &Dom) -> Vec<(usize, usize)> {
        let (mut out, mut a) = (vec![], 0);
        for (b, s) in o.binds.iter().zip(&d.sets) {
            for (c, p) in b.pat.iter().flatten().enumerate() {
                if let Pat::New(k) = p { if self.loc.len() <= *k { self.loc.resize(*k + 1, NONE); self.root.resize(*k + 1, None); } self.root[*k] = s.root(c); out.push((a + c, *k)); }
            }
            a += s.arity;
        }
        out
    }

    // --- syarat ---

    fn side(&mut self, a: &Ast) -> R<Side> {
        Ok(match a {
            Ast::Text(k) => Side::Key(*k),
            Ast::Loc(i) => { let k = self.loc[*i]; if is_text(k) || k == NONE { Side::Key(k) } else { Side::Num(k as f64) } }
            Ast::SetFn(f, ..) if !matches!(*f, "card" | "ord") => { let k = self.key(a)?.0; if is_text(k) || k == NONE { Side::Key(k) } else { Side::Num(k as f64) } }
            Ast::Index(x, ix) if matches!(&**x, Ast::Id(n) if self.world.words.contains_key(n)) => {
                let Ast::Id(n) = &**x else { unreachable!() };
                match self.place(n, ix)? { Place::At(p) => Side::Key(self.world.words[n][p]), Place::Out(m) => return Err(m), Place::Member(b) => Side::Num(b as u8 as f64) }
            }
            _ => Side::Num(self.num(a)?.ok_or("bagian ini hanya boleh memakai data dan indeks, bukan variabel keputusan atau matriks")?),
        })
    }

    pub fn cond(&mut self, a: &Ast) -> R<bool> {
        Ok(match a {
            Ast::And(x, y) => self.cond(x)? && self.cond(y)?,
            Ast::Or(x, y) => self.cond(x)? || self.cond(y)?,
            Ast::Not(x) => !self.cond(x)?,
            Ast::Mem(v, s) => {
                let set = self.set(s)?;
                let mut k = vec![];
                for a in v { k.push(self.key(a)?.0); }
                if k.len() != set.arity && !set.is_empty() { return Err(format!("anggota himpunan {} terdiri dari {} label", set.show(), set.arity)); }
                set.find(&k).is_some()
            }
            Ast::Cmp(o, x, y) => match (self.side(x)?, self.side(y)?) {
                (Side::Num(p), Side::Num(q)) => match *o { "==" => p == q, "!=" => p != q, "<" => p < q, ">" => p > q, "<=" => p <= q, _ => p >= q },
                (p, q) => {
                    let k = |s: &Side| match s { Side::Key(k) => Some(*k), Side::Num(v) => number(*v) };
                    match *o { "==" => k(&p) == k(&q), "!=" => k(&p) != k(&q), _ => return Err("label teks hanya bisa dibandingkan dengan == atau !=; untuk urutan pakai ord(T, t)".into()) }
                }
            },
            _ => match self.side(a)? { Side::Num(v) => v != 0.0, Side::Key(k) => k != NONE },
        })
    }

    // --- nilai skalar ---

    /// Nilai konstan skalar; `None` bila memuat variabel keputusan atau matriks.
    pub fn num(&mut self, a: &Ast) -> R<Option<f64>> {
        macro_rules! val { ($e:expr) => { match self.num($e)? { Some(v) => v, None => return Ok(None) } } }
        Ok(Some(match a {
            Ast::Num(v) => *v,
            Ast::Loc(_) | Ast::Text(_) => match self.side(a)? { Side::Num(v) => v, Side::Key(k) => return Err(format!("label teks \"{}\" tidak bisa dihitung sebagai angka", word(k))) },
            Ast::Id(n) => match self.env.get(n) { Some(V::K(t)) if t.data.len() == 1 => t.data[0], Some(_) => return Ok(None), None => return Err(self.unknown(n)) },
            Ast::Neg(x) => -val!(x),
            Ast::Bin(o, x, y) => {
                if *o == "@" { return Ok(None); }
                let (p, q) = (val!(x), val!(y));
                match *o {
                    "+" => p + q, "-" => p - q, "*" => p * q, "^" => p.powf(q),
                    _ => { if q == 0.0 { return Err("pembagian dengan nol".into()); } p / q }
                }
            }
            Ast::Block(_) => return Ok(None),
            Ast::Index(x, ix) => {
                let Ast::Id(n) = &**x else { return Ok(None) };
                match self.place(n, ix)? { Place::At(p) => match self.data(n, p)? { Some(v) => v, None => return Ok(None) }, Place::Out(m) => return Err(m), Place::Member(b) => b as u8 as f64 }
            }
            Ast::Else(x, y) => match &**x {
                Ast::Index(z, ix) if matches!(**z, Ast::Id(_)) => {
                    let Ast::Id(n) = &**z else { unreachable!() };
                    match self.place(n, ix)? { Place::At(p) => match self.data(n, p)? { Some(v) => v, None => return Ok(None) }, Place::Out(_) => val!(y), Place::Member(b) => b as u8 as f64 }
                }
                _ => return Err("'else' ditulis sesudah nama[indeks]".into()),
            },
            Ast::If(c, x, y) => if self.cond(c)? { val!(x) } else { val!(y) },
            Ast::Cmp(..) | Ast::And(..) | Ast::Or(..) | Ast::Not(_) | Ast::Mem(..) => self.cond(a)? as u8 as f64,
            Ast::SetFn(f, s, v) => match *f {
                "card" => self.set(s)?.len() as f64,
                "ord" => { let set = self.set(s)?; let k = self.key(&v[0])?.0; set.find(&[k]).ok_or_else(|| format!("ord(): {} bukan anggota {}", word(k), set.show()))? as f64 + 1.0 }
                _ => match self.side(a)? { Side::Num(v) => v, Side::Key(k) => return Err(format!("label teks \"{}\" tidak bisa dihitung sebagai angka", word(k))) },
            },
            Ast::Red(kind, o, e) => {
                let (mut acc, mut n, mut var) = (match *kind { "prod" => 1.0, "min" => f64::INFINITY, "max" => f64::NEG_INFINITY, _ => 0.0 }, 0usize, false);
                self.each(o, &mut |c| {
                    let Some(v) = c.num(e)? else { var = true; return Ok(false) };
                    n += 1;
                    match *kind { "prod" => acc *= v, "min" => acc = acc.min(v), "max" => acc = acc.max(v), _ => acc += v }
                    Ok(true)
                })?;
                if var { return Ok(None); }
                if n == 0 && matches!(*kind, "min" | "max" | "mean") { return Err(format!("{}[...] atas himpunan kosong", kind)); }
                if *kind == "mean" { acc / n as f64 } else { acc }
            }
            Ast::Call(f, v) => {
                if matches!(f.as_str(), "eye" | "zeros" | "diag" | "trace") { return Ok(None); }
                let mut k = Vec::with_capacity(v.len());
                for x in v { k.push(val!(x)); }
                let x = k[0];
                match f.as_str() {
                    "sum" | "mean" | "T" => x, "sumsq" => x * x, "mse" => (x - k[1]) * (x - k[1]), "dot" => x * k[1], "abs" | "norm1" => x.abs(), "relu" => x.max(0.0),
                    "exp" => x.exp(), "log" => { if x <= 0.0 { return Err(format!("log({}) tidak terdefinisi", x)); } x.ln() }
                    "sqrt" => { if x < 0.0 { return Err(format!("sqrt({}) tidak terdefinisi", x)); } x.sqrt() }
                    "min" => k.into_iter().fold(f64::INFINITY, f64::min), "max" => k.into_iter().fold(f64::NEG_INFINITY, f64::max),
                    "sinh" => x.sinh(), "cosh" => x.cosh(), "sigmoid" => 1.0 / (1.0 + (-x).exp()), "sin" | "cos" | "tan" | "tanh" | "atan" => Fun::of(f).unwrap().eval(x), "sign" => if x == 0.0 { 0.0 } else { x.signum() }, "asin" => x.asin(), "acos" => x.acos(), "sat" => x.clamp(-1.0, 1.0), "round" => x.round(), "floor" => x.floor(), "ceil" => x.ceil(),
                    _ => return Ok(None),
                }
            }
        }))
    }

    fn data(&self, n: &str, p: usize) -> R<Option<f64>> {
        match self.env.get(n) { Some(V::K(t)) => Ok(Some(t.data[p])), Some(V::A { d, .. }) => Ok(if d[p].is_const() { Some(d[p].c) } else { None }), _ => Err(self.unknown(n)) }
    }

    /// Tambahkan `s * a` ke daftar suku.
    pub fn acc(&mut self, a: &Ast, s: f64, t: &mut Terms, c: &mut f64) -> R<()> {
        macro_rules! put { ($e:expr) => {{ let e: &Lin = $e; *c += s * e.c; t.extend(e.t.iter().map(|&(i, v)| (i, s * v))); }} }
        match a {
            Ast::Neg(x) => return self.acc(x, -s, t, c),
            Ast::Bin(o @ ("+" | "-"), x, y) => { self.acc(x, s, t, c)?; return self.acc(y, if *o == "+" { s } else { -s }, t, c); }
            Ast::Bin("*", x, y) => {
                if let Some(v) = self.num(x)? { return self.acc(y, s * v, t, c); }
                if let Some(v) = self.num(y)? { return self.acc(x, s * v, t, c); }
                let (p, q) = (self.lin(x)?, self.lin(y)?);
                let e = self.lin_mul(p, q);
                put!(&e);
            }
            Ast::Bin("/", x, y) => {
                let Some(v) = self.num(y)? else {
                    if self.low_mode { return Err(format!("{}pembagian dengan variabel keputusan tidak didukung di level bawah", NOT_KKT)); }
                    let (p, q) = (self.lin(x)?, self.lin(y)?);
                    let q = self.curve(Fun::Pow(-1.0), q);
                    let e = self.lin_mul(p, q);
                    put!(&e);
                    return Ok(());
                };
                if v == 0.0 { return Err("pembagian dengan nol".into()); }
                return self.acc(x, s / v, t, c);
            }
            Ast::Bin("^", x, y) => {
                if let Some(v) = self.num(a)? { *c += s * v; return Ok(()); }
                match self.num(y)? {
                    Some(1.0) => return self.acc(x, s, t, c),
                    Some(2.0) => { let e = self.lin(x)?; let e = self.square(e); put!(&e); }
                    Some(p) if !self.low_mode => { let e = self.lin(x)?; let e = self.curve(Fun::Pow(p), e); put!(&e); }
                    None if !self.low_mode => { let (b, q) = (self.lin(x)?, self.lin(y)?); let g = self.curve(Fun::Log, b); let m = self.lin_mul(g, q); let e = self.curve(Fun::Exp, m); put!(&e); }
                    _ => return Err(format!("{}pangkat pada variabel di level bawah hanya mendukung ^2", NOT_KKT)),
                }
            }
            Ast::Index(x, ix) if matches!(**x, Ast::Id(_)) => {
                let Ast::Id(n) = &**x else { unreachable!() };
                match self.place(n, ix)? { Place::At(p) => self.term(n, p, s, t, c)?, Place::Out(m) => return Err(m), Place::Member(b) => *c += s * b as u8 as f64 }
            }
            Ast::Else(x, y) => match &**x {
                Ast::Index(z, ix) if matches!(**z, Ast::Id(_)) => {
                    let Ast::Id(n) = &**z else { unreachable!() };
                    match self.place(n, ix)? { Place::At(p) => self.term(n, p, s, t, c)?, Place::Out(_) => return self.acc(y, s, t, c), Place::Member(b) => *c += s * b as u8 as f64 }
                }
                _ => return Err("'else' ditulis sesudah nama[indeks]".into()),
            },
            Ast::If(k, x, y) => { let e = if self.cond(k)? { x } else { y }; return self.acc(e, s, t, c); }
            Ast::Red("sum", o, e) => { self.each(o, &mut |me| { me.acc(e, s, t, c)?; Ok(true) })?; }
            Ast::Red(kind, o, e) => {
                if let Some(v) = self.num(a)? { *c += s * v; return Ok(()); }
                let mut l = vec![];
                self.each(o, &mut |me| { l.push(me.lin(e)?); Ok(true) })?;
                let e = match *kind {
                    "mean" => { let w = 1.0 / l.len() as f64; let mut t = vec![]; let mut k = 0.0; for e in l { k += w * e.c; t.extend(e.t.into_iter().map(|(i, v)| (i, w * v))); } Lin::from_terms(t, k) }
                    "prod" => { let mut p = Lin::konst(1.0); for e in l { p = self.lin_mul(p, e); } p }
                    k => self.extreme(l, k == "max"),
                };
                put!(&e);
            }
            Ast::Id(n) => match self.env.get(n) {
                Some(V::K(k)) if k.data.len() == 1 => *c += s * k.data[0],
                Some(V::A { d, .. }) if d.len() == 1 => put!(&d[0]),
                Some(V::K(k)) => return Err(format!("'{}' berukuran {}x{}; beri indeks", n, k.rows, k.cols)),
                Some(V::A { r, c, .. }) => return Err(format!("'{}' punya {} elemen; beri indeks, mis. {}[i]", n, r * c, n)),
                _ => return Err(self.unknown(n)),
            },
            Ast::Num(_) | Ast::Loc(_) | Ast::Text(_) | Ast::SetFn(..) | Ast::Cmp(..) | Ast::And(..) | Ast::Or(..) | Ast::Not(_) | Ast::Mem(..) => { *c += s * self.num(a)?.unwrap_or(0.0); }
            Ast::Bin(..) | Ast::Index(..) | Ast::Call(..) | Ast::Block(_) => {
                if !matches!(a, Ast::Bin("@", ..)) { if let Some(v) = self.num(a)? { *c += s * v; return Ok(()); } }
                let v = self.full(a)?;
                let l = v.lins();
                if l.len() != 1 { return Err(format!("hasil di kendala berindeks harus satu angka, bukan {} elemen (pakai sum())", l.len())); }
                put!(&l[0]);
            }
        }
        Ok(())
    }

    fn term(&self, n: &str, p: usize, s: f64, t: &mut Terms, c: &mut f64) -> R<()> {
        match self.env.get(n) {
            Some(V::K(k)) => *c += s * k.data[p],
            Some(V::A { d, .. }) => { let e = &d[p]; *c += s * e.c; t.extend(e.t.iter().map(|&(i, v)| (i, s * v))); }
            _ => return Err(self.unknown(n)),
        }
        Ok(())
    }

    pub fn lin(&mut self, a: &Ast) -> R<Lin> {
        let (mut t, mut c) = (vec![], 0.0);
        self.acc(a, 1.0, &mut t, &mut c)?;
        Ok(Lin::from_terms(t, c))
    }

    // --- persiapan data ---

    /// Isi baris data `n`: tabel teks, atau matriks angka per baris.
    fn rows_of(&self, n: &str, width: usize) -> R<Vec<Vec<Cell>>> {
        if let Some(r) = self.world.raw.get(n) { return Ok((**r).clone()); }
        match self.env.get(n) {
            Some(V::K(t)) if t.rows == 1 && t.cols != width => Ok(t.data.iter().map(|v| vec![Cell::Num(*v)]).collect()),
            Some(V::K(t)) => Ok(t.data.chunks(t.cols.max(1)).map(|r| r.iter().map(|v| Cell::Num(*v)).collect()).collect()),
            _ => Err(self.unknown(n)),
        }
    }

    fn set_or_data(&mut self, name: &str, def: Option<&SetAst>, width: usize) -> R<Arc<Set>> {
        let n = match def { None => name, Some(SetAst::Id(n)) if !self.world.sets.contains_key(n) && (n == name || self.env.contains_key(n) || self.world.raw.contains_key(n)) => n, Some(s) => return self.set(s) };
        if let Some(V::K(t)) = self.env.get(n) { if t.data.len() == 1 && !self.world.raw.contains_key(n) { return Err(format!("'{}' adalah satu angka; tulis set {} = 1..{}", n, name, n)); } }
        let rows = self.rows_of(n, width)?;
        let ar = rows.first().map(|r| r.len()).unwrap_or(0);
        let mut k = vec![];
        for r in &rows { for c in r { k.push(c.key()?); } }
        let s = Set::new(ar, k, vec![]);
        if s.len() != rows.len() { return Err(format!("data himpunan '{}' memuat {} anggota kembar", name, rows.len() - s.len())); }
        Ok(Arc::new(s))
    }

    fn param(&mut self, name: &str, over: &Option<Over>, def: &Option<Ast>, table: bool, default: &Option<Ast>) -> R<()> {
        let own = Ast::Id(name.to_string());
        let def = def.as_ref().unwrap_or(&own);
        let default = match default { Some(e) => Some(self.num(e)?.ok_or("default harus angka")?), None => None };
        let Some(o) = over else {
            if table { return Err("'from' butuh indeks, mis. param c[(i, j) in J] from tabel".into()); }
            let v = self.eval(def)?;
            if !matches!(v, V::K(_)) { return Err("param hanya boleh berisi data".into()); }
            self.env.insert(name.to_string(), v);
            return Ok(());
        };
        let d = Arc::new(self.dom(o)?);
        let bare = match def { Ast::Id(n) if self.world.raw.contains_key(n) || matches!(self.env.get(n), Some(V::K(t)) if t.data.len() != 1 || table) => Some(n.clone()), Ast::Id(n) if n == name => Some(n.clone()), _ => None };
        let mut words = None;
        let data: Vec<f64> = if table {
            let rows = self.rows_of(bare.as_deref().ok_or("'from' butuh nama tabel data")?, d.arity + 1)?;
            let mut v = vec![f64::NAN; d.n];
            for (i, r) in rows.iter().enumerate() {
                if r.len() != d.arity + 1 { return Err(format!("tiap baris tabel harus {} kolom ({} label lalu nilai), bukan {}", d.arity + 1, d.arity, r.len())); }
                let k: Vec<Key> = r[..d.arity].iter().map(|c| c.key()).collect::<R<_>>()?;
                let p = d.find(&k).ok_or_else(|| format!("baris data ke-{}: [{}] bukan anggota domain '{}'", i + 1, tuple(&k), name))?;
                if !v[p].is_nan() { return Err(format!("data ganda untuk {}[{}]", name, tuple(&k))); }
                v[p] = match r[d.arity] { Cell::Num(x) => x, Cell::Text(k) => return Err(format!("nilai {}[...] harus angka, bukan \"{}\"", name, word(k))) };
            }
            for (i, x) in v.iter_mut().enumerate() { if x.is_nan() { *x = default.ok_or_else(|| format!("data {}[{}] tidak ada di tabel; lengkapi atau tambahkan 'default 0'", name, tuple(&d.key(i))))?; } }
            v
        } else if let Some(n) = bare {
            let own = if n == name { None } else { self.world.doms.get(&n).cloned() };
            let (len, dims, cells): (usize, Vec<usize>, Option<Vec<Vec<Cell>>>) = if let Some(r) = self.world.raw.get(&n) { (r.iter().map(|r| r.len()).sum(), vec![r.len(), r.first().map(|r| r.len()).unwrap_or(0)], Some((**r).clone())) }
                else { match self.env.get(&n) { Some(V::K(t)) => (t.data.len(), self.world.dims.get(&n).cloned().unwrap_or(vec![t.rows, t.cols]), None), _ => return Err(self.unknown(&n)) } };
            let want: Vec<usize> = d.dims();
            let slim = |v: &[usize]| v.iter().copied().filter(|x| *x != 1).collect::<Vec<_>>();
            let whole = want.iter().product::<usize>();
            let ok = if own.is_some() { len == d.n } else { slim(&dims) == slim(&want) || (slim(&dims).len() <= 1 && len == d.n) };
            if !ok { return Err(format!("data '{}' berukuran {}, seharusnya {}{}", n, size(&dims), size(&want), if len == whole { " (urutan indeks terbalik? coba transpose)" } else { "" })); }
            let pick: Box<dyn Fn(usize) -> usize> = if len == d.n { Box::new(|i| i) } else {
                let f = Dom::full(d.sets.clone())?;
                let d = d.clone();
                Box::new(move |i| f.find(&d.key(i)).unwrap())
            };
            match cells {
                Some(c) => {
                    let c: Vec<Cell> = c.into_iter().flatten().collect();
                    if c.iter().all(|c| matches!(c, Cell::Text(_))) { words = Some((0..d.n).map(|i| if let Cell::Text(k) = c[pick(i)] { k } else { 0 }).collect::<Vec<Key>>()); vec![] }
                    else { return Err(format!("data '{}' mencampur teks dan angka; untuk tabel pakai 'from'", n)); }
                }
                None => { let Some(V::K(t)) = self.env.get(&n) else { unreachable!() }; (0..d.n).map(|i| t.data[pick(i)]).collect() }
            }
        } else {
            let slots = self.enter(o, &d);
            let mut v = Vec::with_capacity(d.n);
            for i in 0..d.n {
                let k = d.key(i);
                for (c, s) in &slots { self.put(*s, k[*c]); }
                let x = self.num(def).map_err(|e| format!("[{}]: {}", tuple(&k), e))?.ok_or("param hanya boleh berisi data")?;
                v.push(x);
            }
            v
        };
        if let Some(i) = data.iter().position(|v| !v.is_finite()) { return Err(format!("{}[{}] bernilai NaN/inf", name, tuple(&d.key(i)))); }
        let w = Arc::make_mut(&mut self.world);
        w.raw.remove(name);
        w.dims.remove(name);
        w.doms.insert(name.to_string(), d);
        match words { Some(k) => { w.words.insert(name.to_string(), Arc::new(k)); self.env.remove(name); } None => { self.env.insert(name.to_string(), V::K(Tensor::from_vec(data.len(), 1, data))); } }
        Ok(())
    }

    /// Hitung semua himpunan, param, dan domain. Dipanggil sekali ketika model dibuat.
    pub fn prepare(&mut self, t: &Template) -> R<()> {
        if t.paper { Arc::make_mut(&mut self.world).paper = true; }
        for (line, p) in &t.prep {
            let at = |what: String, e: String| format!("model {}, baris {}: {}{}", t.name, line, what, e);
            match p {
                Prep::Set { name, over, within, def } => {
                    let tag = |e| at(format!("set {}: ", name), e);
                    if let Some(o) = over {
                        let (mut m, mut ar, mut dep) = (std::collections::HashMap::new(), 0, 0);
                        let base = self.cur.len();
                        self.each(o, &mut |c| { let k: Box<[Key]> = c.cur[base..].into(); dep = k.len(); let s = c.set(def.as_ref().unwrap())?; ar = ar.max(s.arity); m.insert(k, s); Ok(true) }).map_err(tag)?;
                        if dep == 0 { dep = o.binds.iter().map(|b| b.pat.as_ref().map(|p| p.len()).unwrap_or(1)).sum(); }
                        Arc::make_mut(&mut self.world).fam.insert(name.clone(), (dep, ar, m));
                        continue;
                    }
                    let within = match within { Some(p) => Some(self.set(p).map_err(tag)?), None => None };
                    let mut s = self.set_or_data(name, def.as_ref(), within.as_ref().map(|p| p.arity).filter(|a| *a > 1).unwrap_or(0)).map_err(tag)?;
                    if let Some(p) = within {
                        if !s.is_empty() && s.arity != p.arity { return Err(at(format!("set {}: ", name), format!("anggotanya {} label, induknya {} label", s.arity, p.arity))); }
                        if let Some(k) = s.iter().find(|k| p.find(k).is_none()) { return Err(at(format!("set {}: ", name), format!("({}) bukan anggota {}", tuple(k), p.show()))); }
                        s = Arc::new(Set::new(s.arity, s.iter().flatten().copied().collect(), (0..s.arity).map(|c| p.root(c)).collect()));
                    }
                    self.env.remove(name);
                    let w = Arc::make_mut(&mut self.world);
                    w.raw.remove(name);
                    w.sets.insert(name.clone(), s);
                }
                Prep::Param { name, over, def, table, default, .. } => self.param(name, over, def, *table, default).map_err(|e| at(format!("param {}: ", name), e))?,
                Prep::Start { name, over, e } => {
                    let tag = |e| at(format!("start {}: ", name), e);
                    let d = self.world.doms.get(name).cloned();
                    let v = match (over, &d) {
                        (Some(o), Some(d)) => {
                            let mut v = vec![f64::NAN; d.n];
                            let base = self.cur.len();
                            self.each(o, &mut |c| { let p = d.find(&c.cur[base..]).ok_or_else(|| format!("[{}] bukan anggota '{}'", tuple(&c.cur[base..]), name))?; v[p] = c.num(e)?.ok_or("harus data")?; Ok(true) }).map_err(tag)?;
                            v
                        }
                        (Some(_), None) => return Err(tag(format!("'{}' tidak berindeks himpunan; tulis start {} = ...", name, name))),
                        (None, _) => match self.eval(e).map_err(tag)? { V::K(t) => match &d { Some(d) => d.unshape(&t.data), None => t.data.into() }, _ => return Err(tag("harus data".into())) },
                    };
                    self.cur.clear(); self.curoot.clear();
                    Arc::make_mut(&mut self.world).start.insert(name.clone(), v);
                }
                Prep::Check { over, cond, text } => {
                    let mut bad = None;
                    let tag = |e| at(format!("check {}: ", text), e);
                    match over {
                        None => if !self.cond(cond).map_err(tag)? { bad = Some(String::new()); },
                        Some(o) => { let base = self.cur.len(); self.each(o, &mut |c| { if c.cond(cond)? { return Ok(true); } bad = Some(format!(" untuk [{}]", tuple(&c.cur[base..]))); Ok(false) }).map_err(tag)?; self.cur.truncate(base); self.curoot.clear(); }
                    }
                    if let Some(b) = bad { return Err(at(String::new(), format!("pemeriksaan data gagal{}: {}", b, text))); }
                }
                Prep::Dom { name, over, shape } => {
                    let w = self.world.clone();
                    let named = shape.iter().any(|c| uses(c, &mut |n| w.sets.contains_key(n) || w.fam.contains_key(n)));
                    // Ukuran angka 1-2 dimensi tetap berupa matriks seperti semula
                    if !shape.is_empty() && shape.len() <= 2 && !named { continue; }
                    drop(w);
                    let d = self.dom(over).map_err(|e| at(format!("{}: ", name), e))?;
                    Arc::make_mut(&mut self.world).doms.insert(name.clone(), Arc::new(d));
                }
                Prep::Con { over } => { let d = self.dom(over).map_err(|e| at(String::new(), e))?; Arc::make_mut(&mut self.world).cons.insert(*line, Arc::new(d)); }
                Prep::Let { name, e } => { if let Ok(v @ V::K(_)) = self.eval(e) { self.env.insert(name.clone(), v); } self.cur.clear(); self.curoot.clear(); self.atoms.clear(); }
            }
        }
        Ok(())
    }

    pub fn world(&self) -> &Arc<World> { &self.world }
}

fn size(d: &[usize]) -> String { d.iter().map(|x| x.to_string()).collect::<Vec<_>>().join("x") }
