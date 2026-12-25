//! Perulangan terdalam yang putarannya saling bebas dihitung per potong 512 elemen dengan instruksi vektor (AVX2),
//! dan dibagi ke semua inti bila panjang. Hasil tiap elemen sama persis dengan menghitungnya satu per satu.
use super::{defs, target, uses, Ten, BI, I, R, T0, UN};
use std::collections::HashMap;

const N: usize = 512;
/// Perulangan yang lebih pendek dari ini dijalankan biasa.
pub const MIN: f64 = 24.0;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Sym { Inv(usize), Aff(f64), V(usize) }
#[derive(Clone, Copy, Debug)]
enum Src { S(usize), Ramp(f64), V(usize), P(usize) }
#[derive(Clone, Copy, Debug, PartialEq)]
enum Form { Line(f64), Row(Sym, f64), Col(f64, Sym), Pick(usize) }
#[derive(Clone, Copy, Debug)]
enum Op { Tri(u8, u8, usize, Src, Src, Src), Bin(u8, usize, Src, Src), Cmp(u8, usize, Src, Src), Un(u8, usize, Src), Bi(u8, usize, Src, Src), Sqrt(usize, Src), Load(usize, usize), Store(usize, Src), Fold(usize, u8, Src) }
/// Satu akses array: nomor array dan bentuk indeksnya terhadap pencacah.
#[derive(Debug)]
pub struct Kernel {
    /// Pencacah, register masukan (nilai tetap), dan register keluaran (nilai putaran terakhir)
    pub j: R, pub input: Vec<R>, pub out: Vec<(R, OutV)>,
    /// (register penampung, jenis penggabungan)
    pub acc: Vec<(R, u8)>,
    konst: Vec<(usize, f64)>, pre: Vec<(u8, usize, usize, usize)>, acs: Vec<(usize, Form)>, ops: Vec<Op>, slots: usize, regs: usize,
}
impl Kernel { pub fn size(&self) -> usize { 1 + self.input.len() + self.acc.len() + self.out.len() } }
#[derive(Clone, Copy, Debug)]
pub enum OutV { S(usize), Ramp(f64), V(usize) }

struct B { sym: HashMap<R, Sym>, k: Kernel }
impl B {
    fn slot(&mut self, r: R) -> usize { if let Some(p) = self.k.input.iter().position(|x| *x == r) { p } else { self.k.input.push(r); self.k.input.len() - 1 } }
}

/// `code[h..=e]`: kepala perulangan sampai lompatan mundur. `sums` = penampung penjumlahan berindeks.
pub fn kernel(code: &[I], h: usize, e: usize, consts: &[(R, f64)], sums: &HashMap<R, u8>) -> Option<Kernel> {
    let c0 = code[h..e].iter().position(|c| target(c).is_some())? + h;
    let I::JnLt(j, ..) = code[c0] else { return None };
    let konst: HashMap<R, f64> = consts.iter().copied().collect();
    if e < c0 + 2 { return None; }
    let I::Add(j2, j3, one) = code[e - 1] else { return None };
    if j2 != j || j3 != j || konst.get(&one) != Some(&1.0) { return None; }
    let body = &code[c0 + 1..e - 1];
    if body.is_empty() || body.iter().any(|c| target(c).is_some() || matches!(c, I::Exit(_) | I::LdN(..) | I::StN(..)) || defs(c) == Some(j)) || code[h..c0].iter().any(|c| defs(c) == Some(j)) { return None; }
    let written: Vec<R> = body.iter().filter_map(defs).collect();
    // Nilai yang dibawa dari putaran sebelumnya hanya boleh berupa penampung penjumlahan
    let mut done: Vec<R> = vec![];
    let mut acc: Vec<(R, u8)> = vec![];
    for c in body {
        let d = defs(c);
        for r in uses(c) { if written.contains(&r) && !done.contains(&r) {
            let k = *sums.get(&r)?;
            if d != Some(r) || !matches!((c, k), (I::Add(..), 0) | (I::Bi(0, ..), 1) | (I::Bi(1, ..), 2) | (I::Mul(..), 3)) || body.iter().filter(|c| uses(c).contains(&r) || defs(c) == Some(r)).count() != 1 || uses(c).iter().filter(|x| **x == r).count() != 1 { return None; }
            acc.push((r, k));
        } }
        done.extend(d);
    }
    // Input lebih dulu supaya nomor slotnya tetap; tetapan dan hasil hitungan tetap menyusul sesudahnya
    let mut b = B { sym: HashMap::new(), k: Kernel { j, input: vec![], out: vec![], acc, konst: vec![], pre: vec![], acs: vec![], ops: vec![], slots: 0, regs: 0 } };
    for c in body { for r in uses(c) { if r != j && !written.contains(&r) && !konst.contains_key(&r) { b.slot(r); } } }
    for (r, _) in &b.k.acc { if b.k.input.contains(r) { return None; } }
    b.k.slots = b.k.input.len();
    let mut kslot: HashMap<R, usize> = HashMap::new();
    let mut kval: HashMap<usize, f64> = HashMap::new();
    for c in body { for r in uses(c) { if let (Some(v), false) = (konst.get(&r), kslot.contains_key(&r)) { kslot.insert(r, b.k.slots); kval.insert(b.k.slots, *v); b.k.konst.push((b.k.slots, *v)); b.k.slots += 1; } } }
    let stored: Vec<u8> = body.iter().filter_map(|c| match c { I::St1(s, ..) | I::St2(s, ..) => Some(*s), _ => None }).collect();
    let mut nv = 0usize;
    macro_rules! sym { ($r:expr) => {{ let r = $r; if r == j { Sym::Aff(0.0) } else if let Some(s) = b.sym.get(&r) { *s } else if let Some(k) = kslot.get(&r) { Sym::Inv(*k) } else { Sym::Inv(b.slot(r)) } }} }
    macro_rules! src { ($r:expr) => { match sym!($r) { Sym::Inv(s) => Src::S(s), Sym::Aff(c) => Src::Ramp(c), Sym::V(v) => if let Some(Op::Load(_, a)) = b.k.ops.iter().find(|o| matches!(o, Op::Load(d, _) if *d == v)) { let (t, f) = b.k.acs[*a]; if matches!(f, Form::Line(_) | Form::Row(..)) && !stored.contains(&(t as u8)) { Src::P(*a) } else { Src::V(v) } } else { Src::V(v) } } } }
    macro_rules! new { () => {{ nv += 1; nv - 1 }} }
    macro_rules! form1 { ($i:expr) => { match sym!($i) { Sym::Aff(c) => Form::Line(c), Sym::V(v) => Form::Pick(v), Sym::Inv(_) => return None } } }
    macro_rules! form2 { ($i:expr, $j:expr) => { match (sym!($i), sym!($j)) { (r @ Sym::Inv(_), Sym::Aff(c)) => Form::Row(r, c), (Sym::Aff(c), q @ Sym::Inv(_)) => Form::Col(c, q), _ => return None } } }
    let small = |s: &Sym| if let Sym::Inv(k) = s { kval.get(k).copied().filter(|v| v.fract() == 0.0 && v.abs() < 1e6) } else { None };
    for c in body {
        let set = |b: &mut B, d: R, s: Sym| { b.sym.insert(d, s); };
        match *c {
            I::Add(d, x, y) | I::Sub(d, x, y) | I::Mul(d, x, y) | I::Div(d, x, y) => {
                let k = match c { I::Add(..) => 0, I::Sub(..) => 1, I::Mul(..) => 2, _ => 3 };
                if let Some((_, f)) = b.k.acc.iter().find(|a| a.0 == d).copied() { let o = if x == d { y } else { x }; let s = src!(o); b.k.ops.push(Op::Fold(d as usize, f, s)); continue; }
                let (p, q) = (sym!(x), sym!(y));
                let s = match (p, q, k) {
                    (Sym::Inv(p), Sym::Inv(q), _) => { let z = b.k.slots; b.k.slots += 1; b.k.pre.push((k, z, p, q)); Sym::Inv(z) }
                    (Sym::Aff(c), q, 0 | 1) if small(&q).is_some() => { let v = small(&q).unwrap(); Sym::Aff(if k == 0 { c + v } else { c - v }) }
                    (p, Sym::Aff(c), 0) if small(&p).is_some() => Sym::Aff(c + small(&p).unwrap()),
                    _ => { let (p, q) = (src!(x), src!(y)); let v = new!(); b.k.ops.push(Op::Bin(k, v, p, q)); Sym::V(v) }
                };
                set(&mut b, d, s);
            }
            I::Bi(k, d, x, y) => { if let Some((_, f)) = b.k.acc.iter().find(|a| a.0 == d).copied() { let o = if x == d { y } else { x }; let s = src!(o); b.k.ops.push(Op::Fold(d as usize, f, s)); continue; } let (p, q) = (src!(x), src!(y)); let v = new!(); b.k.ops.push(Op::Bi(k, v, p, q)); set(&mut b, d, Sym::V(v)); }
            I::Mod(d, x, y) => { let (p, q) = (src!(x), src!(y)); let v = new!(); b.k.ops.push(Op::Bin(4, v, p, q)); set(&mut b, d, Sym::V(v)); }
            I::Pow(d, x, y) => { let (p, q) = (src!(x), src!(y)); let v = new!(); b.k.ops.push(if let (Src::S(k), true) = (q, true) { if kval.get(&k) == Some(&2.0) { Op::Bin(2, v, p, p) } else { Op::Bin(5, v, p, q) } } else { Op::Bin(5, v, p, q) }); set(&mut b, d, Sym::V(v)); }
            I::Cmp(k, d, x, y) => { let (p, q) = (src!(x), src!(y)); let v = new!(); b.k.ops.push(Op::Cmp(k, v, p, q)); set(&mut b, d, Sym::V(v)); }
            I::Mov(d, x) => { let s = sym!(x); set(&mut b, d, s); }
            I::Un(k, d, x) => { let p = src!(x); let v = new!(); b.k.ops.push(Op::Un(k, v, p)); set(&mut b, d, Sym::V(v)); }
            I::Sqrt(d, x) => { let p = src!(x); let v = new!(); b.k.ops.push(Op::Sqrt(v, p)); set(&mut b, d, Sym::V(v)); }
            I::Ld1(d, s, ..) | I::Ld2(d, s, ..) => {
                let f = match *c { I::Ld1(_, _, i, _) => form1!(i), I::Ld2(_, _, i, q, _) => form2!(i, q), _ => unreachable!() };
                if stored.contains(&s) && matches!(f, Form::Pick(_)) { return None; }
                b.k.acs.push((s as usize, f));
                let v = new!(); let a = b.k.acs.len() - 1; b.k.ops.push(Op::Load(v, a)); set(&mut b, d, Sym::V(v));
            }
            I::St1(s, _, x, _) | I::St2(s, _, _, x, _) => {
                let f = match *c { I::St1(_, i, ..) => form1!(i), I::St2(_, i, q, ..) => form2!(i, q), _ => unreachable!() };
                if matches!(f, Form::Pick(_)) { return None; }
                let p = src!(x);
                b.k.acs.push((s as usize, f)); let a = b.k.acs.len() - 1; b.k.ops.push(Op::Store(a, p));
            }
            _ => return None,
        }
    }
    // Array yang ditulis hanya boleh disentuh pada elemen yang sama dalam satu putaran
    for (s, f) in &b.k.acs { if stored.contains(&(*s as u8)) && b.k.acs.iter().any(|(t, g)| t == s && g != f) { return None; } }
    let mut last: Vec<R> = written.iter().copied().filter(|r| (*r as usize) < 128 && !b.k.acc.iter().any(|a| a.0 == *r)).collect();
    last.sort_unstable(); last.dedup();
    for r in last { let o = match b.sym[&r] { Sym::Inv(s) => OutV::S(s), Sym::Aff(c) => OutV::Ramp(c), Sym::V(v) => OutV::V(v) }; b.k.out.push((r, o)); }
    alloc(&mut b.k);
    if b.k.acc.len() > 4 || b.k.regs > 48 || b.k.input.iter().any(|r| *r as usize >= T0) { return None; }
    Some(b.k)
}
/// Tanda bahwa tujuan operasi adalah array (nomor akses), bukan register.
const DEST: usize = 1 << 40;
/// Pakai ulang register vektor yang isinya sudah tidak dibaca, supaya tetap di cache L1.
fn alloc(k: &mut Kernel) {
    let direct: Vec<usize> = k.ops.iter().filter_map(|o| if let Op::Load(v, a) = o { Some((*v, *a)) } else { None }).filter(|(v, _)| !k.ops.iter().any(|o| srcs(o).iter().any(|s| matches!(s, Src::V(x) if x == v))) && !k.out.iter().any(|o| matches!(o.1, OutV::V(x) if x == *v)) && !k.acs.iter().any(|a| matches!(a.1, Form::Pick(x) if x == *v))).map(|v| v.0).collect();
    k.ops.retain(|o| !matches!(o, Op::Load(v, _) if direct.contains(v)));
    // (a op b) op c dalam satu lintasan, dan hasil akhir langsung ditulis ke array tujuan
    let count = |ops: &[Op], v: usize| ops.iter().flat_map(srcs).filter(|s| matches!(s, Src::V(x) if *x == v)).count() + k.out.iter().filter(|o| matches!(o.1, OutV::V(x) if x == v)).count() + k.acs.iter().filter(|a| matches!(a.1, Form::Pick(x) if x == v)).count();
    let ptr = |s: &Src| matches!(s, Src::V(_) | Src::P(_));
    let mut i = 0;
    while i + 1 < k.ops.len() {
        if let (Op::Bin(p, v, a, b), Op::Bin(q, d, x, y)) = (k.ops[i], k.ops[i + 1]) {
            if p < 3 && q < 3 && count(&k.ops, v) == 1 {
                let c = if matches!(x, Src::V(z) if z == v) { Some(y) } else if q != 1 && matches!(y, Src::V(z) if z == v) { Some(x) } else { None };
                if let Some(c) = c { if [a, b, c].iter().all(ptr) || (ptr(&a) && ptr(&b) && matches!(c, Src::S(_))) || (matches!(a, Src::S(_)) && ptr(&b) && ptr(&c)) { k.ops[i] = Op::Tri(p, q, d, a, b, c); k.ops.remove(i + 1); } }
            }
        }
        i += 1;
    }
    let mut i = 0;
    while i + 1 < k.ops.len() {
        if let Op::Store(a, Src::V(v)) = k.ops[i + 1] {
            if matches!(k.acs[a].1, Form::Line(_) | Form::Row(..)) && count(&k.ops, v) == 1 {
                if let Op::Tri(_, _, d, ..) | Op::Bin(_, d, ..) | Op::Un(_, d, _) | Op::Sqrt(d, _) | Op::Bi(_, d, ..) | Op::Cmp(_, d, ..) = &mut k.ops[i] { if *d == v { *d = DEST | a; k.ops.remove(i + 1); } }
            }
        }
        i += 1;
    }
    let n = k.ops.len();
    let mut end: HashMap<usize, usize> = HashMap::new();
    for (i, o) in k.ops.iter().enumerate() { for s in srcs(o) { if let Src::V(v) = s { end.insert(v, i); } } if let Op::Load(_, a) = o { if let Form::Pick(v) = k.acs[*a].1 { end.insert(v, i); } } }
    for (_, o) in &k.out { if let OutV::V(v) = o { end.insert(*v, n); } }
    let (mut map, mut busy): (HashMap<usize, usize>, Vec<Option<usize>>) = (HashMap::new(), vec![]);
    for i in 0..n {
        let mut o = k.ops[i];
        if let Op::Load(_, a) = o { if let Form::Pick(v) = &mut k.acs[a].1 { *v = map[v]; } }
        match &mut o { Op::Tri(_, _, _, a, b, c) => { for s in [a, b, c] { if let Src::V(v) = s { *v = map[v]; } } } Op::Bin(_, _, a, b) | Op::Cmp(_, _, a, b) | Op::Bi(_, _, a, b) => { for s in [a, b] { if let Src::V(v) = s { *v = map[v]; } } } Op::Un(_, _, a) | Op::Sqrt(_, a) | Op::Store(_, a) | Op::Fold(_, _, a) => if let Src::V(v) = a { *v = map[v]; }, Op::Load(..) => {} }
        if let Op::Tri(_, _, d, ..) | Op::Bin(_, d, ..) | Op::Cmp(_, d, ..) | Op::Bi(_, d, ..) | Op::Un(_, d, _) | Op::Sqrt(d, _) | Op::Load(d, _) = &mut o { if *d < DEST {
            let q = busy.iter().position(|b| b.is_none_or(|e| e < i)).unwrap_or_else(|| { busy.push(None); busy.len() - 1 });
            busy[q] = Some(end.get(d).copied().unwrap_or(i)); map.insert(*d, q); *d = q;
        } }
        k.ops[i] = o;
    }
    for (_, o) in &mut k.out { if let OutV::V(v) = o { *v = map[v]; } }
    k.regs = busy.len();
}
fn srcs(o: &Op) -> Vec<Src> { match *o { Op::Tri(_, _, _, a, b, c) => vec![a, b, c], Op::Bin(_, _, a, b) | Op::Cmp(_, _, a, b) | Op::Bi(_, _, a, b) => vec![a, b], Op::Un(_, _, a) | Op::Sqrt(_, a) | Op::Store(_, a) | Op::Fold(_, _, a) => vec![a], Op::Load(..) => vec![] } }

struct Run<'a> { k: &'a Kernel, s: Vec<f64>, j0: f64, acs: Vec<(*mut f64, usize)>, t: &'a [Ten] }
// SAFETY: potong yang berbeda menulis elemen yang berbeda; array lain hanya dibaca
unsafe impl Sync for Run<'_> {}

#[inline(always)]
fn chunk(r: &Run, o: usize, n: usize, v: &mut [[f64; N]], fold: &mut [f64]) -> bool {
    // SAFETY: rentang setiap akses sudah diperiksa di `run`, dan n <= N
    unsafe {
        let base = v.as_mut_ptr();
        let j = r.j0 + o as f64;
        let reg = |k: usize| if k >= DEST { r.acs[k - DEST].0.add(o) } else { (*base.add(k)).as_mut_ptr() };
        let at = |s: Src| -> *const f64 { match s { Src::P(a) => r.acs[a].0.add(o), Src::V(k) => reg(k), _ => std::ptr::null() } };
        macro_rules! with { ($s:expr, |$g:ident| $body:expr) => { match $s {
            Src::S(k) => { let q = r.s[k]; let $g = move |_: usize| q; $body }
            Src::Ramp(c) => { let q = j + c; let $g = move |i: usize| q + i as u32 as i32 as f64; $body }
            Src::V(_) | Src::P(_) => { let q = at($s); let $g = move |i: usize| *q.add(i); $body }
        } } }
        macro_rules! two { ($d:expr, $a:expr, $b:expr, |$x:ident, $y:ident| $e:expr) => { with!($a, |f| with!($b, |g| { let d = reg($d); for i in 0..n { let ($x, $y) = (f(i), g(i)); *d.add(i) = $e; } })) } }
        for op in &r.k.ops {
            match *op {
                Op::Tri(p, q, d, a, b, c) => {
                    let d = reg(d);
                    macro_rules! ops { ($p:tt, $q:tt) => { match (a, c) {
                        (Src::S(k), _) => { let (x, y, z) = (r.s[k], at(b), at(c)); for i in 0..n { *d.add(i) = (x $p *y.add(i)) $q *z.add(i); } }
                        (_, Src::S(k)) => { let (x, y, z) = (at(a), at(b), r.s[k]); for i in 0..n { *d.add(i) = (*x.add(i) $p *y.add(i)) $q z; } }
                        _ => { let (x, y, z) = (at(a), at(b), at(c)); for i in 0..n { *d.add(i) = (*x.add(i) $p *y.add(i)) $q *z.add(i); } }
                    } } }
                    match (p, q) { (0, 0) => ops!(+, +), (0, 1) => ops!(+, -), (0, _) => ops!(+, *), (1, 0) => ops!(-, +), (1, 1) => ops!(-, -), (1, _) => ops!(-, *), (_, 0) => ops!(*, +), (_, 1) => ops!(*, -), _ => ops!(*, *) }
                }
                Op::Bin(0, d, a, b) => two!(d, a, b, |x, y| x + y), Op::Bin(1, d, a, b) => two!(d, a, b, |x, y| x - y), Op::Bin(2, d, a, b) => two!(d, a, b, |x, y| x * y), Op::Bin(3, d, a, b) => two!(d, a, b, |x, y| x / y),
                Op::Bin(4, d, a, b) => two!(d, a, b, |x, y| { // bilangan bulat kecil: lewat pembagian, selain itu fmod biasa
                    let q = (x / y).trunc(); if x >= 0.0 && x < 4503599627370496.0 && y > 0.0 && x.trunc() == x && y.trunc() == y { let m = x - q * y; if m < 0.0 { m + y } else { m } } else { x % y } }),
                Op::Bin(_, d, a, b) => two!(d, a, b, |x, y| if y == 2.0 { x * x } else { x.powf(y) }),
                Op::Cmp(k, d, a, b) => match k { 0 => two!(d, a, b, |x, y| (x < y) as u8 as f64), 1 => two!(d, a, b, |x, y| (x > y) as u8 as f64), 2 => two!(d, a, b, |x, y| (x <= y) as u8 as f64), 3 => two!(d, a, b, |x, y| (x >= y) as u8 as f64), 4 => two!(d, a, b, |x, y| ((x - y).abs() < 1e-12) as u8 as f64), _ => two!(d, a, b, |x, y| ((x - y).abs() >= 1e-12) as u8 as f64) },
                Op::Bi(0, d, a, b) => two!(d, a, b, |x, y| x.min(y)), Op::Bi(1, d, a, b) => two!(d, a, b, |x, y| x.max(y)),
                Op::Bi(k, d, a, b) => { let f = BI[k as usize].1; two!(d, a, b, |x, y| f(x, y)) }
                Op::Un(k, d, a) => { if UN[k as usize].0 == "abs" { with!(a, |f| { let d = reg(d); for i in 0..n { *d.add(i) = f(i).abs(); } }) } else { let u = UN[k as usize].1; with!(a, |f| { let d = reg(d); for i in 0..n { *d.add(i) = u(f(i)); } }) } }
                Op::Sqrt(d, a) => with!(a, |f| { let d = reg(d); for i in 0..n { *d.add(i) = f(i).sqrt(); } }),
                Op::Load(d, a) => {
                    let (s, f) = r.k.acs[a]; let d = reg(d);
                    if let Form::Pick(q) = f { let (q, m) = (reg(q), &r.t[s]); for i in 0..n { let x = *q.add(i); let k = x as usize; if k as f64 != x || k >= m.n { return false; } *d.add(i) = *m.p.add(k); } }
                    else { let (p, w) = r.acs[a]; if w == 1 { std::ptr::copy_nonoverlapping(p.add(o), d, n); } else { for i in 0..n { *d.add(i) = *p.add((o + i) * w); } } }
                }
                Op::Store(a, x) => { let (p, w) = r.acs[a]; if w == 1 { let p = p.add(o); with!(x, |f| for i in 0..n { *p.add(i) = f(i); }) } else { with!(x, |f| for i in 0..n { *p.add((o + i) * w) = f(i); }) } }
                Op::Fold(d, k, x) => {
                    let z = fold.get_unchecked_mut(r.k.acc.iter().position(|a| a.0 as usize == d).unwrap());
                    macro_rules! lanes { ($s:expr, |$p:ident, $q:ident| $e:expr) => { with!(x, |f| { let mut l = [$s; 8]; let m = n / 8 * 8; let mut i = 0; while i < m { for u in 0..8 { let ($p, $q) = (l[u], f(i + u)); l[u] = $e; } i += 8; } let g = |$p: f64, $q: f64| $e; let mut t = g(g(g(l[0], l[4]), g(l[1], l[5])), g(g(l[2], l[6]), g(l[3], l[7]))); for i in m..n { t = g(t, f(i)); } *z = g(*z, t); }) } }
                    match k { 0 => lanes!(0.0, |p, q| p + q), 1 => lanes!(f64::INFINITY, |p, q| p.min(q)), 2 => lanes!(f64::NEG_INFINITY, |p, q| p.max(q)), _ => lanes!(1.0, |p, q| p * q) }
                }
            }
        }
        true
    }
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn chunk_avx(r: &Run, o: usize, n: usize, v: &mut [[f64; N]], f: &mut [f64]) -> bool { chunk(r, o, n, v, f) }
fn one(r: &Run, o: usize, n: usize, v: &mut [[f64; N]], f: &mut [f64]) -> bool {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") { return unsafe { chunk_avx(r, o, n, v, f) }; }
    chunk(r, o, n, v, f)
}
thread_local! { static V: std::cell::RefCell<Vec<[f64; N]>> = const { std::cell::RefCell::new(Vec::new()) }; }
fn zero(k: u8) -> f64 { match k { 1 => f64::INFINITY, 2 => f64::NEG_INFINITY, 3 => 1.0, _ => 0.0 } }
fn join(k: u8, a: f64, b: f64) -> f64 { match k { 0 => a + b, 1 => a.min(b), 2 => a.max(b), _ => a * b } }

/// Banyak putaran per panggilan, supaya tombol Stop tetap ditanggapi dan catatan bagian tetap kecil.
const BATCH: usize = 1 << 23;
/// Kerjakan sampai batas, bertahap; berhenti lebih awal bila diminta atau bila ada indeks yang harus diperiksa mesin biasa.
pub fn all(k: &Kernel, io: &mut [f64], hi: f64, t: &[Ten], many: bool, halt: impl Fn() -> bool) -> usize {
    let mut sum = 0;
    loop {
        let want = (hi - io[0]).ceil().clamp(0.0, BATCH as f64) as usize;
        let n = run(k, io, hi, t, many);
        sum += n;
        if n == 0 || n < want || halt() { return sum; }
    }
}

/// `io`: pencacah, masukan, penampung, keluaran. Mengubah `io` dan mengembalikan banyak putaran yang selesai.
fn run(k: &Kernel, io: &mut [f64], hi: f64, t: &[Ten], many: bool) -> usize {
    let j0 = io[0];
    if !(j0.fract() == 0.0 && j0 >= 0.0 && hi <= 9e15 && hi - j0 >= MIN) { return 0; }
    let n = ((hi - j0).ceil() as usize).min(BATCH);
    let mut s = vec![0.0; k.slots];
    s[..k.input.len()].copy_from_slice(&io[1..1 + k.input.len()]);
    for (i, v) in &k.konst { s[*i] = *v; }
    for &(o, z, a, b) in &k.pre { s[z] = match o { 0 => s[a] + s[b], 1 => s[a] - s[b], 2 => s[a] * s[b], _ => s[a] / s[b] }; }
    let ix = |x: Sym| -> Option<usize> { let Sym::Inv(q) = x else { return None }; let v = s[q]; let u = v as usize; (u as f64 == v).then_some(u) };
    let mut acs = Vec::with_capacity(k.acs.len());
    for (q, f) in &k.acs {
        let m = &t[*q];
        let span = |c: f64, d: usize| { let a = j0 + c; if a >= 0.0 && a as usize + n <= d { Some(a as usize) } else { None } };
        let a = match *f {
            Form::Line(c) => span(c, m.n).map(|a| (a, 1)),
            Form::Row(r, c) => ix(r).filter(|r| *r < m.rows).and_then(|r| span(c, m.cols).map(|a| (r * m.cols + a, 1))),
            Form::Col(c, q) => ix(q).filter(|q| *q < m.cols).and_then(|q| span(c, m.rows).map(|a| (a * m.cols + q, m.cols))),
            Form::Pick(_) => Some((0, 0)),
        };
        let Some((o, w)) = a else { return 0 };
        acs.push((unsafe { m.p.add(o) }, w));
    }
    let r = Run { k, s, j0, acs, t };
    let base = 1 + k.input.len();
    let parts = n.div_ceil(N);
    let mut done = n;
    #[cfg(feature = "parallel")]
    let split = many && n * (k.ops.len() + 1) >= 1 << 18 && rayon::current_num_threads() > 1;
    #[cfg(not(feature = "parallel"))]
    let split = { let _ = many; false };
    V.with(|v| {
        let mut v = v.borrow_mut();
        if v.len() < k.regs { v.resize(k.regs, [0.0; N]); }
        if split {
            #[cfg(feature = "parallel")]
            {
                use rayon::prelude::*;
                // Potong terakhir dikerjakan di sini agar nilai putaran terakhir tersedia
                let z: Vec<(bool, [f64; 4])> = (0..parts - 1).into_par_iter().with_min_len(8).map_init(|| vec![[0.0; N]; k.regs], |v, q| { let mut f = [0.0; 4]; for (f, a) in f.iter_mut().zip(&k.acc) { *f = zero(a.1); } (one(&r, q * N, N, v, &mut f), f) }).collect();
                for (q, (ok, f)) in z.iter().enumerate() { if !ok { done = q * N; return; } for (i, a) in k.acc.iter().enumerate() { io[base + i] = join(a.1, io[base + i], f[i]); } }
            }
        }
        for q in if split { parts - 1 } else { 0 }..parts {
            let mut f = [0.0; 4];
            for (f, a) in f.iter_mut().zip(&k.acc) { *f = zero(a.1); }
            if !one(&r, q * N, N.min(n - q * N), &mut v, &mut f) { done = q * N; return; }
            for (i, a) in k.acc.iter().enumerate() { io[base + i] = join(a.1, io[base + i], f[i]); }
        }
        let l = (n - 1) % N;
        for (i, (_, o)) in k.out.iter().enumerate() { io[base + k.acc.len() + i] = match *o { OutV::S(s) => r.s[s], OutV::Ramp(c) => j0 + (n - 1) as f64 + c, OutV::V(q) => v[q][l] }; }
    });
    io[0] = j0 + done as f64;
    done
}

/// Baris-baris perulangan luar boleh dibagi ke beberapa inti: tidak ada nilai yang dibawa antarputaran, dan
/// setiap array yang ditulis tidak dibaca serta selalu diindeks dengan pencacah ini.
pub fn rows(code: &[I], h: usize, e: usize, consts: &[(R, f64)]) -> Option<R> {
    let c0 = code[h..e].iter().position(|c| target(c).is_some())? + h;
    let I::JnLt(i, ..) = code[c0] else { return None };
    let I::Add(a, b, one) = code[e - 1] else { return None };
    if a != i || b != i || !consts.iter().any(|c| c.0 == one && c.1 == 1.0) { return None; }
    if code[h..e - 1].iter().any(|c| defs(c) == Some(i)) { return None; }
    // Hanya perulangan luar: harus ada perulangan lain di dalamnya, dan tidak ada lompatan ke luar kecuali dari kepala
    let inner = &code[c0 + 1..e - 1];
    if !inner.iter().enumerate().any(|(p, c)| target(c).is_some_and(|t| t as usize <= c0 + 1 + p)) { return None; }
    if inner.iter().any(|c| matches!(c, I::Exit(_)) || target(c).is_some_and(|t| (t as usize) <= c0 || t as usize > e - 1)) { return None; }
    let sub: Vec<I> = inner.iter().map(|c| { let mut c = *c; if let I::Jf(_, t) | I::Jmp(t) | I::JnLt(_, _, t) | I::JnCmp(_, _, _, t) = &mut c { *t -= c0 as u32 + 1; } c }).collect();
    let need = super::needed(&sub, 128);
    if sub.iter().filter_map(defs).any(|d| (d as usize) < 128 && need[d as usize]) { return None; }
    let mut any = false;
    for c in &sub { if let I::St1(s, x, ..) | I::St2(s, x, ..) = c {
        any = true;
        let ok = match c { I::St1(_, x, ..) => *x == i, I::St2(_, x, y, ..) => *x == i || *y == i, _ => false };
        let _ = x;
        if !ok || sub.iter().any(|d| matches!(d, I::Ld1(_, t, ..) | I::Ld2(_, t, ..) | I::LdN(_, t, ..) if t == s) || matches!(d, I::StN(t, ..) if t == s) || matches!((c, d), (I::St2(_, a, b, ..), I::St2(t, p, q, ..)) if t == s && ((*a == i) != (*p == i) || (*b == i) != (*q == i))) || matches!((c, d), (I::St1(..), I::St2(t, ..)) | (I::St2(..), I::St1(t, ..)) if t == s)) { return None; }
    } if matches!(c, I::StN(..)) { return None; } }
    any.then_some(i)
}
