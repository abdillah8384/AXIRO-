//! Ekspresi elemen tanpa larik antara. `d = a * b + c * e - 2` dihitung per potong kecil yang muat di cache,
//! sehingga hanya larik hasil yang memakan memori, dan larik lama `d` dipakai ulang bila ukurannya sama.
use crate::bytecode::{bin, Fx, Value};
use crate::symbolic::Fun;
use crate::tensor::{Buf, Tensor};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// Panjang potong (8 KB per larik sementara).
const N: usize = 1024;
/// Mulai ukuran ini pekerjaan dibagi ke semua inti.
const PAR: usize = 1 << 16;

#[derive(Clone, Copy)]
enum S { K(f64), V(*const f64), T(usize) }
#[derive(Clone, Copy)]
enum Step { Bin(u8, S, S, usize), Pow(S, f64, usize), Un(Fun, S, usize), Sqrt(S, usize) }
struct Plan { steps: Vec<Step>, out: S, len: usize, rows: usize, cols: usize, regs: usize }
// SAFETY: penunjuk hanya dibaca selama variabel asalnya tidak berubah (lihat `store`)
unsafe impl Sync for Plan {}

fn plan(code: &[Fx], l: &[Option<Value>]) -> Option<Plan> {
    let mut st: Vec<S> = vec![];
    let mut p = Plan { steps: vec![], out: S::K(0.0), len: 0, rows: 0, cols: 0, regs: 0 };
    let mut shape: Option<(usize, usize)> = None;
    let mut load = |i: usize| match l.get(i)?.as_ref()? {
        Value::Scalar(v) => Some(S::K(*v)),
        Value::Tensor(t) if t.data.len() > 1 => { if *shape.get_or_insert((t.rows, t.cols)) != (t.rows, t.cols) { return None; } Some(S::V(t.data.as_ptr())) }
        _ => None,
    };
    fn free(st: &[S]) -> usize { (0..).find(|r| !st.iter().any(|s| matches!(s, S::T(k) if k == r))).unwrap() }
    let two = |k: u8, st: &mut Vec<S>, p: &mut Plan| -> Option<()> {
        let (b, a) = (st.pop()?, st.pop()?);
        st.push(match (a, b) { (S::K(a), S::K(b)) => S::K(bin(k, a, b)), _ if k > 3 => return None, _ => { let d = free(st); p.regs = p.regs.max(d + 1); p.steps.push(Step::Bin(k, a, b, d)); S::T(d) } });
        Some(())
    };
    let ix = |st: &mut Vec<S>, v: usize, n: usize| -> Option<S> {
        let mut q = [0.0; 2];
        for k in (0..n).rev() { let S::K(x) = st.pop()? else { return None }; q[k] = x; }
        let Some(Some(Value::Tensor(t))) = l.get(v) else { return None };
        Some(S::K(t.data[crate::bytecode::at(t.rows, t.cols, t.data.len(), &q[..n])?]))
    };
    for c in code {
        match *c {
            Fx::K(v) => st.push(S::K(v)), Fx::L(i) => { let v = load(i)?; st.push(v); }
            Fx::Ix(v, n) => { let x = ix(&mut st, v, n)?; st.push(x); }
            Fx::LIx(v, i) => { let q = load(i)?; st.push(q); let x = ix(&mut st, v, 1)?; st.push(x); }
            Fx::Add => two(0, &mut st, &mut p)?, Fx::Sub => two(1, &mut st, &mut p)?, Fx::Mul => two(2, &mut st, &mut p)?, Fx::Div => two(3, &mut st, &mut p)?,
            Fx::LL(k, a, b) => { let (a, b) = (load(a)?, load(b)?); st.push(a); st.push(b); two(k, &mut st, &mut p)?; }
            Fx::LK(k, a, b) => { let a = load(a)?; st.push(a); st.push(S::K(b)); two(k, &mut st, &mut p)?; }
            Fx::SL(k, b) => { let b = load(b)?; st.push(b); two(k, &mut st, &mut p)?; }
            Fx::SK(k, b) => { st.push(S::K(b)); two(k, &mut st, &mut p)?; }
            Fx::Pow => { let (S::K(b), a) = (st.pop()?, st.pop()?) else { return None }; st.push(match a { S::K(a) => S::K(if b == 2.0 { a * a } else { a.powf(b) }), a => { let d = free(&st); p.regs = p.regs.max(d + 1); p.steps.push(Step::Pow(a, b, d)); S::T(d) } }); }
            Fx::Sqrt | Fx::F(_) => { let a = st.pop()?; st.push(match (a, *c) { (S::K(a), Fx::F(f)) => S::K(f.eval(a)), (S::K(a), _) => S::K(a.sqrt()), (a, c) => { let d = free(&st); p.regs = p.regs.max(d + 1); p.steps.push(if let Fx::F(f) = c { Step::Un(f, a, d) } else { Step::Sqrt(a, d) }); S::T(d) } }); }
            _ => return None,
        }
    }
    let [out] = st[..] else { return None };
    let (rows, cols) = shape?;
    if matches!(out, S::K(_)) { return None; }
    p.out = out; p.rows = rows; p.cols = cols; p.len = rows * cols;
    Some(p)
}

/// Hitung elemen `o .. o + n` ke register; hasil dikembalikan sebagai irisan.
#[inline(always)]
fn block<'a>(p: &Plan, o: usize, n: usize, r: &'a mut [[f64; N]]) -> &'a [f64] {
    // SAFETY: plan() menjamin tiap penunjuk memuat `len` elemen, dan o + n <= len; register tujuan boleh sama
    // dengan register sumber karena setiap elemen dibaca sebelum ditulis pada posisi yang sama
    unsafe {
        let base = r.as_mut_ptr();
        let src = |s: S| match s { S::V(q) => q.add(o), S::T(k) => (*base.add(k)).as_ptr(), S::K(_) => std::ptr::null() };
        macro_rules! run { ($d:expr, |$i:ident| $e:expr) => {{ let d = (*base.add($d)).as_mut_ptr(); for $i in 0..n { *d.add($i) = $e; } }} }
        macro_rules! op { ($a:expr, $b:expr, $d:expr, $o:tt) => { match ($a, $b) {
            (S::K(x), b) => { let y = src(b); run!($d, |i| x $o *y.add(i)) }
            (a, S::K(y)) => { let x = src(a); run!($d, |i| *x.add(i) $o y) }
            (a, b) => { let (x, y) = (src(a), src(b)); run!($d, |i| *x.add(i) $o *y.add(i)) }
        } } }
        for s in &p.steps {
            match *s {
                Step::Bin(0, a, b, d) => op!(a, b, d, +), Step::Bin(1, a, b, d) => op!(a, b, d, -), Step::Bin(2, a, b, d) => op!(a, b, d, *), Step::Bin(_, a, b, d) => op!(a, b, d, /),
                Step::Pow(a, b, d) => { let x = src(a); if b == 2.0 { run!(d, |i| *x.add(i) * *x.add(i)) } else { run!(d, |i| (*x.add(i)).powf(b)) } }
                Step::Un(f, a, d) => { let x = src(a); if f == Fun::Abs { run!(d, |i| (*x.add(i)).abs()) } else { run!(d, |i| f.eval(*x.add(i))) } }
                Step::Sqrt(a, d) => { let x = src(a); run!(d, |i| (*x.add(i)).sqrt()) }
            }
        }
        std::slice::from_raw_parts(src(p.out), n)
    }
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn block_avx<'a>(p: &Plan, o: usize, n: usize, r: &'a mut [[f64; N]]) -> &'a [f64] { block(p, o, n, r) }
fn eval<'a>(p: &Plan, o: usize, n: usize, r: &'a mut [[f64; N]]) -> &'a [f64] {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") { return unsafe { block_avx(p, o, n, r) }; }
    block(p, o, n, r)
}

struct Out(*mut f64);
unsafe impl Sync for Out {}
fn fill(p: &Plan, d: *mut f64) {
    let d = Out(d);
    let d = &d;
    let part = |r: &mut Vec<[f64; N]>, k: usize| { let (o, n) = (k * N, N.min(p.len - k * N)); let v = eval(p, o, n, r); unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), d.0.add(o), n) } };
    let regs = || vec![[0.0; N]; p.regs];
    let parts = p.len.div_ceil(N);
    #[cfg(feature = "parallel")]
    if p.len >= PAR { return (0..parts).into_par_iter().with_min_len(16).for_each_init(regs, |r, k| part(r, k)); }
    let mut r = regs();
    for k in 0..parts { part(&mut r, k); }
}

/// Nilai ekspresi sebagai larik baru, atau di atas larik `reuse` yang tidak dipakai lagi.
/// `None` bila ada bentuk yang harus ditangani mesin biasa (penyiaran, param(), array N-dimensi, ...).
pub fn value(code: &[Fx], l: &mut [Option<Value>], reuse: &[usize]) -> Option<Value> {
    let p = plan(code, l)?;
    if p.steps.is_empty() { return None; }
    for &s in reuse {
        // Larik tujuan hanya dipakai bila tidak ada variabel lain yang memegang isinya
        if let Some(Some(Value::Tensor(t))) = l.get_mut(s) {
            if t.data.len() == p.len {
                if let Some(d) = t.data.sole() {
                    fill(&p, d.as_mut_ptr());
                    let data = std::mem::take(&mut t.data);
                    return Some(Value::Tensor(Tensor::of(p.rows, p.cols, data)));
                }
            }
        }
    }
    let mut d = crate::nd::alloc(p.len, 0.0).ok()?;
    fill(&p, d.as_mut_ptr());
    Some(Value::Tensor(Tensor::of(p.rows, p.cols, Buf::from(d))))
}

fn start(k: u8) -> f64 { match k { 2 => f64::INFINITY, 3 => f64::NEG_INFINITY, _ => 0.0 } }
fn fold(k: u8, z: f64, v: &[f64]) -> f64 { match k { 2 => v.iter().fold(z, |a, b| a.min(*b)), 3 => v.iter().fold(z, |a, b| a.max(*b)), _ => v.iter().fold(z, |a, b| a + b) } }
/// Jumlah satu potong dengan delapan penampung.
#[inline(always)]
fn lanes(v: &[f64]) -> f64 {
    let mut a = [0.0f64; 8];
    let c = v.chunks_exact(8);
    let rest: f64 = c.remainder().iter().sum();
    for q in c { for j in 0..8 { a[j] += q[j]; } }
    ((a[0] + a[4]) + (a[1] + a[5])) + ((a[2] + a[6]) + (a[3] + a[7])) + rest
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn lanes_avx(v: &[f64]) -> f64 { lanes(v) }
/// Sampai 4096 elemen dijumlahkan berurutan; di atasnya per potong. Hasil tidak bergantung pada banyaknya inti.
fn reduce(k: u8, len: usize, part: impl Fn(usize, usize, &mut Vec<[f64; N]>, &mut dyn FnMut(&[f64])) + Sync, regs: usize) -> f64 {
    let parts = len.div_ceil(N);
    let new = || vec![[0.0; N]; regs];
    if len <= 4096 { let (mut z, mut r) = (start(k), new()); for q in 0..parts { part(q * N, N.min(len - q * N), &mut r, &mut |v| z = fold(k, z, v)); } return if k == 1 { z / len as f64 } else { z }; }
    let one = |r: &mut Vec<[f64; N]>, q: usize| { let mut z = 0.0; part(q * N, N.min(len - q * N), r, &mut |v| z = if k > 1 { fold(k, start(k), v) } else {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") { z = unsafe { lanes_avx(v) }; return; }
        lanes(v) }); z };
    #[cfg(feature = "parallel")]
    let v: Vec<f64> = if len >= PAR { (0..parts).into_par_iter().with_min_len(16).map_init(new, |r, q| one(r, q)).collect() } else { let mut r = new(); (0..parts).map(|q| one(&mut r, q)).collect() };
    #[cfg(not(feature = "parallel"))]
    let v: Vec<f64> = { let mut r = new(); (0..parts).map(|q| one(&mut r, q)).collect() };
    let z = fold(k, start(k), &v);
    if k == 1 { z / len as f64 } else { z }
}
/// 0 = sum, 1 = mean, 2 = min, 3 = max dari larik yang sudah ada.
pub fn of(k: u8, d: &[f64]) -> f64 { reduce(k, d.len(), |o, n, _, f| f(&d[o..o + n]), 0) }
/// `sum(x * y)` dan sejenisnya tanpa membuat larik x * y.
pub fn total(k: u8, code: &[Fx], l: &[Option<Value>]) -> Option<f64> {
    let p = plan(code, l)?;
    Some(reduce(k, p.len, |o, n, r, f| f(eval(&p, o, n, r)), p.regs))
}
