//! Perulangan angka murni dijalankan pada register f64, tanpa membungkus nilai satu per satu.
//! Bila syaratnya tidak terpenuhi (tipe lain, indeks di luar batas), eksekusi kembali ke
//! awal pernyataan yang sama di VM biasa, sehingga hasil dan pesan galatnya tidak berubah.
use std::collections::HashMap;
use crate::bytecode::{OpCode, Value};
use crate::symbolic::Fun;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

#[path = "simd.rs"]
mod simd;
#[cfg(feature = "jit")]
#[path = "native.rs"]
mod native;

type R = u8;
#[derive(Clone, Copy, Debug)]
enum I {
    Add(R, R, R), Sub(R, R, R), Mul(R, R, R), Div(R, R, R), Mod(R, R, R), Pow(R, R, R), Cmp(u8, R, R, R), Mov(R, R), Un(u8, R, R), Bi(u8, R, R, R), Sqrt(R, R),
    Jf(R, u32), Jmp(u32), JnLt(R, R, u32), JnCmp(u8, R, R, u32),
    Ld1(R, u8, R, u32), Ld2(R, u8, R, R, u32), St1(u8, R, R, u32), St2(u8, R, R, R, u32),
    /// n indeks berurutan mulai register sementara ke-p; nilai yang ditulis ada sesudahnya
    LdN(R, u8, u8, u8, u32), StN(u8, u8, u8, u32),
    Exit(u32),
    /// Kerjakan perulangan terdalam nomor ke-k secara vektor sampai batas di register kedua
    Vec(u16, R),
    /// Bagi baris perulangan (pencacah, batas) ke beberapa inti; `Lim` menghentikan tiap bagian di batasnya
    Par(R, R), Lim(R),
}
const LIM: R = 127;
const PARK: u32 = u32::MAX - 1;
/// Fungsi angka yang boleh dipakai di dalam perulangan cepat.
type F1 = extern "C" fn(f64) -> f64;
type F2 = extern "C" fn(f64, f64) -> f64;
macro_rules! un { ($($n:literal $f:ident $e:expr;)*) => { $(extern "C" fn $f(x: f64) -> f64 { let g: fn(f64) -> f64 = $e; g(x) })* const UN: &[(&str, F1)] = &[$(($n, $f)),*]; } }
un! { "sin" u_sin f64::sin; "cos" u_cos f64::cos; "tan" u_tan f64::tan; "exp" u_exp f64::exp; "log" u_log f64::ln; "abs" u_abs f64::abs; "tanh" u_tanh f64::tanh; "asin" u_asin f64::asin; "acos" u_acos f64::acos; "atan" u_atan f64::atan; "sinh" u_sinh f64::sinh; "cosh" u_cosh f64::cosh; "floor" u_floor f64::floor; "ceil" u_ceil f64::ceil; "round" u_round f64::round; "sign" u_sign |x| Fun::Sign.eval(x); "log10" u_log10 f64::log10; "log2" u_log2 f64::log2; }
extern "C" fn b_min(a: f64, b: f64) -> f64 { a.min(b) }
extern "C" fn b_max(a: f64, b: f64) -> f64 { a.max(b) }
extern "C" fn b_atan2(a: f64, b: f64) -> f64 { a.atan2(b) }
const BI: &[(&str, F2)] = &[("min", b_min), ("max", b_max), ("atan2", b_atan2)];
#[cfg(feature = "jit")] extern "C" fn rem(a: f64, b: f64) -> f64 { a % b }
#[cfg(feature = "jit")] extern "C" fn pow(a: f64, b: f64) -> f64 { if b == 2.0 { a * a } else { a.powf(b) } }

/// Array yang dipakai wilayah: penunjuk, banyak elemen, baris, kolom, dan dimensi (3 ke atas).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Ten { p: *mut f64, n: usize, rows: usize, cols: usize, d: *const usize, nd: usize }
// SAFETY: dibagi antarutas hanya bila tiap utas menulis baris yang berbeda (lihat `Par`)
unsafe impl Sync for Ten {}
unsafe impl Send for Ten {}

/// Perulangan luar yang putarannya saling bebas: variabel cacah, batas akhirnya, dan (bila penjumlahan) penampungnya.
#[derive(Debug, Clone, Copy)]
pub struct Par { pub i: usize, pub hi: usize, pub acc: Option<(usize, u8)>, pub done: usize }

#[derive(Default)]
struct Hot { heat: AtomicU32, #[cfg(feature = "jit")] native: std::sync::OnceLock<Option<native::Native>> }
impl std::fmt::Debug for Hot { fn fmt(&self, _: &mut std::fmt::Formatter) -> std::fmt::Result { Ok(()) } }

#[derive(Debug)]
pub struct Region { code: Vec<I>, scalars: Vec<usize>, written: Vec<bool>, need: Vec<bool>, tensors: Vec<usize>, tw: Vec<bool>, consts: Vec<(R, f64)>, heads: Vec<u32>, kernels: Vec<simd::Kernel>, row_set: HashMap<u32, Vec<R>>, pub par: Option<Par>, hot: Hot }

#[inline(always)]
fn cmp(k: u8, a: f64, b: f64) -> bool { match k { 0 => a < b, 1 => a > b, 2 => a <= b, 3 => a >= b, 4 => (a - b).abs() < 1e-12, _ => (a - b).abs() >= 1e-12 } }

struct Tr<'a> { sums: &'a [(usize, u8)], ins: &'a [OpCode], consts: &'a [Value], h: usize, b: usize, sc: Vec<usize>, wr: Vec<bool>, te: Vec<usize>, tw: Vec<bool>, ks: Vec<f64> }
const T0: usize = 224; // register sementara 224..=255, tetapan 128..=223, variabel 0..=127

impl<'a> Tr<'a> {
    fn var(&mut self, s: usize) -> Option<R> { let i = self.sc.iter().position(|x| *x == s).unwrap_or_else(|| { self.sc.push(s); self.wr.push(false); self.sc.len() - 1 }); (i < 127).then_some(i as R) }
    fn ten(&mut self, s: usize) -> Option<u8> { let i = self.te.iter().position(|x| *x == s).unwrap_or_else(|| { self.te.push(s); self.tw.push(false); self.te.len() - 1 }); (i < 32).then_some(i as u8) }
    fn k(&mut self, v: f64) -> Option<R> { let i = self.ks.iter().position(|x| x.to_bits() == v.to_bits()).unwrap_or_else(|| { self.ks.push(v); self.ks.len() - 1 }); (i < 96).then_some((128 + i) as R) }
    fn go(mut self) -> Option<Region> {
        let (h, b) = (self.h, self.b);
        let ins = self.ins;
        let mut leader = vec![false; b - h + 2];
        for op in &ins[h..=b] { if let OpCode::Jump(t) | OpCode::JumpIfFalse(t) = op { if (h..=b).contains(t) { leader[t - h] = true; } } }
        let mut depth: HashMap<usize, usize> = HashMap::new();
        let mut pos = vec![0u32; b - h + 1];
        let mut code: Vec<I> = vec![];
        let mut st: Vec<R> = vec![];
        let mut dead = false;
        let mut resume = h as u32;
        // dst instruksi terakhir boleh dialihkan bila masih dalam blok yang sama
        let mut fresh = false;
        fn flush(st: &mut [R], code: &mut Vec<I>) { for (p, r) in st.iter_mut().enumerate() { if *r as usize != T0 + p { code.push(I::Mov((T0 + p) as R, *r)); *r = (T0 + p) as R; } } }
        for i in h..=b {
            if leader[i - h] {
                if dead { let d = *depth.get(&i)?; st = (0..d).map(|p| (T0 + p) as R).collect(); dead = false; }
                else { flush(&mut st, &mut code); if depth.get(&i).map_or(false, |d| *d != st.len()) { return None; } depth.insert(i, st.len()); }
                fresh = false;
            } else if dead { pos[i - h] = code.len() as u32; continue; }
            pos[i - h] = code.len() as u32;
            if st.is_empty() { resume = i as u32; }
            if st.len() >= 30 { return None; }
            macro_rules! two { ($f:expr) => {{ let y = st.pop()?; let x = st.pop()?; let d = (T0 + st.len()) as R; code.push($f(d, x, y)); st.push(d); fresh = true; }} }
            macro_rules! c2 { ($k:expr) => {{ let y = st.pop()?; let x = st.pop()?; let d = (T0 + st.len()) as R; code.push(I::Cmp($k, d, x, y)); st.push(d); fresh = true; }} }
            macro_rules! one { ($f:expr) => {{ let x = st.pop()?; let d = (T0 + st.len()) as R; code.push($f(d, x)); st.push(d); fresh = true; }} }
            match &ins[i] {
                OpCode::LoadConst(c) => match &self.consts[*c] { Value::Scalar(v) => { let r = self.k(*v)?; st.push(r); fresh = false; } _ => return None },
                OpCode::LoadVar(s) | OpCode::TakeVar(s) => { let r = self.var(*s)?; st.push(r); fresh = false; }
                OpCode::Add => two!(I::Add), OpCode::Sub => two!(I::Sub), OpCode::Mul => two!(I::Mul), OpCode::Div => two!(I::Div), OpCode::Mod => two!(I::Mod),
                OpCode::Lt => c2!(0), OpCode::Gt => c2!(1), OpCode::Le => c2!(2), OpCode::Ge => c2!(3), OpCode::Eq => c2!(4), OpCode::Neq => c2!(5),
                OpCode::CallNative { name, arity } => match (name.as_str(), *arity) {
                    ("pow", 2) => two!(I::Pow), ("sqrt", 1) => one!(I::Sqrt),
                    (n, 1) => { let g = UN.iter().position(|f| f.0 == n)? as u8; one!(|d, x| I::Un(g, d, x)) }
                    (n, 2) => { let g = BI.iter().position(|f| f.0 == n)? as u8; two!(|d, x, y| I::Bi(g, d, x, y)) }
                    _ => return None,
                },
                OpCode::GetIndex { slot, n } => {
                    let t = self.ten(*slot)?;
                    if *n > 2 {
                        let p = st.len().checked_sub(*n)?;
                        flush(&mut st, &mut code);
                        st.truncate(p);
                        let d = (T0 + p) as R;
                        code.push(I::LdN(d, t, p as u8, *n as u8, resume));
                        st.push(d); fresh = true;
                        continue;
                    }
                    let j = if *n == 2 { st.pop()? } else { 0 };
                    let k = st.pop()?;
                    let d = (T0 + st.len()) as R;
                    code.push(if *n == 2 { I::Ld2(d, t, k, j, resume) } else { I::Ld1(d, t, k, resume) });
                    st.push(d); fresh = true;
                }
                OpCode::SetIndex { slot, n } => {
                    if st.len() != n + 1 { return None; }
                    let t = self.ten(*slot)?;
                    self.tw[t as usize] = true;
                    if *n > 2 { flush(&mut st, &mut code); code.push(I::StN(t, 0, *n as u8, resume)); st.clear(); fresh = false; continue; }
                    code.push(if *n == 2 { I::St2(t, st[0], st[1], st[2], resume) } else { I::St1(t, st[0], st[1], resume) });
                    st.clear(); fresh = false;
                }
                OpCode::StoreVar(s) => {
                    let x = st.pop()?;
                    let d = self.var(*s)?;
                    // Nilai lama yang masih menunggu di tumpukan tidak boleh ikut berubah
                    if st.contains(&d) { return None; }
                    self.wr[d as usize] = true;
                    let mut done = false;
                    if fresh && x as usize == T0 + st.len() {
                        if let Some(I::Add(r, ..) | I::Sub(r, ..) | I::Mul(r, ..) | I::Div(r, ..) | I::Mod(r, ..) | I::Pow(r, ..) | I::Cmp(_, r, ..) | I::Un(_, r, _) | I::Bi(_, r, ..) | I::Sqrt(r, _) | I::Ld1(r, ..) | I::Ld2(r, ..) | I::LdN(r, ..)) = code.last_mut() { if *r == x { *r = d; done = true; } }
                    }
                    if !done { code.push(I::Mov(d, x)); }
                    fresh = false;
                }
                OpCode::JumpIfFalse(t) => {
                    let x = st.pop()?;
                    let mut j = I::Jf(x, *t as u32);
                    if fresh && st.is_empty() { if let Some(I::Cmp(k, d, p, q)) = code.last().copied() { if d == x { code.pop(); j = if k == 0 { I::JnLt(p, q, *t as u32) } else { I::JnCmp(k, p, q, *t as u32) }; } } }
                    flush(&mut st, &mut code);
                    code.push(j);
                    if (h..=b).contains(t) { if *depth.entry(*t).or_insert(st.len()) != st.len() { return None; } } else if !st.is_empty() { return None; }
                    fresh = false;
                }
                OpCode::Jump(t) => {
                    flush(&mut st, &mut code);
                    code.push(I::Jmp(*t as u32));
                    if (h..=b).contains(t) { if *depth.entry(*t).or_insert(st.len()) != st.len() { return None; } } else if !st.is_empty() { return None; }
                    dead = true; fresh = false;
                }
                _ => return None,
            }
        }
        if !dead { return None; }
        // satu slot tidak boleh dipakai sebagai angka sekaligus tensor
        if self.te.iter().any(|t| self.sc.contains(t)) { return None; }
        let mut ex: HashMap<u32, u32> = HashMap::new();
        for k in 0..code.len() {
            let mut c = code[k];
            if let I::Jf(_, t) | I::Jmp(t) | I::JnLt(_, _, t) | I::JnCmp(_, _, _, t) = &mut c {
                *t = if (h..=b).contains(&(*t as usize)) { pos[*t as usize - h] } else { *ex.entry(*t).or_insert_with(|| { code.push(I::Exit(*t)); code.len() as u32 - 1 }) };
            }
            code[k] = c;
        }
        let consts: Vec<(R, f64)> = self.ks.iter().enumerate().map(|(i, v)| ((128 + i) as R, *v)).collect();
        let mut heads: Vec<u32> = code.iter().enumerate().filter_map(|(p, c)| match c { I::Jmp(t) if *t as usize <= p => Some(*t), _ => None }).collect();
        heads.sort_unstable(); heads.dedup();
        let need = needed(&code, self.sc.len());
        let sums: HashMap<R, u8> = self.sums.iter().filter_map(|(s, k)| self.sc.iter().position(|x| x == s).map(|r| (r as R, *k))).collect();
        let (code, kernels) = speed(code, &consts, &sums);
        let mut heads: Vec<u32> = code.iter().enumerate().filter_map(|(p, c)| match c { I::Jmp(t) if *t as usize <= p => Some(*t), _ => None }).collect();
        heads.sort_unstable(); heads.dedup();
        let mut row_set = HashMap::new();
        for (h, c) in code.iter().enumerate() { if let I::Lim(_) = c {
            let e = code.iter().enumerate().find(|(p, c)| *p > h && matches!(c, I::Jmp(t) if *t as usize == h))?.0;
            let v: Vec<R> = code[h..e].iter().filter_map(defs).chain(code[h..e].iter().filter_map(|c| if let I::Vec(k, _) = c { Some(&kernels[*k as usize]) } else { None }).flat_map(|k: &simd::Kernel| k.out.iter().map(|o| o.0))).collect();
            row_set.insert(h as u32, v);
        } }
        Some(Region { row_set, code, scalars: self.sc, written: self.wr, need, tensors: self.te, tw: self.tw, consts, heads, kernels, par: None, hot: Hot::default() })
    }
}

/// Sisipkan pintu masuk vektor dan pembagian baris di depan perulangan yang memenuhi syarat.
fn speed(code: Vec<I>, consts: &[(R, f64)], sums: &HashMap<R, u8>) -> (Vec<I>, Vec<simd::Kernel>) {
    let mut add: HashMap<usize, (Vec<I>, bool)> = HashMap::new();
    let mut kernels = vec![];
    for (e, c) in code.iter().enumerate() {
        let I::Jmp(h) = *c else { continue };
        let h = h as usize;
        if h > e || add.contains_key(&h) { continue; }
        let Some(c0) = code[h..e].iter().position(|c| target(c).is_some()).map(|p| p + h) else { continue };
        let I::JnLt(i, lim, _) = code[c0] else { continue };
        let mut pre = code[h..c0].to_vec();
        if pre.iter().any(|c| !matches!(c, I::Add(..) | I::Sub(..) | I::Mul(..) | I::Div(..) | I::Mov(..)) || defs(c).is_some_and(|d| (d as usize) < T0)) { continue; }
        // Satu-satunya lompatan ke kepala harus lompatan mundur ini
        if code.iter().enumerate().any(|(p, c)| p != e && target(c) == Some(h as u32) && p > h) { continue; }
        if let Some(k) = simd::kernel(&code, h, e, consts, sums) { pre.push(I::Vec(kernels.len() as u16, lim)); kernels.push(k); add.insert(h, (pre, false)); }
        else if simd::rows(&code, h, e, consts).is_some() { pre.push(I::Par(i, lim)); add.insert(h, (pre, true)); }
    }
    // Hanya perulangan baris terluar yang dibagi
    let span: Vec<(usize, usize)> = add.iter().filter(|a| a.1 .1).map(|(h, _)| (*h, code.iter().rposition(|c| matches!(c, I::Jmp(t) if *t as usize == *h)).unwrap())).collect();
    add.retain(|h, a| !a.1 || !span.iter().any(|(p, q)| p < h && *h < *q));
    let (mut at, mut back, mut out) = (vec![0u32; code.len()], vec![0u32; code.len()], vec![]);
    for (p, c) in code.iter().enumerate() {
        at[p] = out.len() as u32;
        if let Some((pre, par)) = add.remove(&p) { out.extend(pre); back[p] = out.len() as u32; if par { let I::JnLt(i, ..) = *code[p..].iter().find(|c| target(c).is_some()).unwrap() else { unreachable!() }; out.push(I::Lim(i)); } } else { back[p] = at[p]; }
        out.push(*c);
    }
    let mut old = 0;
    for k in 0..out.len() {
        while old + 1 < code.len() && at[old + 1] as usize <= k { old += 1; }
        if let I::Jf(_, t) | I::Jmp(t) | I::JnLt(_, _, t) | I::JnCmp(_, _, _, t) = &mut out[k] { let q = *t as usize; *t = if q <= old { back[q] } else { at[q] }; }
    }
    (out, kernels)
}
fn defs(c: &I) -> Option<R> {
    Some(match *c { I::Add(d, ..) | I::Sub(d, ..) | I::Mul(d, ..) | I::Div(d, ..) | I::Mod(d, ..) | I::Pow(d, ..) | I::Cmp(_, d, ..) | I::Mov(d, _) | I::Un(_, d, _) | I::Sqrt(d, _) | I::Bi(_, d, ..) | I::Ld1(d, ..) | I::Ld2(d, ..) | I::LdN(d, ..) => d, _ => return None })
}
fn uses(c: &I) -> Vec<R> {
    match *c {
        I::Add(_, a, b) | I::Sub(_, a, b) | I::Mul(_, a, b) | I::Div(_, a, b) | I::Mod(_, a, b) | I::Pow(_, a, b) | I::Cmp(_, _, a, b) | I::Bi(_, _, a, b) | I::JnLt(a, b, _) | I::JnCmp(_, a, b, _) => vec![a, b],
        I::Mov(_, a) | I::Un(_, _, a) | I::Sqrt(_, a) | I::Jf(a, _) | I::Ld1(_, _, a, _) => vec![a],
        I::Ld2(_, _, a, b, _) | I::St1(_, a, b, _) => vec![a, b],
        I::St2(_, a, b, c, _) => vec![a, b, c],
        I::LdN(_, _, q, n, _) => (0..n).map(|k| (T0 + (q + k) as usize) as R).collect(),
        I::StN(_, q, n, _) => (0..=n).map(|k| (T0 + (q + k) as usize) as R).collect(),
        I::Jmp(_) | I::Exit(_) | I::Vec(..) | I::Par(..) | I::Lim(_) => vec![],
    }
}
fn target(c: &I) -> Option<u32> { match *c { I::Jf(_, t) | I::Jmp(t) | I::JnLt(_, _, t) | I::JnCmp(_, _, _, t) => Some(t), _ => None } }
/// Variabel yang mungkin dibaca sebelum diisi di dalam wilayah. Yang lain boleh belum punya nilai saat masuk.
fn needed(code: &[I], n: usize) -> Vec<bool> {
    let mut have = vec![u128::MAX; code.len()];
    let mut todo = vec![(0usize, 0u128)];
    while let Some((p, h)) = todo.pop() {
        if p >= code.len() || have[p] & h == have[p] && have[p] != u128::MAX { continue; }
        have[p] &= h;
        let mut h = have[p];
        if let Some(d) = defs(&code[p]) { if d < 128 { h |= 1 << d; } }
        if let Some(t) = target(&code[p]) { todo.push((t as usize, h)); }
        if !matches!(code[p], I::Jmp(_) | I::Exit(_)) { todo.push((p + 1, h)); }
    }
    let mut need = vec![false; n];
    for (c, h) in code.iter().zip(&have) { for r in uses(c) { if r < 128 && h >> r & 1 == 0 { need[r as usize] = true; } } }
    need
}
/// Tanda variabel yang belum punya nilai; tepat sama sebagai f64 dan i64.
const UNSET: f64 = i64::MIN as f64;

#[inline(always)]
fn flat(d: &[usize], ix: &[f64]) -> Option<usize> {
    if d.len() != ix.len() { return None; }
    let mut k = 0usize;
    for (n, x) in d.iter().zip(ix) { let i = *x as usize; if i as f64 != *x || i >= *n { return None; } k = k * n + i; }
    Some(k)
}

/// (kepala, wilayah) tiap perulangan terluar yang seluruh isinya angka dan tensor.
pub fn find(ins: &[OpCode], consts: &[Value], sums: &[(usize, u8)]) -> Vec<(usize, Region)> {
    let mut l: HashMap<usize, usize> = HashMap::new();
    for (b, op) in ins.iter().enumerate() { if let OpCode::Jump(h) = op { if *h <= b { l.insert(*h, b); } } }
    let mut l: Vec<_> = l.into_iter().collect();
    l.sort_by_key(|(h, b)| (*h, std::cmp::Reverse(*b)));
    let (mut out, mut end) = (vec![], 0);
    for (h, b) in l {
        if h < end { continue; }
        if let Some(r) = (Tr { sums, ins, consts, h, b, sc: vec![], wr: vec![], te: vec![], tw: vec![], ks: vec![] }).go() { end = b + 1; out.push((h, r)); }
    }
    out
}

/// Putaran sebelum perulangan dianggap panas dan diterjemahkan ke kode mesin.
#[cfg(feature = "jit")]
const HOT: u32 = 3000;
/// Daftar angka sampai sepanjang ini boleh dibaca dari perulangan cepat (disalin sekali saat masuk).
const LIST: usize = 4096;

/// Jalankan wilayah; Some(ip) tempat VM melanjutkan, None bila syarat masuk tidak terpenuhi.
/// `halt` ditanya sesekali; bila benar, perulangan ditinggalkan (hasil `usize::MAX`).
pub fn run(r: &Region, l: &mut [Option<Value>], halt: &(dyn Fn() -> bool + Sync)) -> Option<usize> {
    let mut g = [0.0f64; 256];
    let mut none = 0u128;
    for (i, s) in r.scalars.iter().enumerate() { match l.get(*s) { Some(Some(Value::Scalar(v))) => g[i] = *v, _ if !r.need[i] && matches!(l.get(*s), None | Some(None)) => { if *s >= l.len() { return None; } g[i] = UNSET; none |= 1 << i; } _ => return None } }
    let mut lists: Vec<Vec<f64>> = vec![];
    for (s, w) in r.tensors.iter().zip(&r.tw) { match l.get(*s) {
        Some(Some(Value::Tensor(_) | Value::Nd(_))) => {}
        Some(Some(Value::List(x))) if !w && x.len() <= LIST => { let mut v = Vec::with_capacity(x.len()); for q in x { if let Value::Scalar(q) = q { v.push(*q) } else { return None; } } lists.push(v); }
        _ => return None,
    } }
    for (k, v) in &r.consts { g[*k as usize] = *v; }
    g[LIM as usize] = f64::INFINITY;
    let mut li = lists.iter();
    let t: Vec<Ten> = r.tensors.iter().zip(&r.tw).map(|(s, w)| match l[*s].as_mut().unwrap() {
        Value::Tensor(t) => { let (rows, cols) = (t.rows, t.cols); let (p, n) = if *w { let d = &mut *t.data; (d.as_mut_ptr(), d.len()) } else { (t.data.as_ptr() as *mut f64, t.data.len()) }; Ten { p, n, rows, cols, d: std::ptr::null(), nd: 0 } }
        Value::Nd(t) => { let (p, n) = if *w { let d = &mut *std::sync::Arc::make_mut(t).data; (d.as_mut_ptr(), d.len()) } else { (t.data.as_ptr() as *mut f64, t.data.len()) }; Ten { p, n, rows: 0, cols: 0, d: t.dims.as_ptr(), nd: t.dims.len() } }
        _ => { let v = li.next().unwrap(); Ten { p: v.as_ptr() as *mut f64, n: v.len(), rows: 0, cols: 0, d: std::ptr::null(), nd: 0 } }
    }).collect();
    let ip = go(r, &mut g, &t, halt);
    for (i, s) in r.scalars.iter().enumerate() { if r.written[i] && !(none >> i & 1 == 1 && g[i] == UNSET) { l[*s] = Some(Value::Scalar(g[i])); } }
    Some(if ip == u32::MAX { usize::MAX } else { ip as usize })
}

#[cfg(feature = "jit")]
extern "C" fn ask(c: *const std::ffi::c_void) -> i32 { let f = unsafe { &**(c as *const &(dyn Fn() -> bool + Sync)) }; f() as i32 }

#[cfg(feature = "jit")]
extern "C" fn vec_call(r: *const Region, k: i64, io: *mut f64, hi: f64, t: *const Ten, many: i64, c: *const std::ffi::c_void) {
    // SAFETY: semua penunjuk berasal dari `hot`, yang hidup selama kode mesin berjalan
    let r = unsafe { &*r };
    let k = &r.kernels[k as usize];
    simd::all(k, unsafe { std::slice::from_raw_parts_mut(io, k.size()) }, hi, unsafe { std::slice::from_raw_parts(t, r.tensors.len()) }, many != 0, || ask(c) != 0);
}
/// Bagi baris i..hi ke semua inti. 0 = lanjutkan seperti biasa dari register; selain itu kode keluar.
#[cfg(feature = "jit")]
extern "C" fn par_call(r: *const Region, g: *mut f64, t: *const Ten, c: *const std::ffi::c_void, ih: i64) -> u32 {
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        // SAFETY: lihat vec_call; g menunjuk ke 256 register
        let (r, g) = unsafe { (&*r, &mut *(g as *mut [f64; 256])) };
        let t = unsafe { std::slice::from_raw_parts(t, r.tensors.len()) };
        let halt = unsafe { *(c as *const &(dyn Fn() -> bool + Sync)) };
        let (i, h) = ((ih & 255) as usize, (ih >> 8 & 255) as usize);
        let head = (ih >> 16) as i64;
        let Some(Some(f)) = r.hot.native.get().map(|n| n.as_ref().map(|n| n.f)) else { return 0 };
        let call = |g: &mut [f64; 256]| f(g.as_mut_ptr(), t.as_ptr(), &halt as *const _ as *const std::ffi::c_void, ask, head);
        let (lo, hi) = (g[i], g[h]);
        if rayon::current_num_threads() < 2 || !(lo.fract() == 0.0 && lo.abs() < 1e15 && hi < 1e15) { return 0; }
        let n = (hi - lo).ceil() as usize;
        // Baris pertama dijalankan di sini untuk menaksir beratnya
        let m = (n / 256).max(1);
        g[LIM as usize] = lo + m as f64;
        let t0 = std::time::Instant::now();
        let e = call(g);
        g[LIM as usize] = f64::INFINITY;
        if e != PARK { return e; }
        let left = n - m;
        if t0.elapsed().as_secs_f64() * (left as f64 / m as f64) < 5e-5 { return 0; }
        let lo = g[i];
        let parts = left.min(4 * rayon::current_num_threads());
        let mut base = *g;
        for (k, w) in r.written.iter().enumerate() { if *w && k != i { base[k] = UNSET; } }
        // Yang dibaca di dalam baris selalu diisi dulu di baris itu, kecuali nilai yang tidak ditulis di dalamnya
        for k in 0..r.written.len() { if !r.row_set[&r.heads[head as usize]].contains(&(k as R)) { base[k] = g[k]; } }
        let out: Vec<(u32, Box<[f64; 256]>)> = (0..parts).into_par_iter().map(|q| { let mut w = Box::new(base); w[i] = lo + (left * q / parts) as f64; w[LIM as usize] = lo + (left * (q + 1) / parts) as f64; (call(&mut w), w) }).collect();
        for (e, w) in out {
            for k in 0..r.written.len() { if base[k] == UNSET && w[k] == UNSET { continue; } if k == i || base[k] == UNSET { g[k] = w[k]; } }
            if e != PARK { return e; }
        }
        g[LIM as usize] = f64::INFINITY;
    }
    #[cfg(not(feature = "parallel"))]
    let _ = (r, g, t, c, ih);
    0
}

#[cfg(feature = "jit")]
impl Region {
    /// Kode mesin wilayah ini bila sudah panas dan cocok dengan nilai sekarang.
    fn native(&self, g: &[f64; 256], t: &[Ten]) -> Option<&native::Native> {
        let ranks: HashMap<usize, usize> = self.code.iter().filter_map(|c| match c { I::LdN(_, s, _, n, _) | I::StN(s, _, n, _) => Some((*s as usize, *n as usize)), _ => None }).collect();
        if self.code.iter().any(|c| match c { I::LdN(_, s, _, n, _) | I::StN(s, _, n, _) => t[*s as usize].nd != *n as usize, _ => false }) { return None; }
        let n = self.hot.native.get_or_init(|| native::build(&self.code, &self.consts, self.scalars.len(), &self.written, self.tensors.len(), &ranks, &self.heads, &self.kernels, self, g).ok()).as_ref()?;
        n.ints.iter().all(|r| native::whole(g[*r as usize]) || g[*r as usize] == UNSET).then_some(n)
    }
    fn hot(&self, n: &native::Native, g: &mut [f64; 256], t: &[Ten], halt: &(dyn Fn() -> bool + Sync), at: u32) -> u32 {
        let call = |g: &mut [f64; 256], at: u32| (n.f)(g.as_mut_ptr(), t.as_ptr(), &halt as *const _ as *const std::ffi::c_void, ask, self.heads.iter().position(|h| *h == at).map_or(-1, |k| k as i64));
        #[cfg(feature = "parallel")]
        if let Some(p) = self.par {
            use rayon::prelude::*;
            let reg = |s: usize| self.scalars.iter().position(|x| *x == s);
            if let (Some(i), Some(h)) = (reg(p.i), reg(p.hi)) {
                let hi = g[h];
                let left = hi - g[i] - 1.0;
                if left >= 2.0 && left < 9e15 {
                    // Selesaikan putaran yang sedang berjalan, lalu bagi sisanya
                    g[h] = g[i] + 1.0;
                    let e = call(g, at);
                    g[h] = hi;
                    if e != p.done as u32 { return e; }
                    let (lo, n) = (g[i] as u64, hi.ceil() as u64 - g[i] as u64);
                    let acc = p.acc.and_then(|(s, k)| Some((reg(s)?, k)));
                    // Penjumlahan dibagi menjadi 64 bagian tetap, supaya hasilnya sama di komputer mana pun
                    let parts = n.min(if acc.is_some() { 64 } else { 4 * rayon::current_num_threads() as u64 });
                    let start = [0.0, f64::INFINITY, f64::NEG_INFINITY, 1.0];
                    let base = *g;
                    let out: Vec<(u32, Box<[f64; 256]>)> = (0..parts).into_par_iter().map(|q| {
                        let mut w = Box::new(base);
                        w[i] = (lo + n * q / parts) as f64; w[h] = (lo + n * (q + 1) / parts) as f64;
                        if let Some((a, k)) = acc { w[a] = start[k as usize]; }
                        w[LIM as usize] = w[h];
                        let e = call(&mut w, u32::MAX);
                        (if e == PARK { p.done as u32 } else { e }, w)
                    }).collect();
                    let mut total = acc.map(|(a, _)| g[a]);
                    for (e, w) in out {
                        *g = *w; g[h] = hi; g[LIM as usize] = f64::INFINITY;
                        if let (Some((a, k)), Some(z)) = (acc, &mut total) { *z = join(k, *z, w[a]); g[a] = *z; }
                        if e != p.done as u32 { return e; }
                    }
                    return p.done as u32;
                }
            }
        }
        call(g, at)
    }
}
/// Gabungkan dua hasil bagian: jumlah, terkecil, terbesar, hasil kali.
#[cfg(all(feature = "jit", feature = "parallel"))]
fn join(k: u8, a: f64, b: f64) -> f64 { match k { 0 => a + b, 1 => a.min(b), 2 => a.max(b), _ => a * b } }

fn go(r: &Region, g: &mut [f64; 256], t: &[Ten], halt: &(dyn Fn() -> bool + Sync)) -> u32 {
    let mut left = 1u32 << 16;
    #[cfg(feature = "jit")]
    let mut warm = r.hot.heat.load(Relaxed);
    #[cfg(feature = "jit")]
    if warm >= HOT { if let Some(n) = r.native(g, t) { return r.hot(n, g, t, halt, 0); } }
    macro_rules! g { ($x:expr) => { g[$x as usize] } }
    let mut io: Vec<f64> = vec![];
    #[inline(always)]
    fn ix(x: f64) -> usize { let k = x as usize; if k as f64 == x { k } else { usize::MAX } }
    // SAFETY: setiap akses sudah dibandingkan dengan panjang array lebih dulu
    macro_rules! at { ($m:expr, $k:expr) => { unsafe { &mut *$m.p.add($k) } } }
    macro_rules! nd { ($m:expr, $q:expr, $n:expr) => { if $m.nd == 0 { None } else { flat(unsafe { std::slice::from_raw_parts($m.d, $m.nd) }, &g[T0 + $q as usize..][..$n as usize]) } } }
    let mut p = 0usize;
    let ip = loop {
        let c = r.code[p];
        p += 1;
        match c {
            I::Add(d, a, b) => g!(d) = g!(a) + g!(b), I::Sub(d, a, b) => g!(d) = g!(a) - g!(b), I::Mul(d, a, b) => g!(d) = g!(a) * g!(b), I::Div(d, a, b) => g!(d) = g!(a) / g!(b),
            I::Mod(d, a, b) => g!(d) = g!(a) % g!(b),
            I::Pow(d, a, b) => g!(d) = if g!(b) == 2.0 { g!(a) * g!(a) } else { g!(a).powf(g!(b)) },
            I::Cmp(k, d, a, b) => g!(d) = cmp(k, g!(a), g!(b)) as u8 as f64,
            I::Mov(d, a) => g!(d) = g!(a),
            I::Un(f, d, a) => g!(d) = UN[f as usize].1(g!(a)),
            I::Bi(f, d, a, b) => g!(d) = BI[f as usize].1(g!(a), g!(b)),
            I::Sqrt(d, a) => g!(d) = g!(a).sqrt(),
            I::Jf(a, q) => if g!(a) == 0.0 { p = q as usize },
            I::Jmp(q) => {
                let _back = (q as usize) < p;
                p = q as usize; left -= 1; if left == 0 { left = 1 << 16; if halt() { break u32::MAX; } }
                #[cfg(feature = "jit")]
                if _back { warm = warm.saturating_add(1); if warm == HOT { r.hot.heat.store(HOT, Relaxed); if let Some(n) = r.native(g, t) { return r.hot(n, g, t, halt, q); } } }
            }
            I::JnLt(a, b, q) => if !(g!(a) < g!(b)) { p = q as usize },
            I::JnCmp(k, a, b, q) => if !cmp(k, g!(a), g!(b)) { p = q as usize },
            I::Ld1(d, s, i, e) => { let (m, k) = (&t[s as usize], ix(g!(i))); if k >= m.n { break e; } g!(d) = *at!(m, k); }
            I::St1(s, i, v, e) => { let (m, k) = (&t[s as usize], ix(g!(i))); if k >= m.n { break e; } *at!(m, k) = g!(v); }
            I::Ld2(d, s, i, j, e) => { let m = &t[s as usize]; let (i, j) = (ix(g!(i)), ix(g!(j))); if i >= m.rows || j >= m.cols { break e; } g!(d) = *at!(m, i * m.cols + j); }
            I::St2(s, i, j, v, e) => { let m = &t[s as usize]; let (i, j) = (ix(g!(i)), ix(g!(j))); if i >= m.rows || j >= m.cols { break e; } *at!(m, i * m.cols + j) = g!(v); }
            I::LdN(d, s, q, n, e) => { let m = &t[s as usize]; match nd!(m, q, n) { Some(k) => g!(d) = *at!(m, k), None => break e } }
            I::StN(s, q, n, e) => { let m = &t[s as usize]; match nd!(m, q, n) { Some(k) => *at!(m, k) = g[T0 + q as usize + n as usize], None => break e } }
            I::Exit(e) => break e,
            I::Par(..) | I::Lim(_) => {}
            I::Vec(k, h) => {
                let k = &r.kernels[k as usize];
                let hi = g!(h);
                if hi - g!(k.j) >= simd::MIN {
                    io.clear();
                    io.push(g!(k.j)); io.extend(k.input.iter().map(|r| g!(*r))); io.extend(k.acc.iter().map(|a| g!(a.0))); io.extend(k.out.iter().map(|o| g!(o.0)));
                    let n = simd::all(k, &mut io, hi, t, true, halt);
                    if n > 0 {
                        g!(k.j) = io[0];
                        for (r, v) in k.acc.iter().map(|a| a.0).chain(k.out.iter().map(|o| o.0)).zip(&io[1 + k.input.len()..]) { g!(r) = *v; }
                        #[cfg(feature = "jit")]
                        if warm < HOT { warm = (warm + (n / 16) as u32).min(HOT - 1); }
                        if halt() { break u32::MAX; }
                    }
                }
            }
        }
    };
    #[cfg(feature = "jit")]
    r.hot.heat.store(warm.min(HOT), Relaxed);
    ip
}
