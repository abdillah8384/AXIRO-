//! Array N-dimensi (3 dimensi atau lebih; 2 dimensi tetap Tensor). Jumlah dimensi dan ukurannya
//! tidak dibatasi selain oleh memori komputer. Isi array dibagi pakai (`Arc`) dan baru disalin
//! ketika diubah, jadi membaca array besar tidak menggandakan memori. Urutan baris-dahulu: indeks terakhir berubah paling cepat.
use crate::bytecode::Value;
use crate::plugin::{AxiroLibrary, LibraryRegistry};
use crate::tensor::{Buf, Tensor};
use std::sync::Arc;

#[derive(Clone, Debug)]
pub struct Nd { pub dims: Vec<usize>, pub data: Buf }

pub fn count(d: &[usize]) -> Result<usize, String> { d.iter().try_fold(1usize, |p, k| p.checked_mul(*k)).ok_or_else(|| "jumlah elemen melebihi batas ukuran array".into()) }
/// Alokasi yang memberi galat biasa, bukan menghentikan program, bila memori tidak cukup.
pub fn alloc(n: usize, v: f64) -> Result<Vec<f64>, String> {
    let mut d: Vec<f64> = Vec::new();
    d.try_reserve_exact(n).map_err(|_| format!("memori tidak cukup untuk {} elemen ({:.1} GB)", n, n as f64 * 8.0 / 1e9))?;
    d.resize(n, v);
    Ok(d)
}
impl Nd {
    /// Hasil berdimensi <= 2 kembali menjadi Tensor.
    pub fn value(self) -> Value {
        let k = self.dims.len();
        if k > 2 { return Value::Nd(Arc::new(self)); }
        let (r, c) = match k { 0 => (1, 1), 1 => (self.dims[0], 1), _ => (self.dims[0], self.dims[1]) };
        Value::Tensor(Tensor { data: self.data, rows: r, cols: c })
    }
    pub fn of(v: &Value) -> Option<Nd> {
        Some(match v { Value::Nd(n) => (**n).clone(), Value::Tensor(t) => Nd { dims: vec![t.rows, t.cols], data: t.data.clone() }, Value::Scalar(x) => Nd { dims: vec![], data: vec![*x].into() }, _ => return None })
    }
    pub fn at(&self, ix: &[f64]) -> Option<usize> { at(&self.dims, self.data.len(), ix) }
    pub fn show(&self) -> String {
        let d = self.dims.iter().map(|x| x.to_string()).collect::<Vec<_>>().join("x");
        let n = self.data.len();
        let h = self.data.iter().take(if n <= 16 { n } else { 4 }).map(|x| format!("{:?}", x)).collect::<Vec<_>>().join(", ");
        if n <= 16 { format!("Array[{}] = [{}]", d, h) } else { format!("Array[{}] (4 pertama: [{}], ...)", d, h) }
    }
}
/// Indeks lengkap (satu per dimensi) atau satu indeks datar.
pub fn at(dims: &[usize], len: usize, ix: &[f64]) -> Option<usize> {
    if ix.iter().any(|v| !(*v >= 0.0 && v.fract() == 0.0)) { return None; }
    if ix.len() == 1 { return ((ix[0] as usize) < len).then_some(ix[0] as usize); }
    if ix.len() < dims.len() { return None; }
    // Dimensi tambahan berukuran 1, seperti MATLAB
    let (ix, extra) = ix.split_at(dims.len());
    if extra.iter().any(|v| *v != 0.0) { return None; }
    let mut k = 0;
    for (i, d) in ix.iter().zip(dims) { if *i as usize >= *d { return None; } k = k * d + *i as usize; }
    Some(k)
}
fn steps(d: &[usize]) -> Vec<usize> { let mut s = vec![1; d.len()]; for i in (0..d.len().saturating_sub(1)).rev() { s[i] = s[i + 1] * d[i + 1]; } s }
/// Kunjungi semua indeks `d`; tiap operan punya langkah sendiri.
fn walk<const K: usize>(d: &[usize], st: [&[usize]; K], mut f: impl FnMut([usize; K])) {
    let n: usize = d.iter().product();
    let mut i = vec![0usize; d.len()];
    let mut p = [0usize; K];
    for _ in 0..n {
        f(p);
        for a in (0..d.len()).rev() {
            i[a] += 1;
            for k in 0..K { p[k] += st[k][a]; }
            if i[a] < d[a] { break; }
            for k in 0..K { p[k] -= st[k][a] * d[a]; }
            i[a] = 0;
        }
    }
}
/// Operasi elemen dengan penyiaran dari dimensi terakhir.
pub fn bin(x: &Nd, y: &Nd, f: impl Fn(f64, f64) -> f64) -> Result<Nd, String> {
    if x.dims == y.dims { return Ok(Nd { dims: x.dims.clone(), data: x.data.iter().zip(&y.data).map(|(a, b)| f(*a, *b)).collect() }); }
    let k = x.dims.len().max(y.dims.len());
    let pad = |d: &[usize]| { let mut p = vec![1; k - d.len()]; p.extend(d); p };
    let (a, b) = (pad(&x.dims), pad(&y.dims));
    let mut d = vec![0; k];
    for i in 0..k { d[i] = if a[i] == b[i] || b[i] == 1 { a[i] } else if a[i] == 1 { b[i] } else { return Err(format!("ukuran tidak cocok: {:?} dan {:?}", x.dims, y.dims)) }; }
    let st = |q: &[usize]| { let mut s = steps(q); for i in 0..k { if q[i] == 1 { s[i] = 0; } } s };
    let mut o = alloc(count(&d)?, 0.0)?;
    let mut n = 0;
    walk(&d, [&st(&a), &st(&b)], |[i, j]| { o[n] = f(x.data[i], y.data[j]); n += 1; });
    Ok(Nd { dims: d, data: o.into() })
}
/// Perkalian matriks pada dua dimensi terakhir; dimensi depan sama atau salah satu berupa matriks.
pub fn matmul(x: &Nd, y: &Nd) -> Result<Nd, String> {
    let bad = || format!("ukuran tidak cocok untuk '@': {:?} @ {:?}", x.dims, y.dims);
    let (p, q) = (x.dims.len(), y.dims.len());
    if p < 2 || q < 2 || x.dims[p - 1] != y.dims[q - 2] { return Err(bad()); }
    let (fx, fy) = (&x.dims[..p - 2], &y.dims[..q - 2]);
    let front = if fx == fy || fy.is_empty() { fx } else if fx.is_empty() { fy } else { return Err(bad()) };
    let (m, k, n) = (x.dims[p - 2], x.dims[p - 1], y.dims[q - 1]);
    let mut d = front.to_vec();
    d.extend([m, n]);
    let mut o = Vec::with_capacity(count(&d)?);
    for b in 0..count(front)? {
        let part = |t: &Nd, f: &[usize], s: usize| { let i = if f.is_empty() { 0 } else { b * s }; t.data[i..i + s].to_vec() };
        o.extend(Tensor::from_vec(m, k, part(x, fx, m * k)).matmul(&Tensor::from_vec(k, n, part(y, fy, k * n))).data);
    }
    Ok(Nd { dims: d, data: o.into() })
}
fn along(x: &Nd, ax: usize, f: &dyn Fn(&[f64]) -> f64) -> Nd {
    let (n, inner) = (x.dims[ax], x.dims[ax + 1..].iter().product::<usize>());
    let outer: usize = x.dims[..ax].iter().product();
    let mut d = x.dims.clone();
    d.remove(ax);
    let mut buf = vec![0.0; n];
    let mut o = Vec::with_capacity(outer * inner);
    for i in 0..outer { for j in 0..inner { for (k, b) in buf.iter_mut().enumerate() { *b = x.data[(i * n + k) * inner + j]; } o.push(f(&buf)); } }
    Nd { dims: d, data: o.into() }
}

const EACH: &[&str] = &["sqrt", "exp", "log", "log10", "log2", "abs", "sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh", "floor", "ceil", "round", "sign", "gamma", "lgamma", "digamma", "erf", "erfc", "normal_cdf", "normal_inv", "normal_pdf"];
const PAGE: &[&str] = &["inv", "det", "transpose", "T", "trace", "rank", "chol", "expm", "pinv", "cond", "linsolve", "softmax"];
const ALL: &[&str] = &["sum", "mean", "variance", "std", "prod", "min", "max", "argmin", "argmax", "median", "sort", "cumsum", "norm", "len"];

fn dims_of(a: &[Value], n: &str) -> Result<Vec<usize>, String> { a.iter().map(|v| match v { Value::Scalar(x) if *x >= 1.0 && x.fract() == 0.0 && *x <= 9e15 => Ok(*x as usize), _ => Err(format!("{}: ukuran tiap dimensi harus bilangan bulat >= 1", n)) }).collect() }

/// Fungsi yang melibatkan array N-dimensi; None bila bukan urusan modul ini.
pub fn call(reg: &LibraryRegistry, name: &str, a: &[Value]) -> Option<Result<Value, String>> {
    let has = a.iter().any(|v| matches!(v, Value::Nd(_)));
    let make = matches!(name, "zeros" | "ones" | "randn" | "rand") && a.len() > 2 || matches!(name, "fill" | "rand_uniform" | "rand_normal") && a.len() > (if name == "fill" { 3 } else { 5 }) || name == "reshape" && (a.len() != 3 || has);
    if !has && !make { return None; }
    Some((|| {
        if matches!(name, "zeros" | "ones") { let d = dims_of(a, name)?; return Ok(Nd { data: alloc(count(&d)?, (name == "ones") as u8 as f64)?.into(), dims: d }.value()); }
        // Argumen terakhir: nilai (fill) atau a, b, benih (rand_*)
        if name == "fill" { let k = a.len() - 1; let d = dims_of(&a[..k], name)?; let Value::Scalar(v) = a[k] else { return Err("fill(d1, d2, ..., nilai)".into()) }; return Ok(Nd { data: alloc(count(&d)?, v)?.into(), dims: d }.value()); }
        if matches!(name, "rand_uniform" | "rand_normal") && !has {
            let k = a.len() - 3;
            let d = dims_of(&a[..k], name)?;
            let mut b = vec![Value::Scalar(count(&d)? as f64), Value::Scalar(1.0)];
            b.extend(a[k..].iter().cloned());
            return match reg.call(name, &b)? { Value::Tensor(t) => Ok(Nd { dims: d, data: t.data }.value()), v => Ok(v) };
        }
        if name == "reshape" {
            let x = a.first().and_then(Nd::of).ok_or("reshape(x, d1, d2, ...): x harus array")?;
            let d = dims_of(&a[1..], name)?;
            if d.is_empty() || count(&d)? != x.data.len() { return Err(format!("reshape: {:?} tidak memuat {} elemen", d, x.data.len())); }
            return Ok(Nd { dims: d, data: x.data }.value());
        }
        if name == "pow" && a.len() == 2 { let (x, y) = (Nd::of(&a[0]), Nd::of(&a[1])); if let (Some(x), Some(y)) = (x, y) { return Ok(bin(&x, &y, |p, q| if q == 2.0 { p * p } else { p.powf(q) })?.value()); } }
        if let ([Value::Nd(x)], true) = (a, EACH.contains(&name) || ALL.contains(&name)) {
            let r = reg.call(name, &[Value::Tensor(Tensor::of(x.data.len(), 1, x.data.clone()))])?;
            return Ok(match r { Value::Tensor(t) if EACH.contains(&name) => Nd { dims: x.dims.clone(), data: t.data }.value(), r => r });
        }
        if matches!(name, "text" | "shape" | "ndims" | "permute" | "take" | "put" | "stack" | "sum_axis" | "mean_axis" | "max_axis" | "min_axis" | "cat" | "squeeze" | "numel" | "save_array") { return reg.call(name, a); }
        // Fungsi matriks diterapkan pada tiap halaman (dua dimensi terakhir)
        if let (Value::Nd(x), true) = (&a[0], a[1..].iter().all(|v| !matches!(v, Value::Nd(_))) && PAGE.contains(&name)) {
            let k = x.dims.len();
            let (r, c) = (x.dims[k - 2], x.dims[k - 1]);
            let mut d = x.dims[..k - 2].to_vec();
            let mut o: Vec<f64> = vec![];
            for (i, p) in x.data.chunks_exact(r * c).enumerate() {
                let mut b = vec![Value::Tensor(Tensor::from_vec(r, c, p.to_vec()))];
                b.extend(a[1..].iter().cloned());
                match reg.call(name, &b).map_err(|e| format!("halaman {}: {}", i, e))? {
                    Value::Scalar(v) => o.push(v),
                    Value::Tensor(t) => { if i == 0 { d.extend([t.rows, t.cols]); } o.extend(t.data); }
                    _ => return Err(format!("{}: ambil matriksnya dengan irisan, misalnya x[0, :, :]", name)),
                }
            }
            return Ok(Nd { dims: d, data: o.into() }.value());
        }
        Err(format!("{}: belum mendukung array 3 dimensi atau lebih; ambil matriksnya dengan irisan, misalnya x[0, :, :]", name))
    })())
}

fn arr(a: &[Value], i: usize, u: &str) -> Result<Nd, String> { a.get(i).and_then(Nd::of).ok_or_else(|| format!("argumen {} harus array. Pemakaian: {}", i + 1, u)) }
fn int(a: &[Value], i: usize, hi: usize, u: &str) -> Result<usize, String> { match a.get(i) { Some(Value::Scalar(x)) if *x >= 0.0 && x.fract() == 0.0 && (*x as usize) < hi => Ok(*x as usize), _ => Err(format!("argumen {} harus bilangan bulat 0..{}. Pemakaian: {}", i + 1, hi, u)) } }

// ---------------------------------------------------------------- irisan
/// Pilihan pada satu dimensi: `3`, `a..b` (b tidak ikut), `:`, atau daftar indeks.
#[derive(Clone, Debug)]
pub enum Sel { One(usize), Range(usize, usize), List(Vec<usize>) }
impl Sel {
    fn len(&self) -> usize { match self { Sel::One(_) => 1, Sel::Range(a, b) => b - a, Sel::List(v) => v.len() } }
    fn get(&self, k: usize) -> usize { match self { Sel::One(a) => *a, Sel::Range(a, _) => a + k, Sel::List(v) => v[k] } }
    fn top(&self) -> usize { match self { Sel::One(a) => a + 1, Sel::Range(_, b) => *b, Sel::List(v) => v.iter().max().map_or(0, |m| m + 1) } }
}
/// Kunjungi letak datar setiap elemen yang terpilih, menurut urutan hasil.
fn visit(dims: &[usize], sel: &[Sel], mut f: impl FnMut(usize)) {
    let st = steps(dims);
    let last = sel.len() - 1;
    let n: usize = sel[..last].iter().map(|s| s.len()).product();
    if sel[last].len() == 0 { return; }
    let mut i = vec![0usize; last];
    for _ in 0..n {
        let b: usize = (0..last).map(|a| sel[a].get(i[a]) * st[a]).sum();
        for k in 0..sel[last].len() { f(b + sel[last].get(k)); }
        for a in (0..last).rev() { i[a] += 1; if i[a] < sel[a].len() { break; } i[a] = 0; }
    }
}
/// Bentuk (dimensi) yang dipakai untuk menafsirkan `n` indeks.
pub fn frame(dims: &[usize], n: usize) -> Result<Vec<usize>, String> {
    if n == 1 && dims.len() == 2 { return Ok(vec![if dims[0] == 1 { dims[1] } else { dims[0] }]); }
    if n == 1 { return Ok(vec![dims[0]]); }
    if n < dims.len() { return Err(format!("array {:?} butuh {} indeks, diberi {}", dims, dims.len(), n)); }
    let mut d = dims.to_vec(); d.resize(n, 1); Ok(d)
}
fn check(d: &[usize], sel: &[Sel]) -> Result<(), String> {
    for (a, s) in sel.iter().enumerate() { if s.top() > d[a] { return Err(format!("indeks {} di luar ukuran dimensi ke-{} ({} elemen, indeks mulai dari 0)", s.top() - 1, a, d[a])); } }
    Ok(())
}
/// x[sel, sel, ...]. Dimensi yang dipilih dengan satu angka dihilangkan, kecuali pada matriks.
pub fn slice(dims: &[usize], data: &[f64], sel: &[Sel]) -> Result<Nd, String> {
    let d = frame(dims, sel.len())?;
    check(&d, sel)?;
    if sel.len() == 1 && dims.len() >= 2 && !(dims.len() == 2 && dims[0] == 1) {
        // Satu pemilih pada matriks atau array: pilih baris / lapisan pertama
        let inner: usize = dims[1..].iter().product();
        let k = sel[0].len();
        let mut o = Vec::new();
        o.try_reserve_exact(k * inner).map_err(|_| "memori tidak cukup untuk irisan ini".to_string())?;
        for q in 0..k { let i = sel[0].get(q); o.extend_from_slice(&data[i * inner..(i + 1) * inner]); }
        let mut nd = vec![k]; nd.extend(&dims[1..]);
        return Ok(Nd { dims: nd, data: o.into() });
    }
    let n: usize = sel.iter().map(|s| s.len()).product();
    let mut o = Vec::new();
    o.try_reserve_exact(n).map_err(|_| "memori tidak cukup untuk irisan ini".to_string())?;
    visit(&d, sel, |k| o.push(data[k]));
    let nd = if sel.len() == 1 { vec![1, n] } else if sel.len() == 2 { vec![sel[0].len(), sel[1].len()] } else { sel.iter().filter(|s| !matches!(s, Sel::One(_))).map(|s| s.len()).collect() };
    Ok(Nd { dims: nd, data: o.into() })
}
/// Perbesar sehingga mencakup `need`; elemen baru bernilai nol.
pub fn grow(dims: &mut Vec<usize>, data: &mut Vec<f64>, need: &[usize]) -> Result<(), String> {
    let mut old = dims.clone(); old.resize(need.len().max(dims.len()), 1);
    let new: Vec<usize> = old.iter().enumerate().map(|(a, d)| (*d).max(need.get(a).copied().unwrap_or(1))).collect();
    if new == *dims { return Ok(()); }
    let total = count(&new)?;
    if old[1..] == new[1..] {
        // Hanya dimensi pertama yang bertambah: cukup diperpanjang di belakang
        if total > data.capacity() { let want = total.max(data.len() + data.len() / 2) - data.len(); if data.try_reserve_exact(want).is_err() { data.try_reserve_exact(total - data.len()).map_err(|_| format!("memori tidak cukup untuk {} elemen ({:.1} GB)", total, total as f64 * 8.0 / 1e9))?; } }
        data.resize(total, 0.0);
    } else {
        let mut o = alloc(total, 0.0)?;
        if !data.is_empty() {
            let (inner, sn) = (old[old.len() - 1], steps(&new));
            let mut i = vec![0usize; old.len() - 1];
            for row in data.chunks_exact(inner) {
                let b: usize = i.iter().zip(&sn).map(|(a, s)| a * s).sum();
                o[b..b + inner].copy_from_slice(row);
                for a in (0..i.len()).rev() { i[a] += 1; if i[a] < old[a] { break; } i[a] = 0; }
            }
        }
        *data = o;
    }
    *dims = new;
    Ok(())
}
/// x[sel, ...] = isi. Array membesar bila perlu, seperti MATLAB.
pub fn assign(dims: &mut Vec<usize>, data: &mut Vec<f64>, sel: &[Sel], y: &[f64]) -> Result<(), String> {
    let n: usize = sel.iter().map(|s| s.len()).product();
    let mut d = frame(dims, sel.len())?;
    let rows = sel.len() == 1 && !(dims.len() == 2 && dims[0] == 1) && dims.len() >= 2;
    if rows {
        let inner: usize = dims[1..].iter().product();
        if y.len() != 1 && y.len() != n * inner { return Err(format!("isi harus 1 atau {} elemen, diberi {}", n * inner, y.len())); }
        grow(dims, data, &[sel[0].top()])?;
        for q in 0..sel[0].len() { let i = sel[0].get(q); for k in 0..inner { data[i * inner + k] = y[if y.len() == 1 { 0 } else { q * inner + k }]; } }
        return Ok(());
    }
    if y.len() != 1 && y.len() != n { return Err(format!("isi harus 1 atau {} elemen, diberi {}", n, y.len())); }
    if sel.iter().enumerate().any(|(a, s)| s.top() > d[a]) {
        let need: Vec<usize> = if sel.len() == 1 { vec![1, sel[0].top()] } else { sel.iter().map(|s| s.top()).collect() };
        grow(dims, data, &need)?;
        d = frame(dims, sel.len())?;
    }
    let mut q = 0;
    visit(&d, sel, |k| { data[k] = y[if y.len() == 1 { 0 } else { q }]; q += 1; });
    while dims.len() > 2 && dims.last() == Some(&1) { dims.pop(); }
    Ok(())
}

pub struct NdLib;
impl AxiroLibrary for NdLib {
    fn name(&self) -> &'static str { "nd" }
    fn register(&self, r: &mut LibraryRegistry) {
        r.register_fn("shape", |a| { let x = arr(a, 0, "shape(x)")?; Ok(Value::Tensor(Tensor::from_vec(1, x.dims.len().max(1), if x.dims.is_empty() { vec![1.0] } else { x.dims.iter().map(|v| *v as f64).collect() }))) });
        r.register_fn("ndims", |a| Ok(Value::Scalar(arr(a, 0, "ndims(x)")?.dims.len() as f64)));
        r.register_fn("permute", |a| {
            let u = "permute(x, sumbu0, sumbu1, ...)";
            let x = arr(a, 0, u)?;
            let k = x.dims.len();
            let p: Vec<usize> = (1..a.len()).map(|i| int(a, i, k, u)).collect::<Result<_, _>>()?;
            if p.len() != k || (0..k).any(|i| !p.contains(&i)) { return Err(format!("permute: sebutkan tiap sumbu 0..{} tepat sekali", k)); }
            let (s, d) = (steps(&x.dims), p.iter().map(|i| x.dims[*i]).collect::<Vec<_>>());
            let st: Vec<usize> = p.iter().map(|i| s[*i]).collect();
            let mut o = Vec::with_capacity(x.data.len());
            walk(&d, [&st], |[i]| o.push(x.data[i]));
            Ok(Nd { dims: d, data: o.into() }.value())
        });
        r.register_fn("take", |a| {
            let u = "take(x, sumbu, i)";
            let x = arr(a, 0, u)?;
            let ax = int(a, 1, x.dims.len(), u)?;
            let i = int(a, 2, x.dims[ax], u)?;
            Ok(along(&x, ax, &|b| b[i]).value())
        });
        r.register_fn("put", |a| {
            let u = "put(x, sumbu, i, isi)";
            let (mut x, y) = (arr(a, 0, u)?, arr(a, 3, u)?);
            let ax = int(a, 1, x.dims.len(), u)?;
            let i = int(a, 2, x.dims[ax], u)?;
            let (n, inner) = (x.dims[ax], x.dims[ax + 1..].iter().product::<usize>());
            let need = x.data.len() / n;
            if y.data.len() != 1 && y.data.len() != need { return Err(format!("put: isi harus {} elemen, diberi {}", need, y.data.len())); }
            for k in 0..need { x.data[(k / inner * n + i) * inner + k % inner] = y.data[if y.data.len() == 1 { 0 } else { k }]; }
            Ok(x.value())
        });
        r.register_fn("stack", |a| {
            let Some(Value::List(l)) = a.first() else { return Err("stack([A, B, ...]): butuh daftar array".into()) };
            let v: Vec<Nd> = l.iter().map(|x| Nd::of(x).ok_or("stack: isi daftar harus array".to_string())).collect::<Result<_, _>>()?;
            if v.is_empty() || v.iter().any(|x| x.dims != v[0].dims) { return Err("stack: semua array harus berukuran sama".into()); }
            let mut d = vec![v.len()];
            d.extend(&v[0].dims);
            Ok(Nd { dims: d, data: v.into_iter().flat_map(|x| x.data).collect() }.value())
        });
        r.register_fn("numel", |a| Ok(Value::Scalar(arr(a, 0, "numel(x)")?.data.len() as f64)));
        r.register_fn("squeeze", |a| { let mut x = arr(a, 0, "squeeze(x)")?; x.dims.retain(|d| *d != 1); Ok(x.value()) });
        r.register_fn("cat", |a| {
            let u = "cat(sumbu, A, B, ...)";
            let v: Vec<Nd> = (1..a.len()).map(|i| arr(a, i, u)).collect::<Result<_, _>>()?;
            if v.is_empty() { return Err(u.into()); }
            let k = v.iter().map(|x| x.dims.len()).max().unwrap().max(2);
            let ax = int(a, 0, k + 1, u)?;
            let k = k.max(ax + 1);
            let v: Vec<Nd> = v.into_iter().map(|mut x| { x.dims.resize(k, 1); x }).collect();
            if v.iter().any(|x| (0..k).any(|i| i != ax && x.dims[i] != v[0].dims[i])) { return Err(format!("cat: ukuran selain sumbu {} harus sama: {:?}", ax, v.iter().map(|x| x.dims.clone()).collect::<Vec<_>>())); }
            let mut d = v[0].dims.clone();
            d[ax] = v.iter().map(|x| x.dims[ax]).sum();
            let outer: usize = d[..ax].iter().product();
            let inner: usize = d[ax + 1..].iter().product();
            let mut o = Vec::new();
            o.try_reserve_exact(count(&d)?).map_err(|_| "cat: memori tidak cukup".to_string())?;
            for i in 0..outer { for x in &v { let w = x.dims[ax] * inner; o.extend_from_slice(&x.data[i * w..(i + 1) * w]); } }
            Ok(Nd { dims: d, data: o.into() }.value())
        });
        // Berkas biner: "AXND", jumlah dimensi, tiap dimensi (u64), lalu isi (f64), semuanya little-endian
        r.register_fn("save_array", |a| {
            let u = "save_array(\"nama.axa\", x)";
            let Some(Value::Str(p)) = a.first() else { return Err(u.into()) };
            let x = arr(a, 1, u)?;
            let go = || -> std::io::Result<()> { use std::io::Write; let mut f = std::io::BufWriter::new(std::fs::File::create(p)?); f.write_all(b"AXND")?; f.write_all(&(x.dims.len() as u64).to_le_bytes())?; for d in &x.dims { f.write_all(&(*d as u64).to_le_bytes())?; } for v in &x.data { f.write_all(&v.to_le_bytes())?; } f.flush() };
            go().map_err(|e| format!("save_array: gagal menyimpan '{}': {}", p, e))?;
            Ok(Value::Str(p.clone()))
        });
        r.register_fn("load_array", |a| {
            let Some(Value::Str(p)) = a.first() else { return Err("load_array(\"nama.axa\")".into()) };
            let bad = |m: &str| format!("load_array: '{}' {}", p, m);
            let mut f = std::io::BufReader::new(std::fs::File::open(p).map_err(|e| bad(&format!("tidak dapat dibuka: {}", e)))?);
            use std::io::Read;
            let mut h = [0u8; 4];
            let mut q = [0u8; 8];
            f.read_exact(&mut h).ok().filter(|_| &h == b"AXND").ok_or_else(|| bad("bukan berkas array AXIRO"))?;
            f.read_exact(&mut q).map_err(|_| bad("terpotong"))?;
            let k = u64::from_le_bytes(q) as usize;
            let mut d = vec![];
            for _ in 0..k { f.read_exact(&mut q).map_err(|_| bad("terpotong"))?; d.push(u64::from_le_bytes(q) as usize); }
            let mut x = alloc(count(&d)?, 0.0)?;
            for v in &mut x { f.read_exact(&mut q).map_err(|_| bad("terpotong"))?; *v = f64::from_le_bytes(q); }
            Ok(Nd { dims: d, data: x.into() }.value())
        });
        fn ax(a: &[Value], n: &str, f: &dyn Fn(&[f64]) -> f64) -> Result<Value, String> { let u = format!("{}(x, sumbu)", n); let x = arr(a, 0, &u)?; let k = int(a, 1, x.dims.len(), &u)?; Ok(along(&x, k, f).value()) }
        r.register_fn("sum_axis", |a| ax(a, "sum_axis", &|b| b.iter().sum()));
        r.register_fn("mean_axis", |a| ax(a, "mean_axis", &|b| b.iter().sum::<f64>() / b.len() as f64));
        r.register_fn("max_axis", |a| ax(a, "max_axis", &|b| b.iter().cloned().fold(f64::NEG_INFINITY, f64::max)));
        r.register_fn("min_axis", |a| ax(a, "min_axis", &|b| b.iter().cloned().fold(f64::INFINITY, f64::min)));
    }
}
