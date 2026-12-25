//! Pustaka matematika AXIRO: kalkulus, aljabar, persamaan diferensial, optimasi, statistik, ML/DL.
//! Fungsi matematika diberikan sebagai teks, misalnya diff("x^2*sin(x)", "x").
use std::sync::Arc;
use crate::bytecode::Value;
use crate::aml::Record;
use crate::linalg::{self as la, C};
use crate::numeric as nu;
use crate::plugin::{AxiroLibrary, LibraryRegistry};
use crate::special as sp;
use crate::symbolic::{self as sy, Code, Fun, E};
use crate::tensor::{Buf, Tensor as M};

thread_local! { static SEED: std::cell::Cell<(u64, u64)> = const { std::cell::Cell::new((12345, 0)) }; }
/// Benih acak bawaan. Panggilan `randn` pertama memakai benihnya sendiri, yang berikutnya aliran lain,
/// jadi tiap panggilan memberi angka baru tetapi program yang sama selalu memberi hasil yang sama.
pub fn set_seed(v: u64) { SEED.with(|s| s.set((v, 0))) }
pub fn next_seed() -> u64 { SEED.with(|s| { let (b, k) = s.get(); s.set((b, k + 1)); if k == 0 { return b; } let mut z = b ^ k.wrapping_mul(0x9E37_79B9_7F4A_7C15); z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9); z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB); (z ^ (z >> 31)) >> 12 }) }

type R = Result<Value, String>;
type Ps = Vec<(String, f64)>;

pub struct A<'a> { pub n: &'static str, pub a: &'a [Value], pub u: &'static str }
impl<'a> A<'a> {
    fn bad<T>(&self, m: &str) -> Result<T, String> { Err(format!("{}: {}. Pemakaian: {}", self.n, m, self.u)) }
    fn get(&self, i: usize) -> Result<&'a Value, String> { match self.a.get(i) { Some(v) => Ok(v), None => self.bad(&format!("argumen {} belum diberikan", i + 1)) } }
    pub fn num(&self, i: usize) -> Result<f64, String> { match self.get(i)? { Value::Scalar(x) => Ok(*x), Value::Tensor(t) if t.data.len() == 1 => Ok(t.data[0]), _ => self.bad(&format!("argumen {} harus angka", i + 1)) } }
    pub fn num_or(&self, i: usize, d: f64) -> Result<f64, String> { if self.a.len() > i { self.num(i) } else { Ok(d) } }
    pub fn int(&self, i: usize, lo: usize, hi: usize) -> Result<usize, String> { let x = self.num(i)?; if x.fract() == 0.0 && x >= lo as f64 && x <= hi as f64 { Ok(x as usize) } else { self.bad(&format!("argumen {} harus bilangan bulat {}..{}", i + 1, lo, hi)) } }
    pub fn str(&self, i: usize) -> Result<&'a str, String> { match self.get(i)? { Value::Str(s) => Ok(s), _ => self.bad(&format!("argumen {} harus teks dalam tanda kutip", i + 1)) } }
    fn ex(&self, i: usize) -> Result<E, String> { match self.get(i)? { Value::Str(s) => sy::parse(s), Value::Scalar(x) => Ok(E::N(*x)), _ => self.bad(&format!("argumen {} harus ekspresi teks", i + 1)) }.map_err(|e| if e.starts_with(self.n) { e } else { format!("{}: {}", self.n, e) }) }
    fn exs(&self, i: usize) -> Result<Vec<E>, String> { match self.get(i)? { Value::List(l) => l.iter().map(|v| match v { Value::Str(s) => sy::parse(s), Value::Scalar(x) => Ok(E::N(*x)), _ => self.bad("daftar ekspresi harus berisi teks") }).collect(), _ => Ok(vec![self.ex(i)?]) } }
    fn names(&self, i: usize) -> Result<Vec<String>, String> { match self.get(i)? { Value::Str(s) => Ok(vec![s.clone()]), Value::List(l) if !l.is_empty() => l.iter().map(|v| if let Value::Str(s) = v { Ok(s.clone()) } else { self.bad("daftar nama harus berisi teks") }).collect(), _ => self.bad(&format!("argumen {} harus nama variabel atau daftar nama", i + 1)) } }
    pub fn ten(&self, i: usize) -> Result<M, String> {
        match self.get(i)? {
            Value::Tensor(t) => Ok(t.clone()),
            Value::Scalar(x) => Ok(M::from_vec(1, 1, vec![*x])),
            Value::List(l) => { let d: Option<Vec<f64>> = l.iter().map(|v| if let Value::Scalar(x) = v { Some(*x) } else { None }).collect(); match d { Some(d) if !d.is_empty() => Ok(M::from_vec(d.len(), 1, d)), _ => self.bad("daftar harus berisi angka") } }
            _ => self.bad(&format!("argumen {} harus tensor atau daftar angka", i + 1)),
        }
    }
    pub fn vec(&self, i: usize) -> Result<Buf, String> { Ok(self.ten(i)?.data) }
    /// Parameter opsional ["a", 2, "b", 3].
    fn ps(&self, i: usize) -> Result<Ps, String> {
        match self.a.get(i) {
            None => Ok(vec![]),
            Some(Value::List(l)) if l.len() % 2 == 0 => l.chunks(2).map(|c| match c { [Value::Str(s), Value::Scalar(x)] => Ok((s.clone(), *x)), _ => self.bad("parameter ditulis [\"nama\", nilai, ...]") }).collect(),
            _ => self.bad("parameter ditulis [\"nama\", nilai, ...]"),
        }
    }
    fn same(&self, a: usize, b: usize, m: &str) -> Result<(), String> { if a == b { Ok(()) } else { self.bad(&format!("{} ({} vs {})", m, a, b)) } }
}
fn s(x: f64) -> R { Ok(Value::Scalar(x)) }
fn t(m: M) -> R { Ok(Value::Tensor(m)) }
fn col(v: Vec<f64>) -> M { M::from_vec(v.len(), 1, v) }
fn st(e: impl ToString) -> R { Ok(Value::Str(e.to_string())) }
fn ls(v: Vec<E>) -> R { Ok(Value::List(v.into_iter().map(|e| Value::Str(e.to_string())).collect())) }
fn rec(f: Vec<(&str, Value)>) -> R { Ok(Value::Record(Arc::new(Record { fields: f.into_iter().map(|(k, v)| (k.to_string(), v)).collect(), world: None }))) }
fn cplx(w: &[C]) -> M { M::from_vec(w.len(), 2, w.iter().flat_map(|c| [c.0, c.1]).collect()) }
fn sc(x: f64) -> Value { Value::Scalar(x) }
fn tv(m: M) -> Value { Value::Tensor(m) }
fn map(a: &A, f: impl Fn(f64) -> f64) -> R { match a.get(0)? { Value::Scalar(x) => s(f(*x)), _ => { let mut m = a.ten(0)?; for x in &mut m.data { *x = f(*x); } t(m) } } }
fn map2(a: &A, f: impl Fn(f64, f64) -> f64) -> R {
    let (x, y) = (a.ten(0)?, a.ten(1)?);
    if x.data.len() == 1 && y.data.len() == 1 { return s(f(x.data[0], y.data[0])); }
    match bcast(&x, &y, f) { Some(m) => t(m), None => a.bad(&format!("ukuran {}x{} dan {}x{} tidak cocok", x.rows, x.cols, y.rows, y.cols)) }
}
/// Operasi elemen dengan penyiaran (dimensi 1 diulang).
pub fn bcast(x: &M, y: &M, f: impl Fn(f64, f64) -> f64) -> Option<M> {
    if x.rows == y.rows && x.cols == y.cols { return Some(M::from_vec(x.rows, x.cols, x.data.iter().zip(&y.data).map(|(a, b)| f(*a, *b)).collect())); }
    let d = |a: usize, b: usize| if a == b || b == 1 { Some(a) } else if a == 1 { Some(b) } else { None };
    let (r, c) = (d(x.rows, y.rows)?, d(x.cols, y.cols)?);
    let g = |m: &M, i: usize, j: usize| m.data[(if m.rows == 1 { 0 } else { i }) * m.cols + if m.cols == 1 { 0 } else { j }];
    let mut o = Vec::with_capacity(r * c);
    for i in 0..r { for j in 0..c { o.push(f(g(x, i, j), g(y, i, j))); } }
    Some(M::from_vec(r, c, o))
}
pub fn softmax(x: &M) -> M { let mut o = x.clone(); for r in o.data.chunks_mut(x.cols.max(1)) { let m = r.iter().cloned().fold(f64::NEG_INFINITY, f64::max); let mut z = 0.0; for v in r.iter_mut() { *v = (*v - m).exp(); z += *v; } for v in r { *v /= z; } } o }
fn mean(v: &[f64]) -> f64 { v.iter().sum::<f64>() / v.len() as f64 }
fn var(v: &[f64]) -> f64 { let m = mean(v); if v.len() < 2 { 0.0 } else { v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (v.len() - 1) as f64 } }
fn cov(x: &M) -> M { let (n, d) = (x.rows, x.cols); let mu: Vec<f64> = (0..d).map(|j| (0..n).map(|i| x.data[i * d + j]).sum::<f64>() / n as f64).collect(); let mut y = x.clone(); for i in 0..n { for j in 0..d { y.data[i * d + j] -= mu[j]; } } let mut c = la::mm(&y.transpose(), &y); for v in &mut c.data { *v /= (n - 1) as f64; } c }
fn cons(a: &A, i: usize) -> Result<Vec<(E, bool)>, String> {
    let Some(v) = a.a.get(i) else { return Ok(vec![]) };
    let l = match v { Value::Str(s) => vec![s.as_str()], Value::List(l) => l.iter().map(|x| if let Value::Str(s) = x { Ok(s.as_str()) } else { a.bad("kendala harus teks") }).collect::<Result<_, String>>()?, _ => return a.bad("kendala harus daftar teks") };
    l.into_iter().map(|c| {
        let (p, q, k) = if let Some((p, q)) = c.split_once("<=") { (p, q, 0) } else if let Some((p, q)) = c.split_once(">=") { (q, p, 0) } else if let Some((p, q)) = c.split_once("==") { (p, q, 1) } else { return a.bad(&format!("kendala \"{}\" butuh <=, >=, atau ==", c)) };
        Ok((E::Add(vec![sy::parse(p)?, E::Mul(vec![E::N(-1.0), sy::parse(q)?])]), k == 1))
    }).collect()
}
fn grid(ts: Vec<f64>, ys: Vec<f64>, d: usize, k: usize) -> R {
    let n = ts.len();
    let end = M::from_vec(d, 1, ys[(n - 1) * d..].to_vec());
    rec(vec![("t", tv(col(ts))), ("y", tv(M::from_vec(n, d, ys))), ("y_end", tv(end)), ("steps", sc(k as f64))])
}
fn field(w: (Vec<f64>, Vec<f64>, Vec<f64>)) -> R { let (n, m) = (w.0.len(), w.1.len()); let e = col(w.2[(m - 1) * n..].to_vec()); rec(vec![("x", tv(col(w.0))), ("t", tv(col(w.1))), ("u", tv(M::from_vec(m, n, w.2))), ("u_end", tv(e))]) }

macro_rules! lib { ($r:ident, $($n:literal $u:literal => |$a:ident| $b:expr;)*) => {
    $( $r.register_fn($n, |v| { #[allow(unused_variables)] let $a = &A { n: $n, a: v, u: $u }; $b }); )*
    /// (nama, pemakaian) seluruh fungsi pustaka matematika.
    pub const DOC: &[(&str, &str)] = &[$(($n, $u)),*];
    $r.register_fn("math_help", |v| {
        let q = match v.first() { Some(Value::Str(s)) => s.as_str(), _ => "" };
        const ND: &[&str] = &["running(t)  benar selama simulasi 3D berjalan; catat langkah pada waktu t", "move(benda, [x, y, z])  pindahkan benda pada scene", "turn(benda, [rx, ry, rz])  putar benda (derajat)", "link(benda, [x1, y1, z1], [x2, y2, z2])  rentangkan batang di antara dua titik", "paint(benda, warna)  ganti warna benda", "show(nama, nilai, satuan)  tampilkan angka atau teks yang berubah", "trace(\"grafik/garis\", nilai)  tambah titik grafik berjalan", "knob(nama, awal, min, max)  nilai penggeser yang bisa diubah saat simulasi berjalan", "shape(x)  ukuran tiap dimensi", "ndims(x)  jumlah dimensi", "permute(x, sumbu0, sumbu1, ...)  tukar urutan dimensi", "take(x, sumbu, i)  ambil lapisan ke-i array N-dimensi", "put(x, sumbu, i, isi)  ganti lapisan ke-i", "stack([A, B, ...])  susun menjadi dimensi baru", "sum_axis(x, sumbu), mean_axis, max_axis, min_axis  sepanjang satu dimensi", "rt_start(periode_ms), rt_wait(), rt_stats()  perulangan berperiode", "pid_step(setpoint, ukur, ukur_lama, integral, Kp, Ki, Kd, dt, umin, umax)  .u .integral .error", "modbus_read(host, port, unit, alamat, jumlah)", "modbus_write(host, port, unit, alamat, nilai)"];
        let l: Vec<&str> = DOC.iter().map(|d| d.1).chain(ND.iter().copied()).chain(crate::control::docs().iter().chain(crate::grid::docs()).map(|d| d.1)).filter(|d| q.is_empty() || d.contains(crate::front::canonical(q))).collect();
        Ok(Value::Str(if l.is_empty() { format!("tidak ada fungsi yang memuat '{}'", q) } else { crate::front::spell(&l.join("\n")) }))
    });
} }

pub struct MathLib;
impl AxiroLibrary for MathLib {
    fn name(&self) -> &'static str { "math" }
    fn register(&self, r: &mut LibraryRegistry) { lib! { r,
    // ---- kalkulus simbolik
    "diff" "diff(f, \"x\" [, orde])  turunan simbolik" => |a| { let (mut e, x) = (a.ex(0)?, a.str(1)?); for _ in 0..if a.a.len() > 2 { a.int(2, 0, 20)? } else { 1 } { e = sy::diff(&e, x); } st(sy::simp(&e)) };
    "gradient" "gradient(f, [\"x\",\"y\"] [, titik] [, param])  gradien simbolik, atau nilainya di titik" => |a| { let (e, n) = (a.ex(0)?, a.names(1)?); if a.a.len() < 3 { return ls(n.iter().map(|x| sy::diff(&e, x)).collect()); } let p = a.vec(2)?; a.same(p.len(), n.len(), "jumlah titik dan variabel")?; let q = nu::Sys::new(&[e], &n, &[], &a.ps(3)?)?; t(q.jac(&p).transpose()) };
    "hessian" "hessian(f, [\"x\",\"y\"], titik [, param])  matriks Hessian di titik" => |a| { let (e, n, p) = (a.ex(0)?, a.names(1)?, a.vec(2)?); a.same(p.len(), n.len(), "jumlah titik dan variabel")?; let g: Vec<E> = n.iter().map(|x| sy::diff(&e, x)).collect(); t(nu::Sys::new(&g, &n, &[], &a.ps(3)?)?.jac(&p)) };
    "jacobian" "jacobian([f1,f2], [\"x\",\"y\"], titik [, param])  matriks Jacobian di titik" => |a| { let (e, n, p) = (a.exs(0)?, a.names(1)?, a.vec(2)?); a.same(p.len(), n.len(), "jumlah titik dan variabel")?; t(nu::Sys::new(&e, &n, &[], &a.ps(3)?)?.jac(&p)) };
    "divergence" "divergence([Fx,Fy], [\"x\",\"y\"])  divergensi medan vektor" => |a| { let (f, n) = (a.exs(0)?, a.names(1)?); a.same(f.len(), n.len(), "jumlah komponen dan variabel")?; st(sy::simp(&E::Add(f.iter().zip(&n).map(|(e, x)| sy::diff(e, x)).collect()))) };
    "curl" "curl([Fx,Fy,Fz], [\"x\",\"y\",\"z\"])  rotasi medan vektor" => |a| { let (f, n) = (a.exs(0)?, a.names(1)?); if f.len() != 3 || n.len() != 3 { return a.bad("butuh 3 komponen"); } ls((0..3).map(|i| { let (j, k) = ((i + 1) % 3, (i + 2) % 3); sy::simp(&E::Add(vec![sy::diff(&f[k], &n[j]), E::Mul(vec![E::N(-1.0), sy::diff(&f[j], &n[k])])])) }).collect()) };
    "laplacian" "laplacian(f, [\"x\",\"y\"])  Laplacian simbolik" => |a| { let e = a.ex(0)?; st(sy::simp(&E::Add(a.names(1)?.iter().map(|x| sy::diff(&sy::diff(&e, x), x)).collect()))) };
    "integral" "integral(f, \"x\")  antiturunan simbolik (tanpa konstanta C)" => |a| st(sy::integral(&a.ex(0)?, a.str(1)?)?);
    "taylor" "taylor(f, \"x\", a, orde)  polinom Taylor" => |a| st(sy::taylor(&a.ex(0)?, a.str(1)?, a.num(2)?, a.int(3, 0, 20)?)?);
    "limit" "limit(f, \"x\", a [, \"both\"|\"left\"|\"right\"] [, param])  limit; a boleh inf" => |a| s(nu::limit(&a.ex(0)?, a.str(1)?, a.num(2)?, if a.a.len() > 3 { a.str(3)? } else { "both" }, &a.ps(4)?)?);
    "simplify" "simplify(f)  sederhanakan ekspresi" => |a| st(sy::simp(&a.ex(0)?));
    "expand" "expand(f)  jabarkan perkalian dan pangkat" => |a| st(sy::expand(&a.ex(0)?));
    "subs" "subs(f, \"x\", pengganti)  ganti variabel dengan angka atau ekspresi" => |a| st(sy::simp(&sy::subs(&a.ex(0)?, a.str(1)?, &a.ex(2)?)));
    "latex" "latex(f)  ubah ekspresi menjadi LaTeX" => |a| if let Some(r) = crate::control::over("latex", a.a) { r } else { st(sy::latex(&sy::simp(&a.ex(0)?))) };
    "evalf" "evalf(f, [\"x\", 2, ...])  atau evalf(f, \"x\", tensor [, param])  nilai ekspresi" => |a| { let e = a.ex(0)?; if let Some(Value::Str(x)) = a.a.get(1) { let c = Code::new(&e, &[x.clone()], &a.ps(3)?)?; let scalar = matches!(a.get(2)?, Value::Scalar(_)); let mut m = a.ten(2)?; for v in &mut m.data { *v = c.eval(&[*v]); } return if scalar { s(m.data[0]) } else { t(m) }; } s(Code::new(&e, &[], &a.ps(1)?)?.eval(&[])) };
    // ---- kalkulus numerik
    "integrate" "integrate(f, \"x\", a, b [, param])  integral tentu; batas boleh -inf/inf" => |a| { let c = Code::new(&a.ex(0)?, &[a.str(1)?.into()], &a.ps(4)?)?; s(nu::quad(&mut |x| Ok(c.eval(&[x])), a.num(2)?, a.num(3)?)?) };
    "integrate2" "integrate2(f, \"x\", a, b, \"y\", c, d [, param])  integral ganda; c, d boleh ekspresi dalam x" => |a| { let ps = a.ps(7)?; let (x, y) = (a.str(1)?.to_string(), a.str(4)?.to_string()); let c = Code::new(&a.ex(0)?, &[x.clone(), y], &ps)?; let (lo, hi) = (Code::new(&a.ex(5)?, &[x.clone()], &ps)?, Code::new(&a.ex(6)?, &[x], &ps)?); s(nu::quad(&mut |u| nu::quad(&mut |w| Ok(c.eval(&[u, w])), lo.eval(&[u]), hi.eval(&[u])), a.num(2)?, a.num(3)?)?) };
    "sum_series" "sum_series(f, \"k\", awal, akhir [, param])  jumlah hingga f(k)" => |a| { let c = Code::new(&a.ex(0)?, &[a.str(1)?.into()], &a.ps(4)?)?; let (i, j) = (a.num(2)?, a.num(3)?); if !(j - i).is_finite() || j - i > 1e9 { return a.bad("batas harus hingga, paling banyak 1e9 suku"); } let (mut z, mut e, mut k) = (0.0, 0.0, i); while k <= j { let y = c.eval(&[k]) - e; let w = z + y; e = (w - z) - y; z = w; k += 1.0; } s(z) };
    "trapz" "trapz(x, y)  integral data dengan aturan trapesium" => |a| { let (x, y) = (a.vec(0)?, a.vec(1)?); a.same(x.len(), y.len(), "panjang x dan y")?; s((1..x.len()).map(|i| 0.5 * (x[i] - x[i - 1]) * (y[i] + y[i - 1])).sum()) };
    "cumtrapz" "cumtrapz(x, y)  integral kumulatif data" => |a| { let (x, y) = (a.vec(0)?, a.vec(1)?); a.same(x.len(), y.len(), "panjang x dan y")?; let mut z = vec![0.0; x.len()]; for i in 1..x.len() { z[i] = z[i - 1] + 0.5 * (x[i] - x[i - 1]) * (y[i] + y[i - 1]); } t(col(z)) };
    "diff_data" "diff_data(x, y)  turunan data dy/dx (beda hingga orde 2)" => |a| { let (x, y) = (a.vec(0)?, a.vec(1)?); a.same(x.len(), y.len(), "panjang x dan y")?; let n = x.len(); if n < 3 { return a.bad("butuh minimal 3 titik"); } t(col((0..n).map(|i| { let k = i.clamp(1, n - 2); let (p, q, w) = (x[k - 1], x[k], x[k + 1]); y[k - 1] * (2.0 * x[i] - q - w) / ((p - q) * (p - w)) + y[k] * (2.0 * x[i] - p - w) / ((q - p) * (q - w)) + y[k + 1] * (2.0 * x[i] - p - q) / ((w - p) * (w - q)) }).collect())) };
    // ---- persamaan
    "solve_eq" "solve_eq(f, \"x\", a, b [, param])  akar f(x) = 0 di selang [a, b]" => |a| s(nu::bracket_root(&Code::new(&a.ex(0)?, &[a.str(1)?.into()], &a.ps(4)?)?, a.num(2)?, a.num(3)?)?);
    "solve_system" "solve_system([f1,f2], [\"x\",\"y\"], x0 [, param])  sistem nonlinear f = 0" => |a| { let (e, n, x) = (a.exs(0)?, a.names(1)?, a.vec(2)?); a.same(x.len(), n.len(), "jumlah tebakan awal dan variabel")?; t(col(nu::newton_sys(&nu::Sys::new(&e, &n, &[], &a.ps(3)?)?, &x)?.0)) };
    "roots" "roots([koefisien])  akar polinom dari pangkat tertinggi; kolom: riil, imajiner" => |a| t(cplx(&la::roots(&a.vec(0)?)?));
    "polyfit" "polyfit(x, y, derajat)  koefisien polinom kuadrat terkecil" => |a| { let (x, y, d) = (a.vec(0)?, a.vec(1)?, a.int(2, 0, 30)?); a.same(x.len(), y.len(), "panjang x dan y")?; if x.len() <= d { return a.bad("data kurang untuk derajat ini"); } let v = M::from_vec(x.len(), d + 1, x.iter().flat_map(|x| (0..=d).rev().map(move |k| x.powi(k as i32))).collect()); t(la::mm(&la::pinv(&v)?, &M::of(y.len(), 1, y))) };
    "polyval" "polyval(koefisien, x)  nilai polinom" => |a| { let c = a.vec(0)?; map(&A { n: a.n, a: &a.a[1..], u: a.u }, |x| c.iter().fold(0.0, |p, k| p * x + k)) };
    // ---- aljabar linear
    "linsolve" "linsolve(A, b)  solusi A x = b" => |a| t(la::solve(&a.ten(0)?, &a.ten(1)?)?);
    "lstsq" "lstsq(A, b)  kuadrat terkecil norma minimum" => |a| { let (m, b) = (a.ten(0)?, a.ten(1)?); a.same(m.rows, b.rows, "jumlah baris A dan b")?; t(la::mm(&la::pinv(&m)?, &b)) };
    "inv" "inv(A)  invers" => |a| t(la::inv(&a.ten(0)?)?);
    "pinv" "pinv(A)  invers semu Moore-Penrose" => |a| t(la::pinv(&a.ten(0)?)?);
    "det" "det(A)  determinan" => |a| s(la::det(&a.ten(0)?)?);
    "rank" "rank(A)  peringkat matriks" => |a| { let m = a.ten(0)?; s(la::rank_of(&la::svd(&m)?.1, m.rows, m.cols) as f64) };
    "cond" "cond(A)  bilangan kondisi norma 2" => |a| { let w = la::svd(&a.ten(0)?)?.1; s(w[0] / w[w.len() - 1]) };
    "trace" "trace(A)  jumlah diagonal" => |a| { let m = a.ten(0)?; s((0..m.rows.min(m.cols)).map(|i| m.data[i * m.cols + i]).sum()) };
    "norm" "norm(A)  norma Euclid/Frobenius; norm(G, 2) dan norm(G, inf) untuk sistem" => |a| if let Some(r) = crate::control::over("norm", a.a) { r } else { s(la::fro(&a.ten(0)?)) };
    "rref" "rref(A)  eselon baris tereduksi" => |a| t(la::rref(&a.ten(0)?));
    "null_space" "null_space(A)  basis ortonormal ruang nol" => |a| t(la::null(&a.ten(0)?)?);
    "lu" "lu(A)  faktorisasi P A = L U; hasil .L .U .P" => |a| { let m = a.ten(0)?; let f = la::lu(&m)?; let n = m.rows; let (mut l, mut u, mut p) = (la::eye(n), M::zeros(n, n), M::zeros(n, n)); for i in 0..n { p.data[i * n + f.1[i]] = 1.0; for j in 0..n { if j < i { l.data[i * n + j] = f.0.data[i * n + j] } else { u.data[i * n + j] = f.0.data[i * n + j] } } } rec(vec![("L", tv(l)), ("U", tv(u)), ("P", tv(p))]) };
    "qr" "qr(A)  faktorisasi A = Q R; hasil .Q .R" => |a| { let (q, w) = la::qr(&a.ten(0)?); rec(vec![("Q", tv(q)), ("R", tv(w))]) };
    "chol" "chol(A)  Cholesky L dengan A = L L'" => |a| t(la::chol(&a.ten(0)?)?);
    "svd" "svd(A)  A = U diag(s) V'; hasil .U .s .V" => |a| { let (u, w, v) = la::svd(&a.ten(0)?)?; rec(vec![("U", tv(u)), ("s", tv(col(w))), ("V", tv(v))]) };
    "eig" "eig(A)  nilai/vektor eigen umum; .values [riil, imajiner] .vectors_re .vectors_im" => |a| { let m = a.ten(0)?; let (w, v) = la::eig(&m)?; let n = m.rows; rec(vec![("values", tv(cplx(&w))), ("vectors_re", tv(M::from_vec(n, n, v.iter().map(|c| c.0).collect()))), ("vectors_im", tv(M::from_vec(n, n, v.iter().map(|c| c.1).collect())))]) };
    "eigh" "eigh(A)  eigen matriks simetris; .values .vectors" => |a| { let (w, v) = la::eigh(&a.ten(0)?)?; rec(vec![("values", tv(col(w))), ("vectors", tv(v))]) };
    "expm" "expm(A)  eksponensial matriks" => |a| t(la::expm(&a.ten(0)?)?);
    "kron" "kron(A, B)  hasil kali Kronecker" => |a| t(la::kron(&a.ten(0)?, &a.ten(1)?));
    "cross" "cross(a, b)  hasil kali silang 3 dimensi" => |a| { let (x, y) = (a.vec(0)?, a.vec(1)?); if x.len() != 3 || y.len() != 3 { return a.bad("butuh dua vektor 3 dimensi"); } t(col((0..3).map(|i| x[(i + 1) % 3] * y[(i + 2) % 3] - x[(i + 2) % 3] * y[(i + 1) % 3]).collect())) };
    "eye" "eye(n)  matriks identitas" => |a| t(la::eye(a.int(0, 1, 20000)?));
    "zeros" "zeros(baris [, kolom, ...])  array nol, dimensi berapa pun" => |a| { let n = a.int(0, 1, 1 << 40)?; let m = if a.a.len() > 1 { a.int(1, 1, 1 << 40)? } else { 1 }; t(M::from_vec(n, m, crate::nd::alloc(crate::nd::count(&[n, m])?, 0.0)?)) };
    "ones" "ones(baris [, kolom, ...])  array satu, dimensi berapa pun" => |a| { let n = a.int(0, 1, 1 << 40)?; let m = if a.a.len() > 1 { a.int(1, 1, 1 << 40)? } else { 1 }; t(M::from_vec(n, m, crate::nd::alloc(crate::nd::count(&[n, m])?, 1.0)?)) };
    "diag" "diag(v)  matriks diagonal, atau diagonal suatu matriks" => |a| { let m = a.ten(0)?; if m.rows > 1 && m.cols > 1 { return t(col((0..m.rows.min(m.cols)).map(|i| m.data[i * m.cols + i]).collect())); } let n = m.data.len(); let mut o = M::zeros(n, n); for i in 0..n { o.data[i * n + i] = m.data[i]; } t(o) };
    "linspace" "linspace(a, b, n)  n titik berjarak sama" => |a| { let (x, y, n) = (a.num(0)?, a.num(1)?, a.int(2, 2, 100_000_000)?); t(col((0..n).map(|i| if i == n - 1 { y } else { x + (y - x) * i as f64 / (n - 1) as f64 }).collect())) };
    "matrix" "matrix([1,2], [3,4], ...)  matriks dari baris; sama dengan [1, 2; 3, 4]" => |a| { let mut d = vec![]; let mut c = 0; for i in 0..a.a.len() { let v = a.vec(i)?; if i > 0 { a.same(v.len(), c, "panjang baris harus sama")?; } c = v.len(); d.extend(v); } if d.is_empty() { return a.bad("tidak ada baris"); } t(M::from_vec(a.a.len(), c, d)) };
    "reshape" "reshape(A, d1, d2, ...)  ubah bentuk, dimensi berapa pun" => |a| { let m = a.ten(0)?; let (p, q) = (a.int(1, 1, 1 << 40)?, a.int(2, 1, 1 << 40)?); a.same(p * q, m.data.len(), "jumlah elemen berbeda")?; t(M::of(p, q, m.data)) };
    "vcat" "vcat(A, B, ...)  susun ke bawah" => |a| { let mut x = a.ten(0)?; for i in 1..a.a.len().max(2) { let y = a.ten(i)?; a.same(x.cols, y.cols, "jumlah kolom harus sama")?; x.data.extend(&y.data); x = M::of(x.rows + y.rows, x.cols, x.data); } t(x) };
    "col" "col(A, j)  kolom ke-j (mulai 0)" => |a| { let m = a.ten(0)?; let j = a.int(1, 0, m.cols - 1)?; t(col((0..m.rows).map(|i| m.data[i * m.cols + j]).collect())) };
    "row" "row(A, i)  baris ke-i (mulai 0)" => |a| { let m = a.ten(0)?; let i = a.int(1, 0, m.rows - 1)?; t(M::from_vec(1, m.cols, m.data[i * m.cols..(i + 1) * m.cols].to_vec())) };
    "len" "len(x)  jumlah elemen tensor, daftar, atau huruf" => |a| s(match a.get(0)? { Value::List(l) => l.len() as f64, Value::Str(w) => w.chars().count() as f64, _ => a.ten(0)?.data.len() as f64 });
    // ---- persamaan diferensial
    "ode45" "ode45([f1,f2], [\"y1\",\"y2\"], y0, t0, t1, n [, param])  ODE y' = f(t, y); hasil .t .y .y_end" => |a| { let (f, n, y) = (a.exs(0)?, a.names(1)?, a.vec(2)?); a.same(f.len(), n.len(), "jumlah persamaan dan keadaan")?; a.same(y.len(), n.len(), "jumlah nilai awal dan keadaan")?; let mut v = vec!["t".to_string()]; v.extend(n.iter().cloned()); let ps = a.ps(6)?; let c: Vec<Code> = f.iter().map(|e| Code::new(e, &v, &ps)).collect::<Result<_, _>>()?; let g = |t: f64, y: &[f64]| { let mut z = vec![t]; z.extend(y); c.iter().map(|c| c.eval(&z)).collect::<Vec<_>>() }; let w = nu::ode45(&g, &y, a.num(3)?, a.num(4)?, a.int(5, 2, 10_000_000)?, 1e-9, 1e-11)?; grid(w.0, w.1, n.len(), w.2) };
    "ode_stiff" "ode_stiff([f1,f2], [\"y1\",\"y2\"], y0, t0, t1, n [, param])  ODE kaku (implisit)" => |a| { let (f, n, y) = (a.exs(0)?, a.names(1)?, a.vec(2)?); a.same(f.len(), n.len(), "jumlah persamaan dan keadaan")?; a.same(y.len(), n.len(), "jumlah nilai awal dan keadaan")?; let w = nu::ode_stiff(&nu::Sys::new(&f, &n, &["t"], &a.ps(6)?)?, &y, a.num(3)?, a.num(4)?, a.int(5, 2, 10_000_000)?, 1e-8, 1e-10)?; grid(w.0, w.1, n.len(), w.2) };
    "bvp" "bvp(f, a, b, ya, yb, n [, param])  y'' = f(x, y, dy) dengan nilai batas; .x .y" => |a| { let (x, y) = nu::bvp(&a.ex(0)?, a.num(1)?, a.num(2)?, a.num(3)?, a.num(4)?, a.int(5, 5, 1_000_000)?, &a.ps(6)?)?; rec(vec![("x", tv(col(x))), ("y", tv(col(y)))]) };
    "pde1d" "pde1d(f, u0, kiri, kanan, a, b, nx, T, nt [, param])  u_t = f(x,t,u,ux,uxx); .x .t .u .u_end" => |a| field(nu::pde1d(&a.ex(0)?, &a.ex(1)?, &a.ex(2)?, &a.ex(3)?, a.num(4)?, a.num(5)?, a.int(6, 5, 1_000_000)?, a.num(7)?, a.int(8, 1, 10_000_000)?, &a.ps(9)?)?);
    "wave1d" "wave1d(c, u0, v0, a, b, nx, T, nt [, param])  u_tt = c^2 u_xx, ujung tetap" => |a| field(nu::wave1d(a.num(0)?, a.num(3)?, a.num(4)?, a.int(5, 5, 1_000_000)?, a.num(6)?, a.int(7, 2, 10_000_000)?, &a.ex(1)?, &a.ex(2)?, &a.ps(8)?)?);
    "poisson2d" "poisson2d(f, g, ax, bx, ay, by, nx, ny [, param])  u_xx + u_yy = f, u = g di batas" => |a| t(nu::poisson2d(&a.ex(0)?, &a.ex(1)?, a.num(2)?, a.num(3)?, a.num(4)?, a.num(5)?, a.int(6, 3, 5000)?, a.int(7, 3, 5000)?, &a.ps(8)?)?);
    // ---- optimasi dan pencocokan
    "minimize" "minimize(f, [\"x\",\"y\"], x0 [, [\"x + y <= 1\"]] [, param])  optimum lokal; .x .f .status" => |a| { let (e, n, x) = (a.ex(0)?, a.names(1)?, a.vec(2)?); a.same(x.len(), n.len(), "jumlah tebakan awal dan variabel")?; let c = cons(a, 3)?; let w = nu::nlp(&e, &c, &n, &x, &a.ps(4)?).map_err(|e| format!("minimize: {}", e))?; let ok = w.viol < 1e-6 && w.grad < 1e-5 * w.f.abs().max(1.0); let mut o = vec![("status", Value::Str(if ok { "local_optimal" } else { "inaccurate" }.into())), ("f", sc(w.f)), ("x", tv(col(w.x))), ("grad_norm", sc(w.grad)), ("viol", sc(w.viol.max(0.0))), ("iters", sc(w.iters as f64))]; if !c.is_empty() { o.push(("multipliers", tv(col(w.mult)))); } rec(o) };
    "minimize_with" "minimize_with(solver, f, [\"x\",\"y\"], x0, bawah, atas [, kendala] [, param])  solver: sqp, ipopt, knitro, conopt, couenne, baron, scip, ..." => |a| {
        let (s, e, n, x, l, h) = (a.str(0)?, a.ex(1)?, a.names(2)?, a.vec(3)?, a.vec(4)?, a.vec(5)?);
        a.same(x.len(), n.len(), "jumlah tebakan awal dan variabel")?; a.same(l.len(), n.len(), "jumlah batas bawah dan variabel")?; a.same(h.len(), n.len(), "jumlah batas atas dan variabel")?;
        let (c, p) = (cons(a, 6)?, a.ps(7)?);
        if s == "sqp" {
            let w = nu::nlp_sqp(&e, &c, &n, &x, &l, &h, &p).map_err(|e| format!("minimize_with: {}", e))?;
            return rec(vec![("status", Value::Str(if w.viol < 1e-6 && w.grad < 1e-5 { "local_optimal" } else { "inaccurate" }.into())), ("f", sc(w.f)), ("x", tv(col(w.x))), ("viol", sc(w.viol.max(0.0))), ("iters", sc(w.iters as f64)), ("engine", Value::Str("axiro-sqp".into()))]);
        }
        let k = axiro_bridge::catalog::find(s).ok_or_else(|| format!("minimize_with: solver '{}' tidak dikenal; pakai \"sqp\" atau nama solver luar", s))?;
        if !k.can.contains('N') { return Err(format!("minimize_with: {} bukan solver nonlinear", k.name)); }
        let cap = |v: f64| v.clamp(-1e30, 1e30);
        let x0: Vec<f64> = x.iter().zip(l.iter().zip(&h)).map(|(x, (l, h))| x.max(*l).min(*h)).collect();
        let row = |e: &E, lo: f64| -> Result<axiro_bridge::model::Row, String> { Ok(axiro_bridge::model::Row { nl: Some(nu::external_expr(e, &n, &p)?), lo, ..Default::default() }) };
        let m = axiro_bridge::model::Model { lo: l.iter().map(|v| cap(*v)).collect(), hi: h.iter().map(|v| cap(*v)).collect(), int: vec![false; n.len()], obj: row(&e, 0.0)?, rows: c.iter().map(|(g, eq)| row(g, if *eq { 0.0 } else { -1e30 })).collect::<Result<_, _>>()?, x0, convex: false, ..Default::default() };
        let r = axiro_bridge::solve(s, &m, 300.0)?;
        use axiro_bridge::Status as B;
        if r.x.is_empty() { return rec(vec![("status", Value::Str(match r.status { B::Infeasible => "infeasible", B::Unbounded => "unbounded", _ => "failed" }.into())), ("engine", Value::Str(k.id.into()))]); }
        // Nilai dan pelanggaran dihitung ulang di sini, bukan diambil dari solver
        let mut es = vec![e.clone()]; es.extend(c.iter().map(|q| q.0.clone()));
        let v = nu::Sys::new(&es, &n, &[], &p)?.val(&r.x);
        let mut viol = c.iter().zip(&v[1..]).fold(0.0f64, |m, (q, v)| m.max(if q.1 { v.abs() } else { *v }));
        for i in 0..n.len() { viol = viol.max(l[i] - r.x[i]).max(r.x[i] - h[i]); }
        let st = if viol > 1e-5 { "inaccurate" } else if r.status != B::Optimal { "feasible" } else if k.can.contains('G') { "optimal" } else { "local_optimal" };
        rec(vec![("status", Value::Str(st.into())), ("f", sc(v[0])), ("x", tv(col(r.x))), ("viol", sc(viol)), ("engine", Value::Str(k.id.into()))])
    };
    "minimize_global" "minimize_global(f, [\"x\",\"y\"], bawah, atas [, kendala] [, param] [, \"de\" | \"pso\"] [, iterasi] [, benih])  heuristik global; .x .f .viol .history" => |a| {
        let (e, n, l, h) = (a.ex(0)?, a.names(1)?, a.vec(2)?, a.vec(3)?);
        a.same(l.len(), n.len(), "jumlah batas bawah dan variabel")?; a.same(h.len(), n.len(), "jumlah batas atas dan variabel")?;
        use axiro_solver::meta::{Method, Opts};
        let method = if a.a.len() > 6 { match a.str(6)? { "de" => Method::De, "pso" => Method::Pso, m => return Err(format!("minimize_global: metode '{}' tidak ada; pilih \"de\" atau \"pso\"", m)) } } else { Method::De };
        let o = Opts { method, iters: if a.a.len() > 7 { a.int(7, 1, 10_000_000)? } else { 1000 }, seed: if a.a.len() > 8 { a.num(8)? as u64 } else { 1 }, ..Default::default() };
        let r = nu::global_min(&e, &cons(a, 4)?, &n, &l, &h, &o, &a.ps(5)?).map_err(|e| format!("minimize_global: {}", e))?;
        rec(vec![("status", Value::Str(if r.viol <= 1e-9 { "heuristic" } else { "infeasible" }.into())), ("f", sc(r.f)), ("x", tv(col(r.x))), ("viol", sc(r.viol)), ("evals", sc(r.evals as f64)), ("history", tv(col(r.history)))])
    };
    "curve_fit" "curve_fit(model, \"x\", xdata, ydata, [\"a\",\"b\"], p0 [, param])  regresi nonlinear; .p .se .r2 .rss" => |a| { let (e, x, xd, yd, n, p) = (a.ex(0)?, a.str(1)?, a.vec(2)?, a.vec(3)?, a.names(4)?, a.vec(5)?); a.same(xd.len(), yd.len(), "panjang xdata dan ydata")?; a.same(p.len(), n.len(), "jumlah tebakan awal dan parameter")?; if xd.len() < n.len() { return a.bad("data lebih sedikit daripada parameter"); } let (p, q, h) = nu::curve_fit(&e, x, &xd, &yd, &n, &p, &a.ps(6)?)?; let sst = var(&yd) * (yd.len() as f64 - 1.0); let df = xd.len() - n.len(); let se = match la::inv(&h) { Ok(i) if df > 0 => (0..n.len()).map(|k| (i.data[k * n.len() + k] * q / df as f64).sqrt()).collect(), _ => vec![f64::NAN; n.len()] }; rec(vec![("p", tv(col(p))), ("se", tv(col(se))), ("r2", sc(1.0 - q / sst)), ("rss", sc(q))]) };
    // ---- kendali
    "lyap" "lyap(A, Q)  solusi A X + X A' + Q = 0" => |a| t(la::lyap(&a.ten(0)?, &a.ten(1)?)?);
    "lqr" "lqr(A, B, Q, R)  kendali optimal u = -K x; .K .P; juga lqr(G, Q, R)" => |a| { if let Some(r) = crate::control::over("lqr", a.a) { return r; } let (k, p) = la::lqr(&a.ten(0)?, &a.ten(1)?, &a.ten(2)?, &a.ten(3)?)?; rec(vec![("K", tv(k)), ("P", tv(p))]) };
    "c2d" "c2d(A, B, Ts)  diskretisasi zero-order hold; .A .B; juga c2d(G, Ts)" => |a| { if let Some(r) = crate::control::over("c2d", a.a) { return r; } let (x, b, h) = (a.ten(0)?, a.ten(1)?, a.num(2)?); let (n, m) = (x.rows, b.cols); a.same(b.rows, n, "baris A dan B")?; a.same(x.cols, n, "A harus persegi")?; let k = n + m; let mut z = M::zeros(k, k); for i in 0..n { for j in 0..n { z.data[i * k + j] = x.data[i * n + j] * h; } for j in 0..m { z.data[i * k + n + j] = b.data[i * m + j] * h; } } let e = la::expm(&z)?; let pick = |c0: usize, c: usize| M::from_vec(n, c, (0..n).flat_map(|i| e.data[i * k + c0..i * k + c0 + c].to_vec()).collect()); rec(vec![("A", tv(pick(0, n))), ("B", tv(pick(n, m)))]) };
    // ---- interpolasi dan sinyal
    "interp1" "interp1(x, y, xq)  interpolasi linear" => |a| { let (x, y) = (a.vec(0)?, a.vec(1)?); a.same(x.len(), y.len(), "panjang x dan y")?; if x.len() < 2 || x.windows(2).any(|w| !(w[0] < w[1])) { return a.bad("x harus menaik"); } map(&A { n: a.n, a: &a.a[2..], u: a.u }, |q| { if q < x[0] || q > x[x.len() - 1] { return f64::NAN; } let i = x.partition_point(|v| *v <= q).clamp(1, x.len() - 1); y[i - 1] + (y[i] - y[i - 1]) * (q - x[i - 1]) / (x[i] - x[i - 1]) }) };
    "spline" "spline(x, y, xq)  spline kubik alami" => |a| { let (x, y, q) = (a.vec(0)?, a.vec(1)?, a.ten(2)?); a.same(x.len(), y.len(), "panjang x dan y")?; if x.len() < 2 || x.windows(2).any(|w| !(w[0] < w[1])) { return a.bad("x harus menaik"); } t(M::from_vec(q.rows, q.cols, nu::spline(&x, &y, &q.data))) };
    "fft" "fft(x)  transformasi Fourier; kolom: riil, imajiner" => |a| { let m = a.ten(0)?; let (mut p, mut q) = if m.cols == 2 && m.rows > 1 { (m.data.iter().step_by(2).cloned().collect(), m.data.iter().skip(1).step_by(2).cloned().collect()) } else { let n = m.data.len(); (m.data, vec![0.0; n]) }; nu::fft(&mut p, &mut q, false); t(M::from_vec(p.len(), 2, p.iter().zip(&q).flat_map(|(x, y)| [*x, *y]).collect())) };
    "ifft" "ifft(X)  invers fft; X berkolom riil, imajiner" => |a| { let m = a.ten(0)?; if m.cols != 2 { return a.bad("X harus 2 kolom"); } let (mut p, mut q): (Vec<f64>, Vec<f64>) = (m.data.iter().step_by(2).cloned().collect(), m.data.iter().skip(1).step_by(2).cloned().collect()); nu::fft(&mut p, &mut q, true); t(M::from_vec(p.len(), 2, p.iter().zip(&q).flat_map(|(x, y)| [*x, *y]).collect())) };
    "convolve" "convolve(a, b)  konvolusi penuh" => |a| { let (x, y) = (a.vec(0)?, a.vec(1)?); let mut z = vec![0.0; x.len() + y.len() - 1]; for i in 0..x.len() { for j in 0..y.len() { z[i + j] += x[i] * y[j]; } } t(col(z)) };
    // ---- fungsi elemen
    "sqrt" "sqrt(x)  akar, angka atau tensor" => |a| map(a, f64::sqrt); "exp" "exp(x)" => |a| map(a, f64::exp); "log" "log(x)  logaritma natural" => |a| map(a, f64::ln);
    "log10" "log10(x)" => |a| map(a, f64::log10); "log2" "log2(x)" => |a| map(a, f64::log2); "abs" "abs(x)" => |a| map(a, f64::abs);
    "sin" "sin(x)" => |a| map(a, f64::sin); "cos" "cos(x)" => |a| map(a, f64::cos); "tan" "tan(x)" => |a| map(a, f64::tan);
    "asin" "asin(x)" => |a| map(a, f64::asin); "acos" "acos(x)" => |a| map(a, f64::acos); "atan" "atan(x)" => |a| map(a, f64::atan); "atan2" "atan2(y, x)" => |a| map2(a, f64::atan2);
    "sinh" "sinh(x)" => |a| map(a, f64::sinh); "cosh" "cosh(x)" => |a| map(a, f64::cosh); "tanh" "tanh(x)" => |a| map(a, f64::tanh);
    "floor" "floor(x)" => |a| map(a, f64::floor); "ceil" "ceil(x)" => |a| map(a, f64::ceil); "round" "round(x)" => |a| map(a, f64::round); "sign" "sign(x)" => |a| map(a, |x| Fun::Sign.eval(x));
    "pow" "pow(a, b)  sama dengan a ^ b" => |a| map2(a, |x, y| if y == 2.0 { x * x } else { x.powf(y) });
    "gamma" "gamma(x)  fungsi gamma" => |a| map(a, sp::gamma); "lgamma" "lgamma(x)" => |a| map(a, sp::lgamma); "digamma" "digamma(x)" => |a| map(a, sp::digamma);
    "erf" "erf(x)" => |a| map(a, sp::erf); "erfc" "erfc(x)" => |a| map(a, sp::erfc); "beta" "beta(a, b)" => |a| map2(a, |x, y| (sp::lgamma(x) + sp::lgamma(y) - sp::lgamma(x + y)).exp());
    "besselj" "besselj(n, x)  fungsi Bessel J orde bulat" => |a| { let n = a.num(0)?; if n.fract() != 0.0 { return a.bad("orde harus bulat"); } s(sp::besselj(n as i32, a.num(1)?)) };
    // ---- statistik dan acak
    "sum" "sum(A)" => |a| s(crate::lane::of(0, &a.vec(0)?)); "mean" "mean(A)" => |a| s(crate::lane::of(1, &a.vec(0)?)); "variance" "variance(A)  pembagi n - 1" => |a| s(var(&a.vec(0)?)); "std" "std(A)  pembagi n - 1" => |a| s(var(&a.vec(0)?).sqrt());
    "prod" "prod(A)" => |a| s(a.vec(0)?.iter().product()); "dot" "dot(a, b)" => |a| { let (x, y) = (a.vec(0)?, a.vec(1)?); a.same(x.len(), y.len(), "panjang harus sama")?; s(x.iter().zip(&y).map(|(p, q)| p * q).sum()) };
    "min" "min(A) atau min(a, b)" => |a| if a.a.len() > 1 { map2(a, f64::min) } else { s(crate::lane::of(2, &a.vec(0)?)) }; "max" "max(A) atau max(a, b)" => |a| if a.a.len() > 1 { map2(a, f64::max) } else { s(crate::lane::of(3, &a.vec(0)?)) };
    "argmin" "argmin(A)  indeks nilai terkecil" => |a| { let v = a.vec(0)?; s((0..v.len()).min_by(|&i, &j| v[i].total_cmp(&v[j])).unwrap_or(0) as f64) }; "argmax" "argmax(A)  indeks nilai terbesar" => |a| { let v = a.vec(0)?; s((0..v.len()).rev().max_by(|&i, &j| v[i].total_cmp(&v[j])).unwrap_or(0) as f64) };
    "median" "median(A)" => |a| { let mut v = a.vec(0)?; v.sort_by(f64::total_cmp); let n = v.len(); s(0.5 * (v[(n - 1) / 2] + v[n / 2])) };
    "sort" "sort(A)  urut menaik" => |a| { let mut v = a.vec(0)?; v.sort_by(f64::total_cmp); t(M::of(v.len(), 1, v)) };
    "cumsum" "cumsum(A)" => |a| { let mut z = 0.0; t(col(a.vec(0)?.iter().map(|x| { z += x; z }).collect())) };
    "sum_rows" "sum_rows(A)  jumlah tiap baris" => |a| { let m = a.ten(0)?; t(col(m.data.chunks(m.cols).map(|r| r.iter().sum()).collect())) }; "sum_cols" "sum_cols(A)  jumlah tiap kolom" => |a| { let m = a.ten(0)?; t(M::from_vec(1, m.cols, (0..m.cols).map(|j| (0..m.rows).map(|i| m.data[i * m.cols + j]).sum()).collect())) };
    "covariance" "covariance(X)  kovarians antarkolom" => |a| { let m = a.ten(0)?; if m.rows < 2 { return a.bad("butuh minimal 2 baris"); } t(cov(&m)) };
    "corr" "corr(x, y)  korelasi Pearson" => |a| { let (x, y) = (a.vec(0)?, a.vec(1)?); a.same(x.len(), y.len(), "panjang harus sama")?; let (p, q) = (mean(&x), mean(&y)); s(x.iter().zip(&y).map(|(a, b)| (a - p) * (b - q)).sum::<f64>() / ((x.len() as f64 - 1.0) * (var(&x) * var(&y)).sqrt())) };
    "normal_cdf" "normal_cdf(x)" => |a| map(a, sp::normal_cdf); "normal_inv" "normal_inv(p)  kuantil normal baku" => |a| map(a, sp::normal_inv); "normal_pdf" "normal_pdf(x)" => |a| map(a, |x| (-0.5 * x * x).exp() / (2.0 * std::f64::consts::PI).sqrt());
    "seed" "seed(n)  benih acak untuk randn; n bilangan bulat >= 0" => |a| { set_seed(a.int(0, 0, 1 << 52)? as u64); s(0.0) }; "next_seed" "next_seed()  benih berikutnya dari aliran acak" => |_a| s(next_seed() as f64);
    "rand_uniform" "rand_uniform(baris, kolom, a, b, benih)" => |a| { let (n, m, p, q) = (a.int(0, 1, 1 << 40)?, a.int(1, 1, 1 << 40)?, a.num(2)?, a.num(3)?); let mut g = sp::Rng(a.num_or(4, 1.0)? as u64); t(M::from_vec(n, m, (0..n * m).map(|_| p + (q - p) * g.u()).collect())) };
    "rand_normal" "rand_normal(baris, kolom, rerata, simpangan, benih)" => |a| { let (n, m, p, q) = (a.int(0, 1, 1 << 40)?, a.int(1, 1, 1 << 40)?, a.num(2)?, a.num(3)?); let mut g = sp::Rng(a.num_or(4, 1.0)? as u64); t(M::from_vec(n, m, (0..n * m).map(|_| p + q * g.normal()).collect())) };
    // ---- ML / DL
    "softmax" "softmax(X)  per baris; mendukung param()" => |a| t(softmax(&a.ten(0)?));
    "cross_entropy" "cross_entropy(logit, target_onehot)  rerata; mendukung param()" => |a| { let (x, y) = (a.ten(0)?, a.ten(1)?); if x.rows != y.rows || x.cols != y.cols { return a.bad("ukuran logit dan target harus sama"); } s(ce(&x, &y)) };
    "onehot" "onehot(label, kelas)" => |a| { let (v, k) = (a.vec(0)?, a.int(1, 1, 1 << 30)?); let mut m = M::zeros(v.len(), k); for (i, x) in v.iter().enumerate() { if x.fract() != 0.0 || *x < 0.0 || *x >= k as f64 { return a.bad(&format!("label {} di luar 0..{}", x, k)); } m.data[i * k + *x as usize] = 1.0; } t(m) };
    "adam_step" "adam_step(W, g, m, v, t, lr)  satu langkah Adam; .W .m .v (t mulai 1)" => |a| { let (mut w, g, mut m, mut v, k, lr) = (a.ten(0)?, a.ten(1)?, a.ten(2)?, a.ten(3)?, a.num(4)?, a.num(5)?); for x in [&g, &m, &v] { a.same(x.data.len(), w.data.len(), "ukuran W, g, m, v harus sama")?; } for i in 0..w.data.len() { m.data[i] = 0.9 * m.data[i] + 0.1 * g.data[i]; v.data[i] = 0.999 * v.data[i] + 0.001 * g.data[i] * g.data[i]; w.data[i] -= lr * m.data[i] / (1.0 - 0.9f64.powf(k)) / ((v.data[i] / (1.0 - 0.999f64.powf(k))).sqrt() + 1e-8); } rec(vec![("W", tv(w)), ("m", tv(m)), ("v", tv(v))]) };
    "standardize" "standardize(X)  tiap kolom rerata 0, simpangan 1" => |a| { let mut m = a.ten(0)?; for j in 0..m.cols { let c: Vec<f64> = (0..m.rows).map(|i| m.data[i * m.cols + j]).collect(); let (u, d) = (mean(&c), var(&c).sqrt()); for i in 0..m.rows { m.data[i * m.cols + j] = if d > 0.0 { (c[i] - u) / d } else { 0.0 }; } } t(m) };
    "pca" "pca(X, k)  .scores .components .explained" => |a| { let x = a.ten(0)?; let k = a.int(1, 1, x.cols)?; if x.rows < 2 { return a.bad("butuh minimal 2 baris"); } let (w, v) = la::eigh(&cov(&x))?; let d = x.cols; let mut c = M::zeros(d, k); for j in 0..k { let q = d - 1 - j; let big = (0..d).map(|i| v.data[i * d + q]).fold(0.0f64, |m, y| if y.abs() > m.abs() { y } else { m }); for i in 0..d { c.data[i * k + j] = v.data[i * d + q] * big.signum(); } } let mu: Vec<f64> = (0..d).map(|j| (0..x.rows).map(|i| x.data[i * d + j]).sum::<f64>() / x.rows as f64).collect(); let mut y = x; for i in 0..y.data.len() { y.data[i] -= mu[i % d]; } let tot: f64 = w.iter().sum(); rec(vec![("scores", tv(la::mm(&y, &c))), ("components", tv(c)), ("explained", tv(col((0..k).map(|j| w[d - 1 - j] / tot).collect())))]) };
    "kmeans" "kmeans(X, k, benih)  .labels .centers .inertia" => |a| { let x = a.ten(0)?; let k = a.int(1, 1, x.rows)?; let mut g = sp::Rng(a.num_or(2, 1.0)? as u64); let d = x.cols; let dist = |i: usize, c: &[f64]| (0..d).map(|j| (x.data[i * d + j] - c[j]).powi(2)).sum::<f64>(); let mut best: Option<(f64, Vec<f64>, Vec<f64>)> = None; for _ in 0..10 { let mut c: Vec<f64> = { let i = (g.u() * x.rows as f64) as usize; x.data[i * d..(i + 1) * d].to_vec() }; while c.len() < k * d { let w: Vec<f64> = (0..x.rows).map(|i| c.chunks(d).map(|q| dist(i, q)).fold(f64::INFINITY, f64::min)).collect(); let mut r = g.u() * w.iter().sum::<f64>(); let mut i = 0; while i + 1 < x.rows && r > w[i] { r -= w[i]; i += 1; } c.extend_from_slice(&x.data[i * d..(i + 1) * d]); } let mut lab = vec![usize::MAX; x.rows]; let mut e = 0.0; for _ in 0..300 { let mut ch = false; e = 0.0; for i in 0..x.rows { let (m, j) = c.chunks(d).enumerate().map(|(j, q)| (dist(i, q), j)).fold((f64::INFINITY, 0), |a, b| if b.0 < a.0 { b } else { a }); e += m; if lab[i] != j { lab[i] = j; ch = true; } } if !ch { break; } for j in 0..k { let n = lab.iter().filter(|q| **q == j).count(); if n > 0 { for q in 0..d { c[j * d + q] = (0..x.rows).filter(|i| lab[*i] == j).map(|i| x.data[i * d + q]).sum::<f64>() / n as f64; } } } } if best.as_ref().map_or(true, |b| e < b.0) { best = Some((e, lab.iter().map(|x| *x as f64).collect(), c)); } } let (e, l, c) = best.unwrap(); rec(vec![("labels", tv(col(l))), ("centers", tv(M::from_vec(k, d, c))), ("inertia", sc(e))]) };
    // ---- trigonometri dan vektor tambahan
    "sec" "sec(x)" => |a| map(a, |x| 1.0 / x.cos()); "csc" "csc(x)" => |a| map(a, |x| 1.0 / x.sin()); "cot" "cot(x)" => |a| map(a, |x| 1.0 / x.tan());
    "asinh" "asinh(x)" => |a| map(a, f64::asinh); "acosh" "acosh(x)" => |a| map(a, f64::acosh); "atanh" "atanh(x)" => |a| map(a, f64::atanh);
    "deg" "deg(x)  radian menjadi derajat" => |a| map(a, f64::to_degrees); "rad" "rad(x)  derajat menjadi radian" => |a| map(a, f64::to_radians);
    "sinc" "sinc(x)  sin(x)/x" => |a| map(a, |x| if x == 0.0 { 1.0 } else { x.sin() / x }); "hypot" "hypot(a, b)  akar(a^2 + b^2)" => |a| map2(a, f64::hypot);
    "unit" "unit(v)  vektor satuan searah v" => |a| { let m = a.ten(0)?; let n = la::fro(&m); if n == 0.0 { return a.bad("vektor nol tidak punya arah"); } t(la::axpby(&m, 1.0 / n, &m, 0.0)) };
    "outer" "outer(a, b)  hasil kali luar a b'" => |a| { let (x, y) = (a.vec(0)?, a.vec(1)?); t(M::from_vec(x.len(), y.len(), x.iter().flat_map(|p| y.iter().map(move |q| p * q)).collect())) };
    "angle" "angle(a, b)  sudut antara dua vektor (radian)" => |a| { let (x, y) = (a.vec(0)?, a.vec(1)?); a.same(x.len(), y.len(), "panjang harus sama")?; let n = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>().sqrt(); let d = n(&x) * n(&y); if d == 0.0 { return a.bad("vektor nol tidak punya arah"); } s((x.iter().zip(y.iter()).map(|(p, q)| p * q).sum::<f64>() / d).clamp(-1.0, 1.0).acos()) };
    "project" "project(a, b)  proyeksi a pada b" => |a| { let (x, y) = (a.vec(0)?, a.vec(1)?); a.same(x.len(), y.len(), "panjang harus sama")?; let d: f64 = y.iter().map(|v| v * v).sum(); if d == 0.0 { return a.bad("b tidak boleh nol"); } let k = x.iter().zip(y.iter()).map(|(p, q)| p * q).sum::<f64>() / d; t(col(y.iter().map(|v| k * v).collect())) };
    "norm1" "norm1(v)  jumlah nilai mutlak" => |a| s(a.vec(0)?.iter().map(|x| x.abs()).sum()); "norm_inf" "norm_inf(v)  nilai mutlak terbesar" => |a| s(a.vec(0)?.iter().fold(0.0, |m, x| m.max(x.abs())));
    // ---- teori kendali tambahan
    "ctrb" "ctrb(A, B)  matriks keterkendalian [B AB A^2B ...]" => |a| { let (x, b) = sys2(a)?; t(krylov(&x, &b)) };
    "obsv" "obsv(A, C)  matriks keteramatan [C; CA; CA^2; ...]" => |a| { let (x, c) = (a.ten(0)?, a.ten(1)?); a.same(x.rows, x.cols, "A harus persegi")?; a.same(c.cols, x.rows, "kolom C dan ukuran A")?; t(krylov(&x.transpose(), &c.transpose()).transpose()) };
    "is_stable" "is_stable(A [, \"discrete\"])  1 bila semua nilai eigen stabil" => |a| { let (w, _) = la::eig(&a.ten(0)?)?; let d = a.a.len() > 1 && a.str(1)? == "discrete"; s(w.iter().all(|c| if d { c.0.hypot(c.1) < 1.0 } else { c.0 < 0.0 }) as u8 as f64) };
    "dlqr" "dlqr(Ad, Bd, Q, R)  LQR waktu diskret, u = -K x; .K .P" => |a| { let (k, p) = dare(&a.ten(0)?, &a.ten(1)?, &a.ten(2)?, &a.ten(3)?).map_err(|e| format!("dlqr: {e}"))?; rec(vec![("K", tv(k)), ("P", tv(p))]) };
    "dlyap" "dlyap(A, Q)  solusi A X A' - X + Q = 0" => |a| { let (x, q) = (a.ten(0)?, a.ten(1)?); a.same(x.rows, x.cols, "A harus persegi")?; a.same(q.rows, x.rows, "ukuran A dan Q")?; a.same(q.cols, x.rows, "ukuran A dan Q")?; let n = x.rows; let k = la::axpby(&la::eye(n * n), 1.0, &la::kron(&x, &x), -1.0); t(M::of(n, n, la::solve(&k, &M::of(n * n, 1, q.data))?.data)) };
    "place" "place(A, B, kutub)  penempatan kutub satu masukan (Ackermann); K untuk u = -K x" => |a| {
        let (x, b) = sys2(a)?; let n = x.rows; if b.cols != 1 { return a.bad("B harus satu kolom"); }
        let w = a.ten(2)?; let z: Vec<C> = if w.cols == 2 && w.rows == n { w.data.chunks(2).map(|c| C(c[0], c[1])).collect() } else { w.data.iter().map(|v| C(*v, 0.0)).collect() };
        a.same(z.len(), n, "banyak kutub dan ukuran A")?;
        let mut p: Vec<C> = vec![C(1.0, 0.0)];
        for r in &z { let mut q = vec![C(0.0, 0.0); p.len() + 1]; for (i, c) in p.iter().enumerate() { q[i].0 += c.0; q[i].1 += c.1; q[i + 1].0 -= c.0 * r.0 - c.1 * r.1; q[i + 1].1 -= c.0 * r.1 + c.1 * r.0; } p = q; }
        if p.iter().any(|c| c.1.abs() > 1e-9 * (1.0 + c.0.abs())) { return a.bad("kutub kompleks harus berpasangan konjugat: [riil, imajiner] tiap baris"); }
        let mut f = M::zeros(n, n); for c in &p { f = la::axpby(&la::mm(&f, &x), 1.0, &la::eye(n), c.0); }
        let mut e = M::zeros(1, n); e.data[n - 1] = 1.0;
        let k = la::solve(&krylov(&x, &b).transpose(), &e.transpose()).map_err(|_| "place: sistem tidak terkendali".to_string())?;
        t(la::mm(&k.transpose(), &f))
    };
    "kalman" "kalman(A, C, Q, R)  penguat pengamat kontinu; .L .P" => |a| { let (k, p) = la::lqr(&a.ten(0)?.transpose(), &a.ten(1)?.transpose(), &a.ten(2)?, &a.ten(3)?)?; rec(vec![("L", tv(k.transpose())), ("P", tv(p))]) };
    "kalman_step" "kalman_step(x, P, u, y, A, B, C, Q, R)  satu langkah filter Kalman diskret; .x .P .K" => |a| {
        let g = |i: usize| a.ten(i); let (x, p, u, y, f, b, c, q, r) = (g(0)?, g(1)?, g(2)?, g(3)?, g(4)?, g(5)?, g(6)?, g(7)?, g(8)?);
        let n = f.rows; for (m, r, c, w) in [(&x, n, 1, "x"), (&p, n, n, "P"), (&f, n, n, "A"), (&b, n, u.rows, "B"), (&c, y.rows, n, "C"), (&q, n, n, "Q"), (&r, y.rows, y.rows, "R")] { if m.rows != r || m.cols != c { return a.bad(&format!("{} harus {}x{}, diberi {}x{}", w, r, c, m.rows, m.cols)); } }
        let xp = la::mm(&f, &x).add(&la::mm(&b, &u)); let pp = la::mm(&la::mm(&f, &p), &f.transpose()).add(&q);
        let si = la::mm(&la::mm(&c, &pp), &c.transpose()).add(&r); let k = la::solve(&si.transpose(), &la::mm(&c, &pp.transpose()))?.transpose();
        let xn = xp.add(&la::mm(&k, &y.sub(&la::mm(&c, &xp)))); let i = la::eye(n).sub(&la::mm(&k, &c));
        let pn = la::mm(&la::mm(&i, &pp), &i.transpose()).add(&la::mm(&la::mm(&k, &r), &k.transpose()));
        rec(vec![("x", tv(xn)), ("P", tv(pn)), ("K", tv(k))])
    };
    "tf2ss" "tf2ss(pembilang, penyebut)  fungsi alih menjadi ruang keadaan; .A .B .C .D" => |a| { let (x, b, c, d) = tf2ss(&a.vec(0)?, &a.vec(1)?).map_err(|e| format!("tf2ss: {e}"))?; rec(vec![("A", tv(x)), ("B", tv(b)), ("C", tv(c)), ("D", sc(d))]) };
    "step_response" "step_response(pembilang, penyebut, T, n)  tanggapan undak; .t .y" => |a| {
        let (x, b, c, d) = tf2ss(&a.vec(0)?, &a.vec(1)?).map_err(|e| format!("step_response: {e}"))?; let (h, n) = (a.num(2)?, a.int(3, 2, 10_000_000)?); if h <= 0.0 { return a.bad("T harus > 0"); } let dt = h / (n - 1) as f64; let m = x.rows;
        let mut z = M::zeros(m + 1, m + 1); for i in 0..m { for j in 0..m { z.data[i * (m + 1) + j] = x.data[i * m + j] * dt; } z.data[i * (m + 1) + m] = b.data[i] * dt; }
        let e = la::expm(&z)?; let mut w = vec![0.0; m + 1]; w[m] = 1.0; let mut y = Vec::with_capacity(n);
        for _ in 0..n { y.push((0..m).map(|i| c.data[i] * w[i]).sum::<f64>() + d); w = (0..=m).map(|i| (0..=m).map(|j| e.data[i * (m + 1) + j] * w[j]).sum()).collect(); }
        rec(vec![("t", tv(col((0..n).map(|i| i as f64 * dt).collect()))), ("y", tv(col(y)))])
    };
    "step_info" "step_info(t, y)  .final .overshoot (%) .peak_time .rise_time .settling_time (2%)" => |a| {
        let (x, y) = (a.vec(0)?, a.vec(1)?); a.same(x.len(), y.len(), "panjang t dan y")?; if x.len() < 2 { return a.bad("butuh minimal 2 titik"); } let f = y[y.len() - 1]; if f == 0.0 { return a.bad("nilai akhir nol"); }
        let r: Vec<f64> = y.iter().map(|v| v / f).collect(); let k = (0..r.len()).max_by(|i, j| r[*i].total_cmp(&r[*j])).unwrap(); let at = |v: f64| x[r.iter().position(|q| *q >= v).unwrap_or(r.len() - 1)];
        let z = r.iter().rposition(|q| (q - 1.0).abs() > 0.02).map_or(x[0], |i| x[(i + 1).min(x.len() - 1)]);
        rec(vec![("final", sc(f)), ("overshoot", sc((100.0 * (r[k] - 1.0)).max(0.0))), ("peak_time", sc(x[k])), ("rise_time", sc(at(0.9) - at(0.1))), ("settling_time", sc(z))])
    };
    "freq_response" "freq_response(pembilang, penyebut, w)  tanggapan frekuensi; .mag .db .phase (derajat)" => |a| { let (n, d, w) = (a.vec(0)?, a.vec(1)?, a.vec(2)?); let g: Vec<C> = w.iter().map(|w| tf_at(&n, &d, *w)).collect(); let m: Vec<f64> = g.iter().map(|c| c.0.hypot(c.1)).collect(); rec(vec![("db", tv(col(m.iter().map(|v| 20.0 * v.log10()).collect()))), ("mag", tv(col(m))), ("phase", tv(col(unwrap(&g))))]) };
    "margins" "margins(pembilang, penyebut)  .gm (kali) .pm (derajat) .wg .wp untuk umpan balik satuan; inf bila tidak memotong" => |a| {
        let (n, d) = (a.vec(0)?, a.vec(1)?); let mut w: Vec<f64> = (0..=24000).map(|i| 10f64.powf(-6.0 + 12.0 * i as f64 / 24000.0)).collect(); w.dedup();
        let g: Vec<C> = w.iter().map(|w| tf_at(&n, &d, *w)).collect(); let ph = unwrap(&g); let m: Vec<f64> = g.iter().map(|c| c.0.hypot(c.1)).collect();
        let (mut gm, mut wg, mut pm, mut wp) = (f64::INFINITY, f64::NAN, f64::INFINITY, f64::NAN);
        for i in 1..w.len() { let mid = |f: f64| (w[i - 1].ln() + f * (w[i] / w[i - 1]).ln()).exp();
            let (p, q) = ((ph[i - 1] + 180.0) / 360.0, (ph[i] + 180.0) / 360.0); if p.floor() != q.floor() { let z = p.max(q).floor(); let f = (z - p) / (q - p); let k = m[i - 1] * (m[i] / m[i - 1]).powf(f); if 1.0 / k < gm && k > 0.0 { gm = 1.0 / k; wg = mid(f); } }
            if (m[i - 1] - 1.0) * (m[i] - 1.0) < 0.0 { let f = m[i - 1].ln() / (m[i - 1] / m[i]).ln(); let e = 180.0 + ph[i - 1] + f * (ph[i] - ph[i - 1]); if e.abs() < pm.abs() { pm = e; wp = mid(f); } } }
        rec(vec![("gm", sc(gm)), ("pm", sc(pm)), ("wg", sc(wg)), ("wp", sc(wp))])
    };
    // ---- ML tambahan
    "linreg" "linreg(X, y [, lambda])  regresi linear/ridge dengan intersep; .w .b .r2" => |a| {
        let (x, y) = (a.ten(0)?, a.vec(1)?); let l = a.num_or(2, 0.0)?; a.same(x.rows, y.len(), "baris X dan panjang y")?; let (n, d) = (x.rows, x.cols);
        let mu: Vec<f64> = (0..d).map(|j| (0..n).map(|i| x.data[i * d + j]).sum::<f64>() / n as f64).collect(); let my = mean(&y);
        let k = if l > 0.0 { d } else { 0 }; let mut z = M::zeros(n + k, d); let mut v = vec![0.0; n + k]; for i in 0..n { for j in 0..d { z.data[i * d + j] = x.data[i * d + j] - mu[j]; } v[i] = y[i] - my; } for j in 0..k { z.data[(n + j) * d + j] = l.sqrt(); }
        let w = la::mm(&la::pinv(&z)?, &col(v)); let b = my - (0..d).map(|j| w.data[j] * mu[j]).sum::<f64>();
        let p: Vec<f64> = (0..n).map(|i| b + (0..d).map(|j| x.data[i * d + j] * w.data[j]).sum::<f64>()).collect();
        rec(vec![("w", tv(w)), ("b", sc(b)), ("r2", sc(r2(&y, &p)))])
    };
    "logreg" "logreg(X, y, lambda)  klasifikasi logistik 0/1 (Newton); .w .b .prob" => |a| {
        let (x, y, l) = (a.ten(0)?, a.vec(1)?, a.num_or(2, 1e-6)?); a.same(x.rows, y.len(), "baris X dan panjang y")?; if y.iter().any(|v| *v != 0.0 && *v != 1.0) { return a.bad("y harus 0 atau 1"); } if l <= 0.0 { return a.bad("lambda harus > 0"); }
        let (n, d) = (x.rows, x.cols + 1); let at = |i: usize, j: usize| if j + 1 == d { 1.0 } else { x.data[i * (d - 1) + j] }; let mut w = vec![0.0; d];
        let prob = |w: &[f64]| -> Vec<f64> { (0..n).map(|i| sp::sigmoid((0..d).map(|j| at(i, j) * w[j]).sum())).collect() };
        let cost = |w: &[f64]| (0..n).map(|i| { let z: f64 = (0..d).map(|j| at(i, j) * w[j]).sum(); sp::softplus(z) - y[i] * z }).sum::<f64>() + 0.5 * l * w[..d - 1].iter().map(|v| v * v).sum::<f64>();
        for _ in 0..100 { let p = prob(&w); let mut h = vec![0.0; d * d]; let mut g = vec![0.0; d]; for i in 0..n { let q = p[i] * (1.0 - p[i]); for j in 0..d { g[j] += (p[i] - y[i]) * at(i, j); for k in 0..d { h[j * d + k] += q * at(i, j) * at(i, k); } } } for j in 0..d - 1 { g[j] += l * w[j]; h[j * d + j] += l; } h[d * d - 1] += 1e-12;
            let s = la::solve(&M::from_vec(d, d, h), &col(g.clone()))?; let c = cost(&w); let mut k = 1.0; let nw = loop { let q: Vec<f64> = (0..d).map(|j| w[j] - k * s.data[j]).collect(); if cost(&q) <= c || k < 1e-8 { break q; } k *= 0.5; }; w = nw; if g.iter().all(|v| v.abs() < 1e-9 * n as f64) { break; } }
        let p = prob(&w); rec(vec![("w", tv(col(w[..d - 1].to_vec()))), ("b", sc(w[d - 1])), ("prob", tv(col(p)))])
    };
    "knn" "knn(Xlatih, ylatih, X, k)  kelas menurut k tetangga terdekat" => |a| { let (x, y, q, k) = (a.ten(0)?, a.vec(1)?, a.ten(2)?, a.int(3, 1, 1 << 30)?); a.same(x.rows, y.len(), "baris X dan panjang y")?; a.same(x.cols, q.cols, "banyak kolom")?; if k > x.rows { return a.bad("k melebihi banyaknya data"); } let d = x.cols;
        t(col(q.data.chunks(d).map(|r| { let mut v: Vec<(f64, usize)> = x.data.chunks(d).enumerate().map(|(i, p)| (p.iter().zip(r).map(|(a, b)| (a - b).powi(2)).sum(), i)).collect(); v.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1))); let v = &v[..k]; let votes = |c: f64| v.iter().filter(|e| y[e.1] == c).count(); let mut best = y[v[0].1]; for e in v { if votes(y[e.1]) > votes(best) { best = y[e.1]; } } best }).collect())) };
    "accuracy" "accuracy(y, prediksi)  bagian yang benar" => |a| { let (x, y) = (a.vec(0)?, a.vec(1)?); a.same(x.len(), y.len(), "panjang harus sama")?; s(x.iter().zip(y.iter()).filter(|(p, q)| p == q).count() as f64 / x.len() as f64) };
    "confusion" "confusion(y, prediksi, kelas)  baris = kelas sebenarnya, kolom = prediksi" => |a| { let (x, y, k) = (a.vec(0)?, a.vec(1)?, a.int(2, 1, 1 << 15)?); a.same(x.len(), y.len(), "panjang harus sama")?; let mut m = M::zeros(k, k); for (p, q) in x.iter().zip(y.iter()) { if [p, q].iter().any(|v| v.fract() != 0.0 || **v < 0.0 || **v >= k as f64) { return a.bad("label di luar 0..kelas"); } m.data[*p as usize * k + *q as usize] += 1.0; } t(m) };
    "r2_score" "r2_score(y, prediksi)  koefisien determinasi" => |a| { let (x, y) = (a.vec(0)?, a.vec(1)?); a.same(x.len(), y.len(), "panjang harus sama")?; s(r2(&x, &y)) };
    "rmse" "rmse(y, prediksi)  akar rerata kuadrat galat" => |a| { let (x, y) = (a.vec(0)?, a.vec(1)?); a.same(x.len(), y.len(), "panjang harus sama")?; s((x.iter().zip(y.iter()).map(|(p, q)| (p - q).powi(2)).sum::<f64>() / x.len() as f64).sqrt()) };
    "split_data" "split_data(X, y, bagian_latih, benih)  acak lalu bagi; .Xtr .ytr .Xte .yte" => |a| { let (x, y, f) = (a.ten(0)?, a.vec(1)?, a.num(2)?); a.same(x.rows, y.len(), "baris X dan panjang y")?; let n = y.len(); let m = (f * n as f64).round() as usize; if !(f > 0.0 && f < 1.0) || m == 0 || m == n { return a.bad("bagian_latih harus di antara 0 dan 1 dan menyisakan data uji"); }
        let mut g = sp::Rng(a.num_or(3, 1.0)? as u64); let mut o: Vec<usize> = (0..n).collect(); for i in (1..n).rev() { let j = ((g.u() * (i + 1) as f64) as usize).min(i); o.swap(i, j); }
        let pick = |q: &[usize]| (M::from_vec(q.len(), x.cols, q.iter().flat_map(|i| x.data[i * x.cols..(i + 1) * x.cols].iter().copied()).collect()), col(q.iter().map(|i| y[*i]).collect())); let (p, q) = (pick(&o[..m]), pick(&o[m..])); rec(vec![("Xtr", tv(p.0)), ("ytr", tv(p.1)), ("Xte", tv(q.0)), ("yte", tv(q.1))]) };
    // ---- teks
    "fmt" "fmt(x, desimal)  angka menjadi teks" => |a| st(format!("{:.*}", a.int(1, 0, 30)?, a.num(0)?));
    "text" "text(a, b, ...)  gabung nilai dengan spasi" => |a| st(a.a.iter().map(crate::aml::show).collect::<Vec<_>>().join(" "));
    } }
}
fn r2(y: &[f64], p: &[f64]) -> f64 { let m = mean(y); 1.0 - y.iter().zip(p).map(|(a, b)| (a - b).powi(2)).sum::<f64>() / y.iter().map(|a| (a - m).powi(2)).sum::<f64>() }
fn sys2(a: &A) -> Result<(M, M), String> { let (x, b) = (a.ten(0)?, a.ten(1)?); a.same(x.rows, x.cols, "A harus persegi")?; a.same(b.rows, x.rows, "baris A dan B")?; Ok((x, b)) }
fn krylov(x: &M, b: &M) -> M { let (n, m) = (x.rows, b.cols); let mut o = M::zeros(n, n * m); let mut z = b.clone(); for k in 0..n { for i in 0..n { for j in 0..m { o.data[i * n * m + k * m + j] = z.data[i * m + j]; } } z = la::mm(x, &z); } o }
/// Riccati aljabar diskret dengan penggandaan (SDA); konvergen kuadratik.
fn dare(a: &M, b: &M, q: &M, r: &M) -> Result<(M, M), String> {
    let (n, m) = (a.rows, b.cols);
    if a.cols != n || b.rows != n || q.rows != n || q.cols != n || r.rows != m || r.cols != m { return Err("ukuran A, B, Q, R tidak cocok".into()); }
    let bt = b.transpose();
    let (mut f, mut g, mut h) = (a.clone(), la::mm(b, &la::solve(r, &bt)?), q.clone());
    for _ in 0..100 {
        let w = la::eye(n).add(&la::mm(&g, &h));
        let (wf, wg) = (la::solve(&w, &f)?, la::solve(&w, &g)?);
        let hn = h.add(&la::mm(&la::mm(&f.transpose(), &h), &wf));
        let gn = g.add(&la::mm(&la::mm(&f, &wg), &f.transpose()));
        f = la::mm(&f, &wf);
        let e = la::fro(&hn.sub(&h));
        (g, h) = (gn, hn);
        if !e.is_finite() { break; }
        if e <= 1e-13 * la::fro(&h).max(1e-300) {
            let p = la::axpby(&h, 0.5, &h.transpose(), 0.5);
            let btp = la::mm(&bt, &p);
            return Ok((la::solve(&r.add(&la::mm(&btp, b)), &la::mm(&btp, a))?, p));
        }
    }
    Err("tidak konvergen; pastikan (A, B) dapat distabilkan".into())
}
fn tf2ss(num: &[f64], den: &[f64]) -> Result<(M, M, M, f64), String> {
    let d: Vec<f64> = den.iter().copied().skip_while(|v| *v == 0.0).collect();
    let k = num.iter().take_while(|v| **v == 0.0).count();
    let num = &num[k..];
    if d.len() < 2 { return Err("penyebut harus berorde minimal 1".into()); }
    if num.len() > d.len() { return Err("orde pembilang melebihi penyebut".into()); }
    let n = d.len() - 1;
    let mut b = vec![0.0; d.len() - num.len()]; b.extend(num); for v in &mut b { *v /= d[0]; }
    let c: Vec<f64> = d.iter().map(|v| v / d[0]).collect();
    let (mut x, mut u) = (M::zeros(n, n), M::zeros(n, 1));
    for j in 0..n { x.data[j] = -c[j + 1]; if j + 1 < n { x.data[(j + 1) * n + j] = 1.0; } }
    u.data[0] = 1.0;
    Ok((x, u, M::from_vec(1, n, (0..n).map(|j| b[j + 1] - c[j + 1] * b[0]).collect()), b[0]))
}
fn tf_at(n: &[f64], d: &[f64], w: f64) -> C {
    let p = |c: &[f64]| c.iter().fold(C(0.0, 0.0), |z: C, k| C(-z.1 * w + k, z.0 * w));
    let (a, b) = (p(n), p(d)); let q = b.0 * b.0 + b.1 * b.1;
    C((a.0 * b.0 + a.1 * b.1) / q, (a.1 * b.0 - a.0 * b.1) / q)
}
/// Fase dalam derajat tanpa lompatan 360.
fn unwrap(g: &[C]) -> Vec<f64> { let mut o: Vec<f64> = Vec::with_capacity(g.len()); for c in g { let mut p = c.1.atan2(c.0).to_degrees(); if let Some(q) = o.last() { p -= 360.0 * ((p - q) / 360.0).round(); } else if p > 0.0 && p > 179.999999 { p -= 360.0; } o.push(p); } o }
pub fn ce(x: &M, y: &M) -> f64 { x.data.chunks(x.cols).zip(y.data.chunks(x.cols)).map(|(r, y)| { let m = r.iter().cloned().fold(f64::NEG_INFINITY, f64::max); let z = m + r.iter().map(|v| (v - m).exp()).sum::<f64>().ln(); -r.iter().zip(y).map(|(v, t)| t * (v - z)).sum::<f64>() }).sum::<f64>() / x.rows as f64 }

#[cfg(test)]
mod tests {
    use crate::bytecode::{BytecodeCompiler, BytecodeVM};
    fn run(c: &str) -> Result<String, String> { let p = BytecodeCompiler::compile(c)?; let mut v = BytecodeVM::new(); v.run(&p)?; Ok(v.output_log.join("\n")) }
    fn num(c: &str) -> f64 { run(&format!("print({})", c)).unwrap_or_else(|e| panic!("{}: {}", c, e)).parse().unwrap() }

    #[test]
    fn nilai_acuan() {
        for (c, x, t) in [
            ("evalf(diff(\"x^2*sin(x)\",\"x\"),[\"x\",1.3])", 2.6 * 1.3f64.sin() + 1.69 * 1.3f64.cos(), 1e-12),
            ("integrate(\"exp(-x^2)\",\"x\",-inf,inf)", std::f64::consts::PI.sqrt(), 1e-10),
            ("limit(\"sin(x)/x\",\"x\",0)", 1.0, 1e-9),
            ("det([1,2;3,4])", -2.0, 1e-12),
            ("ode45(\"-y\",\"y\",[1],0,1,2).y_end[0]", (-1f64).exp(), 1e-8),
            ("minimize(\"x^2+y^2\",[\"x\",\"y\"],[3,3],[\"x+y>=1\"]).f", 0.5, 1e-6),
            ("sum(zeros(2,3,4,5)+1)", 120.0, 0.0), ("get(reshape(linspace(0,23,24),2,3,4),1,2,3)", 23.0, 0.0), ("ndims(ones(1,2,1,2,1,2,1,2))", 8.0, 0.0),
            ("permute(reshape(linspace(0,23,24),2,3,4),2,0,1)[3,1,2]", 23.0, 0.0), ("sum_axis(reshape(linspace(0,23,24),2,3,4),1)[1,3]", 57.0, 0.0),
            ("take(reshape(linspace(0,23,24),2,3,4),0,1)[2,3]", 23.0, 0.0), ("(reshape(linspace(0,11,12),2,2,3) @ reshape(linspace(0,5,6),3,2))[1,1,0]", 64.0 + 0.0, 0.0),
            ("(reshape(linspace(0,23,24),2,3,4) * [1,10,100,1000][3])[0,0,1]", 1000.0, 0.0), ("max(sqrt(ones(2,2,2)*9)^2)", 9.0, 0.0),
            ("2^3^2 - -1", 513.0, 0.0), ("5*7%13/2", 4.5, 0.0), ("sum(ones(2,3)-zeros(2,3))", 6.0, 0.0), ("-2^2", -4.0, 0.0), ("1e-3+2", 2.001, 1e-15), ("!1 | 0", 0.0, 0.0), ("!(2 > 3) & 1 != 2", 1.0, 0.0),
        ] { let v = num(c); assert!((v - x).abs() <= t, "{} = {}, acuan {}", c, v, x); }
        assert!(run("print(integrate(\"1/x\",\"x\",-1,1))").is_err());
        assert!(run("let a=[1;2]\nprint(a[2])").unwrap_err().starts_with("Baris 2: "));
    }

    #[test]
    fn gradien_param_cocok_dengan_beda_hingga() {
        for e in ["sum(tanh(W)*W)", "mean((X@W+b)^2)", "cross_entropy(X@W+b,Y)", "sum(softmax(X@W)*Y)", "sum(exp(W)/(1.5+W^2))", "sum(sqrt(W^2+1)-sin(W))", "sum(transpose(W)@W)", "sum(softplus(W)-2/(W^2+1))", "mean(sigmoid(X@W-b))", "sum(log(W^2+1)*0.5)", "mse(relu(X@W),Y)", "sum(1-W)", "sum(abs(W)+erf(W)+atan(W))"] {
            let src = |d: &str| format!("let X=randn_seed(5,3,4)\nlet Y=onehot([0,1,1,0,1],2)\nlet W0=randn_seed(3,2,9)\nlet b0=[0.3,-0.2;0,0][0..1]\n{}\nlet W=param(W0)\nlet b=param(b0)\nlet L={}\n", d, e);
            let g: Vec<f64> = run(&(src("") + "backward(L)\nlet g=grad(W)\nlet h=grad(b)\nfor v in g\nprint(v)\nend\nfor v in h\nprint(v)\nend")).unwrap_or_else(|m| panic!("{}: {}", e, m)).lines().map(|l| l.parse().unwrap()).collect();
            for (k, g) in g.iter().enumerate() {
                let f = |h: f64| -> f64 { let t = if k < 6 { format!("W0[{}]+={:e}", k, h) } else { format!("b0[{}]+={:e}", k - 6, h) }; run(&(src(&t) + "print(item(L))")).unwrap().parse().unwrap() };
                let fd = (f(1e-5) - f(-1e-5)) / 2e-5;
                assert!((fd - g).abs() < 1e-7 * (1.0 + fd.abs()), "{} [{}]: {} vs {}", e, k, g, fd);
            }
        }
    }

    /// Program acak: hasil dan galat harus sama dengan dan tanpa percepatan.
    #[test]
    fn perulangan_cepat_setara_vm_biasa() {
        struct G(crate::special::Rng, usize);
        impl G {
            fn n(&mut self, k: usize) -> usize { (self.0.u() * k as f64) as usize }
            fn e(&mut self, d: usize) -> String {
                if d == 0 { return ["x", "y", "z", "i", "2", "0.5", "3", "A[i%4,1]", "B[i%6]", "w", "C[i%2,1,i%3]", "C[1,x,2]"][self.n(12)].into(); }
                let (a, b) = (self.e(d - 1), self.e(d - 1));
                match self.n(12) { 0 | 1 => format!("({a}+{b})"), 2 | 3 => format!("({a}-{b})"), 4 => format!("({a}*{b})"), 5 => format!("({a}/{b})"), 6 => format!("sin({a})"), 7 => format!("({a} < {b})"), 8 => format!("({a}<1 & {b}>0)"), 9 => format!("({a}>1 | {b}<0)"), 10 => format!("abs({a})%7"), _ => format!("(!{a})") }
            }
            fn s(&mut self, d: usize, o: &mut String) {
                for _ in 0..1 + self.n(4) {
                    let e = self.e(2);
                    let v = ["x", "y", "z"][self.n(3)];
                    match self.n(if d > 0 { 12 } else { 7 }) {
                        0..=2 => *o += &format!("{v} = {e}\n"), 3 => *o += &format!("{v} += {e}\n"),
                        4 => *o += &format!("A[i%4,{}] = {e}\n", self.n(3)), 5 => *o += &format!("B[{}] += {e}\n", if self.n(12) == 0 { "x" } else { "i%6" }), 6 => *o += &if self.n(2) == 0 { format!("let w = {e}\n") } else { format!("C[i%2,{},i%3] = {e}\n", if self.n(9) == 0 { "x" } else { "1" }) },
                        7 | 8 => { *o += &format!("if {e}\n"); self.s(d - 1, o); if self.n(2) == 0 { *o += &format!("orif {}\n", self.e(1)); self.s(d - 1, o); } *o += "else\n"; self.s(d - 1, o); *o += "end\n"; }
                        9 => { self.1 += 1; let q = self.1; *o += &format!("for j{q} in 0..{}\n", 1 + self.n(4)); self.s(d - 1, o); if self.n(2) == 0 { *o += &format!("if {e}\nstop\nend\n"); } *o += "end\n"; }
                        10 => *o += &format!("if {e}\nskip\nend\n"), _ => if self.n(8) == 0 { *o += "x = \"s\"\n" } else { *o += &format!("{v} -= 1\n") },
                    }
                }
            }
        }
        let mut g = G(crate::special::Rng(5), 0);
        let (mut fast, mut err) = (0, 0);
        for _ in 0..4000 {
            let mut b = String::new();
            g.s(2, &mut b);
            let src = format!("let x=1\nlet y=2\nlet z=-1\n{}let A=ones(4,3)\nlet C=ones(2,2,3)\nlet B=[1;2;3;4;5;6]\nfor i in 0..9\n{b}end\nprint(x,y,z)\nprint(A)\nprint(B)\nprint(C, sum(C))", if g.n(3) == 0 { "" } else { "let w=0\n" });
            let go = |f: bool| { let p = BytecodeCompiler::compile_with(&src, f)?; let q = p.instructions.iter().any(|o| matches!(o, crate::bytecode::OpCode::Loop { .. })); let mut v = BytecodeVM::new(); v.run(&p).map(|_| (v.output_log.join("\n"), q)) };
            let (p, q) = (go(true), go(false));
            match (&p, &q) { (Ok(a), Ok(b)) => { assert_eq!(a.0, b.0, "{src}"); fast += a.1 as usize; } (Err(a), Err(b)) => { assert_eq!(a, b, "{src}"); err += 1; } _ => panic!("{p:?} vs {q:?}\n{src}") }
        }
        assert!(fast > 1500 && err > 100, "cepat {fast}, galat {err}");
    }

    #[test]
    fn matmul_sama_bit_demi_bit() {
        use crate::tensor::{axpy_simd, Tensor};
        for (m, k, n) in [(1, 1, 1), (3, 5, 7), (17, 9, 23), (70, 66, 65)] {
            let (a, b) = (Tensor::randn(m, k, 3), Tensor::randn(k, n, 4));
            let mut o = vec![0.0; m * n];
            for i in 0..m { for q in 0..k { axpy_simd(&mut o[i * n..(i + 1) * n], &b.data[q * n..(q + 1) * n], a.data[i * k + q]); } }
            assert_eq!(a.matmul_cpu_single(&b).data.to_vec(), o);
            assert_eq!(a.matmul_cpu_parallel(&b).data.to_vec(), o);
        }
    }

    #[test]
    fn modbus_dan_waktu() {
        use std::io::{Read, Write};
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = l.local_addr().unwrap().port();
        std::thread::spawn(move || { let mut reg = [7u16, 300, 65535, 4]; for s in l.incoming() { let mut s = s.unwrap(); let mut q = [0u8; 12]; s.read_exact(&mut q).unwrap(); let ad = u16::from_be_bytes([q[8], q[9]]) as usize; let v = u16::from_be_bytes([q[10], q[11]]);
            let pdu = if ad >= 4 { vec![q[7] | 0x80, 2] } else if q[7] == 6 { reg[ad] = v; q[7..12].to_vec() } else { let mut o = vec![3, 2 * v as u8]; for r in &reg[ad..ad + v as usize] { o.extend(r.to_be_bytes()); } o };
            let mut o = vec![q[0], q[1], 0, 0, 0, pdu.len() as u8 + 1, q[6]]; o.extend(pdu); s.write_all(&o).unwrap(); } });
        assert_eq!(run(&format!("let a=modbus_write(\"127.0.0.1\",{p},1,3,1234)\nlet r=modbus_read(\"127.0.0.1\",{p},1,1,3)\nprint(r[0], r[1], r[2])", p = port)).unwrap(), "300 65535 1234");
        assert!(run(&format!("print(modbus_read(\"127.0.0.1\",{},1,9,1))", port)).unwrap_err().contains("alamat tidak sah"));
        let o = run("rt_start(5)\nlet t=clock_ms()\nfor k in 0..40\nlet d=rt_wait()\nend\nprint(clock_ms()-t)\nprint(rt_stats().cycles)").unwrap();
        let v: Vec<f64> = o.lines().map(|l| l.parse().unwrap()).collect();
        assert!((v[0] - 200.0).abs() < 20.0 && v[1] == 40.0, "{:?}", v);
    }
}
