use std::collections::{HashMap, HashSet};
use std::fs;
use std::sync::Arc;
use crate::autodiff::Tape;
use crate::aml::{self, dsl::Template, Model, Record};
use crate::oop::{
    finalize_class_layout, ClassDef, MethodDef, MethodKind, ObjectArena,
};
use crate::plugin::LibraryRegistry;
use crate::nd::{self, Nd};
use crate::symbolic::Fun;
use crate::tensor::{Shared, Tensor, train_mlp_xor};

#[derive(Debug, Clone)]
pub enum Value {
    Scalar(f64),
    Tensor(Tensor),
    Nd(Arc<Nd>), // array 3 dimensi atau lebih
    Var(usize),
    Str(String),
    List(Shared<Value>),
    Object(usize),    // Index into ObjectArena (Zero-GC!)
    ClassRef(usize),  // Index into BytecodeProgram::classes
    Model(Arc<Model>),   // Model optimasi AML AXIRO (blok `model ... end`)
    Record(Arc<Record>), // Hasil solve()
}

impl Value {
    fn is_truthy(&self) -> bool {
        match self {
            Value::Scalar(v) => *v != 0.0,
            Value::Tensor(t) => !t.data.is_empty(),
            Value::Nd(t) => !t.data.is_empty(),
            Value::Var(_) => true,
            Value::Str(s) => !s.is_empty(),
            Value::List(v) => !v.is_empty(),
            Value::Object(_) | Value::ClassRef(_) | Value::Model(_) | Value::Record(_) => true,
        }
    }
}

#[derive(Debug, Clone)]
pub enum OpCode {
    LoadConst(usize),
    LoadVar(usize),
    /// Pemakaian terakhir sebuah variabel: nilainya dipindahkan, bukan disalin, dan memorinya bebas
    TakeVar(usize),
    StoreVar(usize),
    Randn(usize, usize),
    MatMul,
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    Relu,
    Sigmoid,
    Param,
    Mse,
    Backward,
    Grad,
    Item,
    ZeroTape,
    Lt,
    Gt,
    Le,
    Ge,
    Eq,
    Neq,
    Jump(usize),
    JumpIfFalse(usize),
    Call { entry: usize, arity: usize, num_locals: usize },
    CallNative { name: String, arity: usize },
    Return,
    Print,
    Plot,
    Raise,
    TrainXor(usize, f64),
    // Lists & Iterators
    BuildList(usize),
    IterLen,
    IterGet,
    // Zero-GC OOP OpCodes
    NewObject { class_id: usize, arity: usize },
    CallDynamic { arity: usize }, // Calls a Value::ClassRef (for cls(...) inside @classmethod)
    GetAttr(String),
    SetAttr(String),
    CallMethod { name: String, arity: usize },
    CallSuper { name: String, arity: usize },
    Pop,
    // Mesin optimasi AML AXIRO
    BuildModel { tpl: Arc<Template>, slots: Vec<usize> },
    GridBegin,
    GridEnd,
    BuildDiagram { tpl: Arc<crate::control::diagram::Tpl>, slots: Vec<usize> },
    BuildSystem { tpl: Arc<crate::control::sys::Tpl>, slots: Vec<usize> },
    RidgeHead,
    /// Baca x[i] / x[i, j] langsung dari variabel, tanpa menyalin isinya
    GetIndex { slot: usize, n: usize },
    /// Tulis x[i] = v / x[i, j] = v di tempat
    SetIndex { slot: usize, n: usize },
    LenOf(usize),
    /// Irisan: `x[1, :, 2..5]`. Tanpa `slot`, wadahnya diambil dari tumpukan.
    Slice { slot: Option<usize>, sel: Vec<SelKind> },
    SetSlice { slot: usize, sel: Vec<SelKind> },
    /// Ukuran dimensi ke-k (dari n indeks) untuk kata `end`; `last` = dikurangi satu
    EndOf { slot: usize, k: usize, n: usize, last: bool, flat: bool },
    /// Deret instruksi angka murni yang dijalankan sekaligus; bila ada operan bukan angka,
    /// `first` dijalankan biasa dan instruksi asli sesudahnya dipakai.
    /// Blok `figure ... end`
    FigBegin,
    Fig { cmd: String, npos: usize, opts: Vec<String> },
    FigEnd,
    SceneEnd,
    /// Perulangan angka murni pada register f64 (fastloop.rs)
    Loop { first: Box<OpCode>, region: Arc<crate::fastloop::Region> },
    Fused { first: Box<OpCode>, code: Vec<Fx>, end: FEnd, next: usize, free: Vec<usize> },
    /// Ekspresi angka atau larik yang hasilnya ditaruh di tumpukan
    Calc { first: Box<OpCode>, code: Vec<Fx>, next: usize, free: Vec<usize> },
    /// sum, mean, min, max dari ekspresi larik tanpa larik antara
    Reduce { first: Box<OpCode>, code: Vec<Fx>, kind: u8, next: usize, free: Vec<usize> },
}

/// Bentuk pemilih pada satu dimensi dan banyaknya nilai yang ditaruh di tumpukan.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SelKind { Item, All, Range, From, To }
impl SelKind { fn arity(self) -> usize { match self { SelKind::All => 0, SelKind::Range => 2, _ => 1 } } }
#[derive(Debug, Clone, Copy)]
pub enum Fx { K(f64), L(usize), Ix(usize, usize), Add, Sub, Mul, Div, Mod, Pow, Lt, Gt, Le, Ge, Eq, Neq, Sqrt, F(Fun),
    // gabungan dua atau tiga langkah
    LL(u8, usize, usize), LK(u8, usize, f64), SL(u8, usize), SK(u8, f64), LIx(usize, usize) }
#[derive(Debug, Clone, Copy)]
pub enum FEnd { Store(usize), JumpIfFalse(usize), Set(usize, usize) }

pub(crate) fn at(rows: usize, cols: usize, len: usize, ix: &[f64]) -> Option<usize> {
    if ix.len() > 2 || ix.iter().any(|v| !(*v >= 0.0 && v.fract() == 0.0)) { return None; }
    let k = if ix.len() == 2 { if ix[0] as usize >= rows || ix[1] as usize >= cols { return None; } ix[0] as usize * cols + ix[1] as usize } else { ix[0] as usize };
    (k < len).then_some(k)
}
fn ix_text(ix: &[f64]) -> String { ix.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(", ") }
fn index_value(v: &Value, ix: &[f64]) -> Result<Value, String> {
    match v {
        Value::Tensor(t) => at(t.rows, t.cols, t.data.len(), ix).map(|k| Value::Scalar(t.data[k])).ok_or_else(|| format!("indeks [{}] di luar ukuran {}x{} (indeks mulai dari 0)", ix_text(ix), t.rows, t.cols)),
        Value::Nd(t) => t.at(ix).map(|k| Value::Scalar(t.data[k])).ok_or_else(|| format!("indeks [{}] tidak sah untuk array {:?} (satu indeks per dimensi, mulai dari 0)", ix_text(ix), t.dims)),
        Value::List(l) if ix.len() == 1 => at(l.len(), 1, l.len(), ix).map(|k| l[k].clone()).ok_or_else(|| format!("indeks [{}] di luar daftar berisi {} (indeks mulai dari 0)", ix_text(ix), l.len())),
        _ => Err("hanya tensor dan daftar yang dapat diindeks dengan [...]".into()),
    }
}
fn set_value(v: &mut Value, ix: &[f64], x: Value) -> Result<(), String> {
    if let Value::Scalar(x) = x {
        let hit = match v {
            Value::Tensor(t) => at(t.rows, t.cols, t.data.len(), ix).map(|k| t.data[k] = x),
            Value::Nd(t) => t.at(ix).map(|k| Arc::make_mut(t).data[k] = x),
            _ => None,
        };
        if hit.is_some() { return Ok(()); }
        if matches!(v, Value::Tensor(_) | Value::Nd(_)) || matches!(v, Value::List(l) if l.is_empty() && ix.len() > 1) { return grow_set(v, ix, x); }
    }
    match v {
        Value::List(l) if ix.len() == 1 && ix[0] >= 0.0 && ix[0].fract() == 0.0 && ix[0] < 9e15 => {
            let k = ix[0] as usize;
            if k >= l.len() { let more = k + 1 - l.len(); l.try_reserve(more).map_err(|_| "memori tidak cukup untuk memperpanjang daftar".to_string())?; l.resize(k + 1, Value::Scalar(0.0)); }
            l[k] = x;
            Ok(())
        }
        _ => Err("x[i] = v butuh x berupa array atau matriks (v angka), atau daftar".into()),
    }
}
/// Tafsirkan nilai pemilih terhadap ukuran `d`. `top` = batas atas untuk `a..` dan `:`.
fn selectors(kinds: &[SelKind], vals: &[Value], d: &[usize]) -> Result<Vec<nd::Sel>, String> {
    let int = |v: &Value| match v { Value::Scalar(x) if *x >= 0.0 && x.fract() == 0.0 && *x < 9e15 => Ok(*x as usize), Value::Scalar(x) => Err(format!("indeks {} harus bilangan bulat >= 0", x)), _ => Err("indeks harus angka, rentang a..b, ':' atau daftar angka".to_string()) };
    let range = |a: usize, b: usize| if a <= b { Ok(nd::Sel::Range(a, b)) } else { Err(format!("rentang {}..{} terbalik", a, b)) };
    let mut k = 0;
    kinds.iter().zip(d).map(|(s, d)| {
        let v = &vals[k..k + s.arity()];
        k += s.arity();
        match s {
            SelKind::All => Ok(nd::Sel::Range(0, *d)),
            SelKind::Range => range(int(&v[0])?, int(&v[1])?),
            SelKind::From => range(int(&v[0])?, *d),
            SelKind::To => range(0, int(&v[0])?),
            SelKind::Item => match &v[0] {
                Value::List(l) => Ok(nd::Sel::List(l.iter().map(int).collect::<Result<_, _>>()?)),
                Value::Tensor(t) => Ok(nd::Sel::List(t.data.iter().map(|x| int(&Value::Scalar(*x))).collect::<Result<_, _>>()?)),
                x => Ok(nd::Sel::One(int(x)?)),
            },
        }
    }).collect()
}
fn slice_value(v: &Value, kinds: &[SelKind], vals: &[Value]) -> Result<Value, String> {
    if let ([SelKind::Item], [Value::Scalar(i)]) = (kinds, vals) { return index_value(v, &[*i]); }
    let (dims, data): (Vec<usize>, &[f64]) = match v {
        Value::Tensor(t) => (vec![t.rows, t.cols], &t.data),
        Value::Nd(t) => (t.dims.clone(), &t.data),
        Value::List(l) if kinds.len() == 1 => {
            let s = selectors(kinds, vals, &[l.len()])?.remove(0);
            let ix: Vec<usize> = match s { nd::Sel::One(a) => vec![a], nd::Sel::Range(a, b) => (a..b).collect(), nd::Sel::List(q) => q };
            return ix.into_iter().map(|i| l.get(i).cloned().ok_or_else(|| format!("indeks [{}] di luar daftar berisi {} (indeks mulai dari 0)", i, l.len()))).collect::<Result<Vec<_>, _>>().map(|v| Value::List(v.into()));
        }
        _ => return Err("irisan hanya untuk array, matriks, dan daftar".into()),
    };
    // x[:] = semua elemen sebagai satu kolom
    if kinds == [SelKind::All] { return Ok(Value::Tensor(Tensor::from_vec(data.len(), 1, data.to_vec()))); }
    let d = nd::frame(&dims, kinds.len())?;
    let sel = selectors(kinds, vals, &d)?;
    let r = nd::slice(&dims, data, &sel)?;
    if sel.iter().all(|s| matches!(s, nd::Sel::One(_))) && r.data.len() == 1 { return Ok(Value::Scalar(r.data[0])); }
    Ok(r.value())
}
fn set_slice(v: &mut Value, kinds: &[SelKind], vals: &[Value], x: &Value) -> Result<(), String> {
    if let ([SelKind::Item], [Value::Scalar(i)], Value::Scalar(_)) = (kinds, vals, x) { return set_value(v, &[*i], x.clone()); }
    let y = match x {
        Value::List(l) => l.iter().map(|v| if let Value::Scalar(q) = v { Ok(*q) } else { Err("isi irisan harus angka".to_string()) }).collect::<Result<Vec<_>, _>>()?,
        x => Nd::of(x).ok_or("isi irisan harus angka atau array")?.data.into(),
    };
    with_array(v, kinds.len(), |dims, data| {
        if kinds == [SelKind::All] {
            if y.len() != 1 && y.len() != data.len() { return Err(format!("isi harus 1 atau {} elemen, diberi {}", data.len(), y.len())); }
            for (k, q) in data.iter_mut().enumerate() { *q = y[if y.len() == 1 { 0 } else { k }]; }
            return Ok(());
        }
        let d = nd::frame(dims, kinds.len())?;
        nd::assign(dims, data, &selectors(kinds, vals, &d)?, &y)
    })
}
/// Ubah array di tempat; bentuknya boleh berganti (matriks <-> array N-dimensi). Isi lama selamat bila gagal.
fn with_array(v: &mut Value, n: usize, f: impl FnOnce(&mut Vec<usize>, &mut Vec<f64>) -> Result<(), String>) -> Result<(), String> {
    if matches!(v, Value::List(l) if l.is_empty()) { *v = Value::Tensor(Tensor::from_vec(if n == 1 { 1 } else { 0 }, 0, vec![])); }
    let (mut dims, mut data) = match v {
        Value::Tensor(t) => (vec![t.rows, t.cols], t.data.take()),
        Value::Nd(t) => { let t = Arc::make_mut(t); (t.dims.clone(), t.data.take()) }
        _ => return Err("x[...] = v butuh x berupa array, matriks, atau daftar".into()),
    };
    let r = f(&mut dims, &mut data);
    match v {
        Value::Tensor(t) if dims.len() == 2 => { t.rows = dims[0]; t.cols = dims[1]; t.data = data.into(); }
        Value::Nd(t) if dims.len() > 2 => { let t = Arc::make_mut(t); t.dims = dims; t.data = data.into(); }
        _ => *v = Nd { dims, data: data.into() }.value(),
    }
    r
}
/// Penulisan satu elemen di luar ukuran: array membesar, elemen baru bernilai nol.
fn grow_set(v: &mut Value, ix: &[f64], x: f64) -> Result<(), String> {
    if ix.iter().any(|i| !(*i >= 0.0 && i.fract() == 0.0 && *i < 9e15)) { return Err(format!("indeks [{}] harus bilangan bulat >= 0", ix_text(ix))); }
    with_array(v, ix.len(), |dims, data| {
        if ix.len() == 1 {
            let i = ix[0] as usize;
            if i < data.len() { data[i] = x; return Ok(()); }
            // Satu indeks hanya dapat memperpanjang vektor
            if dims.len() != 2 || (dims[0] != 1 && dims[1] != 1) { return Err(format!("indeks [{}] di luar {} elemen; untuk memperbesar array {:?} pakai satu indeks per dimensi", i, data.len(), dims)); }
            let need = if dims[1] == 1 && dims[0] != 1 { [i + 1, 1] } else { [1, i + 1] };
            nd::grow(dims, data, &need)?;
            data[i] = x;
            return Ok(());
        }
        let sel: Vec<nd::Sel> = ix.iter().map(|i| nd::Sel::One(*i as usize)).collect();
        nd::assign(dims, data, &sel, &[x])
    })
}
/// get(x, i [, j]) dan set_at(x, i [, j], v) untuk wadah yang bukan variabel biasa.
fn native_index(name: &str, args: &[Value]) -> Option<Result<Value, String>> {
    let num = |a: &[Value]| a.iter().map(|v| if let Value::Scalar(x) = v { Ok(*x) } else { Err("indeks harus angka".to_string()) }).collect::<Result<Vec<f64>, _>>();
    match (name, args) {
        ("get", [v @ (Value::List(_) | Value::Tensor(_) | Value::Nd(_)), ix @ ..]) if !ix.is_empty() => Some(num(ix).and_then(|i| index_value(v, &i))),
        ("set_at", [v, ix @ .., x]) if !ix.is_empty() => Some(num(ix).and_then(|i| { let mut v = v.clone(); set_value(&mut v, &i, x.clone())?; Ok(v) })),
        _ => None,
    }
}
#[inline(always)]
pub(crate) fn bin(k: u8, a: f64, b: f64) -> f64 {
    match k { 0 => a + b, 1 => a - b, 2 => a * b, 3 => a / b, 4 => (a < b) as u8 as f64, 5 => (a > b) as u8 as f64, 6 => (a <= b) as u8 as f64, _ => (a >= b) as u8 as f64 }
}
fn pack(code: Vec<Fx>) -> Vec<Fx> {
    let mut o: Vec<Fx> = Vec::with_capacity(code.len());
    for c in code {
        let k = match c { Fx::Add => 0, Fx::Sub => 1, Fx::Mul => 2, Fx::Div => 3, Fx::Lt => 4, Fx::Gt => 5, Fx::Le => 6, Fx::Ge => 7, Fx::Ix(v, 1) => { if let Some(Fx::L(i)) = o.last() { let i = *i; o.pop(); o.push(Fx::LIx(v, i)); } else { o.push(c); } continue; } _ => { o.push(c); continue; } };
        let n = o.len();
        let f = match (n.checked_sub(2).map(|i| o[i]), o[n - 1]) {
            (Some(Fx::L(a)), Fx::L(b)) => { o.truncate(n - 2); Fx::LL(k, a, b) }
            (Some(Fx::L(a)), Fx::K(b)) => { o.truncate(n - 2); Fx::LK(k, a, b) }
            (_, Fx::L(b)) => { o.pop(); Fx::SL(k, b) }
            (_, Fx::K(b)) => { o.pop(); Fx::SK(k, b) }
            _ => c,
        };
        o.push(f);
    }
    o
}
#[inline(always)]
fn run_fx(code: &[Fx], l: &[Option<Value>], s: &mut [f64; 16]) -> Option<()> {
    let mut p = 0usize;
    macro_rules! loc { ($i:expr) => { match l.get($i) { Some(Some(Value::Scalar(v))) => *v, _ => return None } } }
    macro_rules! bin { (|$a:ident, $b:ident| $e:expr) => {{ p -= 1; let ($a, $b) = (s[(p - 1) & 15], s[p & 15]); s[(p - 1) & 15] = $e; }} }
    for c in code {
        match *c {
            Fx::K(v) => { s[p & 15] = v; p += 1; }
            Fx::L(i) => match l.get(i) { Some(Some(Value::Scalar(v))) => { s[p & 15] = *v; p += 1; } _ => return None },
            Fx::Ix(i, n) => { let Some(Some(Value::Tensor(t))) = l.get(i) else { return None }; p -= n; s[p & 15] = t.data[at(t.rows, t.cols, t.data.len(), &s[p..p + n])?]; p += 1; }
            Fx::Add => bin!(|a, b| a + b), Fx::Sub => bin!(|a, b| a - b), Fx::Mul => bin!(|a, b| a * b), Fx::Div => bin!(|a, b| a / b), Fx::Mod => bin!(|a, b| a % b),
            Fx::Pow => bin!(|a, b| if b == 2.0 { a * a } else { a.powf(b) }),
            Fx::Lt => bin!(|a, b| (a < b) as u8 as f64), Fx::Gt => bin!(|a, b| (a > b) as u8 as f64), Fx::Le => bin!(|a, b| (a <= b) as u8 as f64), Fx::Ge => bin!(|a, b| (a >= b) as u8 as f64),
            Fx::Eq => bin!(|a, b| ((a - b).abs() < 1e-12) as u8 as f64), Fx::Neq => bin!(|a, b| ((a - b).abs() >= 1e-12) as u8 as f64),
            Fx::LL(k, a, b) => { s[p & 15] = bin(k, loc!(a), loc!(b)); p += 1; }
            Fx::LK(k, a, b) => { s[p & 15] = bin(k, loc!(a), b); p += 1; }
            Fx::SL(k, b) => s[(p - 1) & 15] = bin(k, s[(p - 1) & 15], loc!(b)),
            Fx::SK(k, b) => s[(p - 1) & 15] = bin(k, s[(p - 1) & 15], b),
            Fx::LIx(v, i) => { let i = loc!(i); let Some(Some(Value::Tensor(t))) = l.get(v) else { return None }; if !(i >= 0.0 && i.fract() == 0.0) { return None; } s[p & 15] = *t.data.get(i as usize)?; p += 1; }
            Fx::Sqrt => s[(p - 1) & 15] = s[(p - 1) & 15].sqrt(),
            Fx::F(g) => s[(p - 1) & 15] = g.eval(s[(p - 1) & 15]),
        }
    }
    Some(())
}
/// Gabungkan deret instruksi angka menjadi `Fused`, `Calc`, atau `Reduce`.
fn fuse(ins: &mut [OpCode], consts: &[Value]) {
    let mut i = 0;
    'scan: while i < ins.len() {
        let (mut code, mut dep, mut k, mut ops, mut free) = (vec![], 0usize, i, 0, vec![]);
        // Bagian terpanjang yang sudah menjadi satu nilai: (instruksi berikutnya, panjang kode, variabel yang bebas)
        let mut best = None;
        while k < ins.len() {
            let (fx, pop) = match &ins[k] {
                OpCode::LoadConst(c) => match &consts[*c] { Value::Scalar(x) => (Fx::K(*x), 0), _ => break },
                OpCode::LoadVar(v) => (Fx::L(*v), 0),
                OpCode::TakeVar(v) => { free.push(*v); (Fx::L(*v), 0) }
                OpCode::GetIndex { slot, n } if *n <= 2 => (Fx::Ix(*slot, *n), *n),
                OpCode::Add => (Fx::Add, 2), OpCode::Sub => (Fx::Sub, 2), OpCode::Mul => (Fx::Mul, 2), OpCode::Div => (Fx::Div, 2), OpCode::Mod => (Fx::Mod, 2),
                OpCode::Lt => (Fx::Lt, 2), OpCode::Gt => (Fx::Gt, 2), OpCode::Le => (Fx::Le, 2), OpCode::Ge => (Fx::Ge, 2), OpCode::Eq => (Fx::Eq, 2), OpCode::Neq => (Fx::Neq, 2),
                OpCode::CallNative { name, arity } => match (name.as_str(), *arity) {
                    ("pow", 2) => (Fx::Pow, 2), ("sqrt", 1) => (Fx::Sqrt, 1), ("sin", 1) => (Fx::F(Fun::Sin), 1), ("cos", 1) => (Fx::F(Fun::Cos), 1), ("tan", 1) => (Fx::F(Fun::Tan), 1),
                    ("exp", 1) => (Fx::F(Fun::Exp), 1), ("log", 1) => (Fx::F(Fun::Log), 1), ("abs", 1) => (Fx::F(Fun::Abs), 1), ("tanh", 1) => (Fx::F(Fun::Tanh), 1),
                    ("sum" | "mean" | "min" | "max", 1) if dep == 1 && ops > 0 => {
                        let kind = match name.as_str() { "sum" => 0, "mean" => 1, "min" => 2, _ => 3 };
                        ins[i] = OpCode::Reduce { first: Box::new(ins[i].clone()), code: pack(code), kind, next: k + 1, free };
                        i = k + 1;
                        continue 'scan;
                    }
                    _ => break,
                },
                op @ (OpCode::StoreVar(_) | OpCode::JumpIfFalse(_) | OpCode::SetIndex { .. }) => {
                    let (end, need) = match op { OpCode::StoreVar(v) => (FEnd::Store(*v), 1), OpCode::JumpIfFalse(t) => (FEnd::JumpIfFalse(*t), 1), OpCode::SetIndex { slot, n } => (FEnd::Set(*slot, *n), n + 1), _ => unreachable!() };
                    if dep != need || need > 3 || code.is_empty() { break; }
                    let next = match ins.get(k + 1) { Some(OpCode::Jump(t)) if !matches!(end, FEnd::JumpIfFalse(_)) => *t, _ => k + 1 };
                    ins[i] = OpCode::Fused { first: Box::new(ins[i].clone()), code: pack(code), end, next, free };
                    i = k + 1;
                    continue 'scan;
                }
                _ => break,
            };
            if dep < pop { break; }
            dep = dep - pop + 1;
            if dep > 16 { break; }
            ops += (pop > 0) as usize;
            code.push(fx);
            k += 1;
            if dep == 1 && ops > 1 { best = Some((k, code.len(), free.len())); }
        }
        if let Some((next, n, f)) = best {
            code.truncate(n); free.truncate(f);
            ins[i] = OpCode::Calc { first: Box::new(ins[i].clone()), code: pack(code), next, free };
            i = next;
            continue;
        }
        i += 1;
    }
}
/// Slot yang disebut sebuah instruksi.
fn slots_of(op: &OpCode) -> Vec<usize> {
    match op {
        OpCode::LoadVar(s) | OpCode::TakeVar(s) | OpCode::StoreVar(s) | OpCode::LenOf(s) | OpCode::GetIndex { slot: s, .. } | OpCode::SetIndex { slot: s, .. } | OpCode::SetSlice { slot: s, .. } | OpCode::EndOf { slot: s, .. } => vec![*s],
        OpCode::Slice { slot, .. } => slot.iter().copied().collect(),
        OpCode::BuildModel { slots, .. } => slots.clone(),
        _ => vec![],
    }
}
/// Ubah pembacaan terakhir tiap variabel menjadi pemindahan. `bodies` berisi (awal, akhir) tiap fungsi;
/// di dalam perulangan tidak ada pembacaan yang pasti terakhir, jadi bagian itu dibiarkan.
fn last_use(ins: &mut [OpCode], bodies: &[(usize, usize)]) {
    let mut frame = vec![0usize; ins.len()];
    let mut order: Vec<usize> = (0..bodies.len()).collect();
    order.sort_by_key(|k| std::cmp::Reverse(bodies[*k].1 - bodies[*k].0));
    for k in order { for f in &mut frame[bodies[k].0..bodies[k].1] { *f = k + 1; } }
    let mut depth = vec![0i32; ins.len() + 1];
    for (b, op) in ins.iter().enumerate() { if let OpCode::Jump(h) = op { if *h <= b { depth[*h] += 1; depth[b + 1] -= 1; } } }
    let mut d = 0;
    let looped: Vec<bool> = (0..ins.len()).map(|i| { d += depth[i]; d > 0 }).collect();
    let mut seen: HashSet<(usize, usize)> = HashSet::new();
    for i in (0..ins.len()).rev() {
        for s in slots_of(&ins[i]) {
            if seen.insert((frame[i], s)) && !looped[i] { if let OpCode::LoadVar(s) = ins[i] { ins[i] = OpCode::TakeVar(s); } }
        }
    }
}

#[derive(Debug)]
pub struct BytecodeProgram {
    pub instructions: Vec<OpCode>,
    pub constants: Vec<Value>,
    pub classes: Vec<ClassDef>,
    pub num_locals: usize,
    /// Asal tiap instruksi untuk pesan galat
    pub lines: Vec<u32>,
    pub origin: Vec<String>,
    /// Kemungkinan salah ketik: ditampilkan sebelum keluaran program
    pub warnings: Vec<String>,
    /// Fungsi pengguna: (awal, jumlah argumen, jumlah lokal), untuk pemanggilan balik
    pub entries: HashMap<String, (usize, usize, usize)>,
}

impl BytecodeProgram {
    pub fn disassemble(&self) -> String {
        let mut out = String::from("=== AXIRO v1.0 Bytecode Disassembly (Zero-GC OOP + AXIRO Engine) ===\n");
        if !self.classes.is_empty() {
            out.push_str("Classes:\n");
            for c in &self.classes {
                let mro_names: Vec<&str> = c.mro.iter().map(|&id| self.classes[id].name.as_str()).collect();
                out.push_str(&format!(
                    "  [{}] {}{} | MRO: {:?} | Fields: {} | Methods: {}\n",
                    c.id,
                    if c.is_abstract { "abstract " } else { "" },
                    c.name,
                    mro_names,
                    c.field_slots.len(),
                    c.methods.len()
                ));
            }
            out.push('\n');
        }
        for (idx, op) in self.instructions.iter().enumerate() {
            let mut op = op;
            while let OpCode::Fused { first, .. } | OpCode::Loop { first, .. } | OpCode::Calc { first, .. } | OpCode::Reduce { first, .. } = op {
                out.push_str(&format!("{:04}  -- {} --\n", idx, if matches!(op, OpCode::Loop { .. }) { "perulangan cepat" } else { "blok angka cepat" }));
                op = first;
            }
            match op {
                OpCode::BuildModel { tpl, .. } => out.push_str(&format!(
                    "{:04}  BuildModel {{ name: {:?}, levels: {}, captures: {:?} }}\n", idx, tpl.name, tpl.levels.len(), tpl.captures)),
                _ => out.push_str(&format!("{:04}  {:?}\n", idx, op)),
            }
        }
        out
    }
}

fn split_top_level_args(s: &str) -> Vec<&str> {
    let mut args = Vec::new();
    let mut depth_paren = 0usize;
    let mut depth_brack = 0usize;
    let mut in_str = false;
    let mut start = 0usize;

    for (i, ch) in s.char_indices() {
        match ch {
            '"' => in_str = !in_str,
            '(' if !in_str => depth_paren += 1,
            ')' if !in_str => depth_paren = depth_paren.saturating_sub(1),
            '[' if !in_str => depth_brack += 1,
            ']' if !in_str => depth_brack = depth_brack.saturating_sub(1),
            ',' if !in_str && depth_paren == 0 && depth_brack == 0 => {
                args.push(s[start..i].trim());
                start = i + 1;
            }
            _ => {}
        }
    }
    let tail = s[start..].trim();
    if !tail.is_empty() { args.push(tail); }
    args
}

fn split_top_level_first<'a>(s: &'a str, op: &str) -> Option<(&'a str, &'a str)> {
    let mut depth_paren = 0usize;
    let mut depth_brack = 0usize;
    let mut in_str = false;
    let bytes = s.as_bytes();
    let op_bytes = op.as_bytes();
    if bytes.len() < op_bytes.len() { return None; }

    let mut i = 0;
    while i <= bytes.len() - op_bytes.len() {
        let c = bytes[i] as char;
        if c == '"' { in_str = !in_str; i += 1; continue; }
        if !in_str {
            if c == '(' { depth_paren += 1; }
            else if c == ')' { depth_paren = depth_paren.saturating_sub(1); }
            else if c == '[' { depth_brack += 1; }
            else if c == ']' { depth_brack = depth_brack.saturating_sub(1); }
            else if depth_paren == 0 && depth_brack == 0 && &bytes[i..i + op_bytes.len()] == op_bytes {
                return Some((s[..i].trim(), s[i + op_bytes.len()..].trim()));
            }
        }
        i += 1;
    }
    None
}

fn split_top_level_last<'a>(s: &'a str, op: &str) -> Option<(&'a str, &'a str)> {
    let mut depth_paren = 0usize;
    let mut depth_brack = 0usize;
    let mut in_str = false;
    let bytes = s.as_bytes();
    let op_bytes = op.as_bytes();
    if bytes.len() < op_bytes.len() { return None; }

    let mut found = None;
    let mut i = 0;
    while i <= bytes.len() - op_bytes.len() {
        let c = bytes[i] as char;
        if c == '"' { in_str = !in_str; i += 1; continue; }
        if !in_str {
            if c == '(' { depth_paren += 1; }
            else if c == ')' { depth_paren = depth_paren.saturating_sub(1); }
            else if c == '[' { depth_brack += 1; }
            else if c == ']' { depth_brack = depth_brack.saturating_sub(1); }
            else if depth_paren == 0 && depth_brack == 0 && &bytes[i..i + op_bytes.len()] == op_bytes {
                found = Some(i);
            }
        }
        i += 1;
    }
    found.map(|idx| (s[..idx].trim(), s[idx + op_bytes.len()..].trim()))
}

/// Operator biner terakhir di level teratas; spasi di sekitarnya tidak wajib.
fn split_binary_last(s: &str, op: u8) -> Option<(&str, &str)> {
    let b = s.as_bytes();
    let (mut d, mut in_str, mut found) = (0i32, false, None);
    for i in 0..b.len() {
        match b[i] {
            b'"' => in_str = !in_str,
            _ if in_str => {}
            b'(' | b'[' => d += 1,
            b')' | b']' => d -= 1,
            c if c == op && d == 0 => {
                if op == b'*' && (b.get(i + 1) == Some(&b'*') || (i > 0 && b[i - 1] == b'*')) { continue; }
                let Some(&p) = b[..i].iter().rev().find(|c| !c.is_ascii_whitespace()) else { continue };
                if !(p.is_ascii_alphanumeric() || p >= 128 || matches!(p, b'_' | b')' | b']' | b'"' | b'.')) { continue; }
                if matches!(op, b'+' | b'-') && matches!(b[i - 1], b'e' | b'E') && b.get(i + 1).map_or(false, |c| c.is_ascii_digit()) {
                    // 1e-5 adalah satu angka, rate-5 adalah pengurangan
                    let st = b[..i].iter().rposition(|c| !(c.is_ascii_alphanumeric() || matches!(c, b'_' | b'.'))).map_or(0, |k| k + 1);
                    if s[st..i - 1].parse::<f64>().is_ok() { continue; }
                }
                found = Some(i);
            }
            _ => {}
        }
    }
    found.map(|i| (s[..i].trim(), s[i + 1..].trim()))
}
/// `basis[isi]` bila ekspresi berakhir dengan pengindeksan.
fn split_index(s: &str) -> Option<(&str, &str)> {
    if !s.ends_with(']') { return None; }
    let (mut d, mut in_str, mut open, b) = (0i32, false, 0, s.as_bytes());
    for i in 0..b.len() {
        match b[i] { b'"' => in_str = !in_str, _ if in_str => {} b'(' | b'[' => { if d == 0 && b[i] == b'[' { open = i; } d += 1; } b')' | b']' => d -= 1, _ => {} }
    }
    (d == 0 && open > 0).then(|| (s[..open].trim(), s[open + 1..s.len() - 1].trim()))
}

/// Mencari titik `.` terakhir di level teratas yang bukan bagian dari angka float (misal 3.14)
fn find_top_level_last_dot(s: &str) -> Option<usize> {
    let mut depth_paren = 0usize;
    let mut depth_brack = 0usize;
    let mut in_str = false;
    let bytes = s.as_bytes();
    let mut found = None;

    for i in 0..bytes.len() {
        let c = bytes[i] as char;
        if c == '"' { in_str = !in_str; continue; }
        if !in_str {
            if c == '(' { depth_paren += 1; }
            else if c == ')' { depth_paren = depth_paren.saturating_sub(1); }
            else if c == '[' { depth_brack += 1; }
            else if c == ']' { depth_brack = depth_brack.saturating_sub(1); }
            else if c == '.' && depth_paren == 0 && depth_brack == 0 {
                // Pastikan bukan float literal seperti `1.5` atau range `0..10`
                let prev_is_dot = i > 0 && bytes[i - 1] == b'.';
                let next_is_dot = i + 1 < bytes.len() && bytes[i + 1] == b'.';
                let next_is_ident = i + 1 < bytes.len() && ((bytes[i + 1] as char).is_ascii_alphabetic() || bytes[i + 1] == b'_');
                if !prev_is_dot && !next_is_dot && next_is_ident {
                    found = Some(i);
                }
            }
        }
    }
    found
}

fn strip_comment(raw: &str) -> &str {
    let mut in_str = false;
    let bytes = raw.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'"' { in_str = !in_str; }
        else if !in_str && i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            return &raw[..i];
        }
        i += 1;
    }
    raw
}

fn is_wrapped_in_parens(expr: &str) -> bool {
    if !(expr.starts_with('(') && expr.ends_with(')')) { return false; }
    let mut depth = 0usize;
    let mut in_str = false;
    for (i, ch) in expr.char_indices() {
        if ch == '"' { in_str = !in_str; }
        else if !in_str {
            if ch == '(' { depth += 1; }
            else if ch == ')' {
                depth = depth.saturating_sub(1);
                if depth == 0 && i < expr.len() - 1 { return false; }
            }
        }
    }
    depth == 0
}

/// Modul lama tetap terbaca: `x.ax` dan `x.axr`, juga folder `axion_packages` dan `axiro_packages`, saling menggantikan.
fn read_module(path: &str) -> std::io::Result<String> {
    let safe = crate::guard::path(path).map_err(std::io::Error::other)?;
    let e = match fs::read_to_string(safe) { Err(e) if e.kind() == std::io::ErrorKind::NotFound => e, r => return r };
    if crate::guard::on() { return Err(e); }
    let ext = if let Some(p) = path.strip_suffix(".axr") { format!("{p}.ax") } else if let Some(p) = path.strip_suffix(".ax") { format!("{p}.axr") } else { return Err(e) };
    for d in [path.to_string(), ext] { for q in [d.clone(), d.replace("axion_packages/", "axiro_packages/"), d.replace("axiro_packages/", "axion_packages/")] { if let Ok(s) = fs::read_to_string(&q) { return Ok(s); } } }
    Err(e)
}

fn preprocess_imports(source: &str, file: &str, visited: &mut HashSet<String>, out: &mut Vec<(String, String)>) -> Result<(), String> {
    let source = &crate::front::core(source);
    for (i, raw_line) in source.lines().enumerate() {
        let here = if file.is_empty() { format!("Baris {}", i + 1) } else { format!("{} baris {}", file, i + 1) };
        let trimmed = strip_comment(raw_line).trim();
        if let Some(rest) = trimmed.strip_prefix("import ") {
            let path = rest.trim().trim_matches('"');
            if visited.insert(path.to_string()) {
                let imported = read_module(path)
                    .map_err(|e| format!("Gagal import modul '{}': {}", path, e))?;
                preprocess_imports(&imported, path, visited, out)?;
            }
        } else {
            out.push((here, raw_line.to_string()));
        }
    }
    Ok(())
}

/// Daftar atau rumus yang kurungnya belum ditutup boleh dilanjutkan ke baris berikutnya. Baris lanjutan
/// dikosongkan, jadi nomor baris pada pesan galat tidak bergeser.
fn join_open(src: &mut [(String, String)]) {
    let depth = |s: &str| { let (mut d, mut q) = (0i32, false); for c in s.chars() { match c { '"' => q = !q, '(' | '[' | '{' if !q => d += 1, ')' | ']' | '}' if !q => d -= 1, _ => {} } } d };
    let mut i = 0;
    while i < src.len() {
        let mut d = depth(strip_comment(&src[i].1));
        let mut j = i + 1;
        while d > 0 && j < src.len() { d += depth(strip_comment(&src[j].1)); j += 1; }
        if d == 0 && j > i + 1 {
            let all = src[i..j].iter().map(|l| strip_comment(&l.1).trim()).collect::<Vec<_>>().join(" ");
            src[i].1 = all;
            for l in &mut src[i + 1..j] { l.1.clear(); }
            i = j;
        } else { i += 1; }
    }
}

/// Perintah di dalam blok `figure`.
const FIG_WORDS: &[&str] = &["blocks", "line", "points", "bars", "area", "steps", "stems", "errors", "hist", "box", "violin", "heat", "contour", "surface", "pie", "hline", "vline", "note", "band", "arrows", "stack", "pareto", "converge", "spectrum", "bode", "xaxis", "yaxis", "y2axis", "zaxis", "inset", "tags", "share", "legend", "grid", "frame", "size", "font", "look", "panel", "title"];

fn json_str(s: &str, o: &mut String) {
    o.push('"');
    for c in s.chars() { match c { '"' => o.push_str("\\\""), '\\' => o.push_str("\\\\"), c if (c as u32) < 32 => o.push_str(&format!("\\u{:04x}", c as u32)), c => o.push(c) } }
    o.push('"');
}
fn json(v: &Value, o: &mut String) -> Result<(), String> {
    let num = |x: f64, o: &mut String| if x.is_finite() { o.push_str(&format!("{:?}", x)) } else { o.push_str("null") };
    match v {
        Value::Scalar(x) => num(*x, o),
        Value::Str(s) => json_str(s, o),
        // tensor: {"r": baris, "c": kolom, "d": [...]}
        Value::Tensor(t) => { o.push_str(&format!("{{\"r\":{},\"c\":{},\"d\":[", t.rows, t.cols)); for (i, x) in t.data.iter().enumerate() { if i > 0 { o.push(','); } num(*x, o); } o.push_str("]}"); }
        Value::List(l) => { o.push('['); for (i, x) in l.iter().enumerate() { if i > 0 { o.push(','); } json(x, o)?; } o.push(']'); }
        _ => return Err("gambar hanya menerima angka, teks, tensor, dan daftar".into()),
    }
    Ok(())
}

#[derive(Clone)]
struct FnMeta { entry: usize, arity: usize, num_locals: usize }

#[derive(Clone)]
enum PendingDecorator {
    AbstractMethod,
    Property,
    PropertySetter(String),
    ClassMethod,
    StaticMethod,
}

enum Block {
    If { jump_false: usize, ends: Vec<usize> },
    Else { ends: Vec<usize> },
    While { loop_start: usize, jump_exit: usize },
    For { var_slot: usize, loop_start: usize, jump_exit: usize },
    ForIter {
        list_slot: usize,
        idx_slot: usize,
        var_slot: usize,
        loop_start: usize,
        jump_exit: usize,
    },
    Fn { name: String, skip_jump: usize, entry: usize, arity: usize, saved_slots: HashMap<String, usize> },
    Figure,
    Scene,
    Grid(usize),
    Class { class_id: usize },
    Method {
        class_id: usize,
        name: String,
        kind: MethodKind,
        prop_name: Option<String>,
        skip_jump: usize,
        entry: usize,
        arity: usize,
        saved_slots: HashMap<String, usize>,
    },
}

pub struct BytecodeCompiler {
    instructions: Vec<OpCode>,
    constants: Vec<Value>,
    var_slots: HashMap<String, usize>,
    functions: HashMap<String, FnMeta>,
    classes: Vec<ClassDef>,
    class_ids: HashMap<String, usize>,
    blocks: Vec<Block>,
    pending_decorator: Option<PendingDecorator>,
    /// Konteks kata `end` di dalam indeks: (slot, dimensi, banyak indeks, dikurangi satu, sah, indeks datar)
    end_ctx: Vec<(usize, usize, usize, bool, bool, bool)>,
    temp_counter: usize,
    /// Lompatan `stop` dan `skip` tiap perulangan terbuka
    loops: Vec<(Vec<usize>, Vec<usize>)>,
    /// Blok `model Nama` yang sedang dibaca: (nama, baris isi)
    open_model: Option<(String, Vec<(usize, String)>)>,
    /// Jenis blok yang sedang dibuka: model, system, fuzzy, atau grid
    open_kind: &'static str,
    /// Variabel yang dibuat tanpa `let`: (nama, nomor baris sumber)
    implicit: Vec<(String, usize)>,
    at: usize,
    /// Awal dan akhir isi tiap fungsi
    bodies: Vec<(usize, usize)>,
    /// Perulangan dari definisi berindeks yang putarannya saling bebas
    free_loops: Vec<(usize, crate::fastloop::Par)>,
    /// Penampung penjumlahan berindeks: (slot, 0 jumlah, 1 terkecil, 2 terbesar, 3 hasil kali)
    sums: Vec<(usize, u8)>,
    /// Rumus `f(x) = ...`: nama, parameter, dan isinya
    formulas: HashMap<String, (Vec<String>, String)>,
    /// Kedalaman penjabaran rumus
    inlining: usize,
    /// Blok `table` yang sedang dibaca
    open_table: Option<(String, Vec<Vec<String>>)>,
}

/// `sum[`, `min[`, `max[`, `prod[` di level teratas yang diikuti indeks dan suku: (letak, jenis, isi kurung, suku).
fn reducer(e: &str) -> Option<(usize, u8, &str, &str)> {
    let b = e.as_bytes();
    let (mut d, mut q) = (0i32, false);
    for i in 0..b.len() {
        match b[i] {
            b'"' => q = !q, _ if q => {}
            b'(' | b'[' => d += 1, b')' | b']' => d -= 1,
            b's' | b'm' | b'p' if d == 0 && (i == 0 || !(b[i - 1].is_ascii_alphanumeric() || matches!(b[i - 1], b'_' | b'.') || b[i - 1] >= 128)) => {
                let Some(k) = ["sum[", "min[", "max[", "prod["].iter().position(|w| e[i..].starts_with(w)) else { continue };
                let open = i + if k == 3 { 4 } else { 3 };
                let (mut z, mut p, mut end) = (0i32, false, None);
                for (j, c) in e.bytes().enumerate().skip(open) { match c { b'"' => p = !p, _ if p => {} b'[' => z += 1, b']' => { z -= 1; if z == 0 { end = Some(j); break; } } _ => {} } }
                let end = end?;
                let (inner, term) = (&e[open + 1..end], e[end + 1..].trim());
                if term.is_empty() || !term.starts_with(|c: char| c.is_alphanumeric() || matches!(c, '_' | '(' | '[' | '-' | '.' | '!')) || !index_spec(inner) { return None; }
                return Some((i, k as u8, inner, term));
            }
            _ => {}
        }
    }
    None
}
fn index_spec(s: &str) -> bool { !s.contains(":") && split_top_level_args(s.split('|').next().unwrap_or("")).iter().all(|a| split_top_level_first(a, "<").is_some()) }
/// `i < n`, `a <= i < b`, `a <= i <= b` menjadi (nama, awal, akhir tak ikut).
fn index_range(a: &str) -> Result<(String, String, String), String> {
    let bad = || format!("indeks '{}' ditulis i < n, a <= i < b, atau a <= i <= b", a);
    let (l, h) = split_top_level_last(a, "<").ok_or_else(bad)?;
    let (h, plus) = match h.strip_prefix('=') { Some(h) => (h.trim(), true), None => (h, false) };
    let (lo, n) = match split_top_level_first(l, "<=") { Some((lo, n)) => (lo, n), None => ("0", l) };
    if !is_name(n) || lo.is_empty() || h.is_empty() { return Err(bad()); }
    Ok((n.to_string(), lo.to_string(), if plus { format!("({h}) + 1") } else { h.to_string() }))
}
/// Ganti nama variabel di dalam ekspresi; teks, medan `.nama`, dan pemanggilan `nama(` tidak disentuh.
fn rename(e: &str, map: &[(String, String)]) -> String {
    let (mut o, mut w, mut q, mut prev) = (String::new(), String::new(), false, ' ');
    let put = |o: &mut String, w: &mut String, prev: char, next: char| { if !w.is_empty() { let hit = if prev == '.' || next == '(' || w.starts_with(|c: char| c.is_ascii_digit()) { None } else { map.iter().find(|m| m.0 == *w) }; o.push_str(hit.map_or(w.as_str(), |m| &m.1)); w.clear(); } };
    let cs: Vec<char> = e.chars().collect();
    for (i, &c) in cs.iter().enumerate() {
        if !q && (c.is_alphanumeric() || c == '_') { if w.is_empty() { prev = o.trim_end().chars().next_back().unwrap_or(' '); if prev == '.' && o.ends_with("..") { prev = ' '; } } w.push(c); continue; }
        let next = cs[i..].iter().copied().find(|c| !c.is_whitespace()).unwrap_or(' ');
        put(&mut o, &mut w, prev, next);
        if c == '"' { q = !q; }
        o.push(c);
    }
    put(&mut o, &mut w, prev, ' ');
    o
}

/// Nama variabel yang sah: huruf atau _, lalu huruf, angka, _.
fn is_name(s: &str) -> bool { s.chars().next().is_some_and(|c| c.is_alphabetic() || c == '_') && s.chars().all(|c| c.is_alphanumeric() || c == '_') }
/// Beda paling banyak satu huruf (ganti, sisip, hapus) atau dua huruf bertetangga tertukar.
fn near(a: &str, b: &str) -> bool {
    let (a, b): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
    if a == b || a.len().abs_diff(b.len()) > 1 { return false; }
    let p = a.iter().zip(&b).take_while(|(x, y)| x == y).count();
    let (x, y) = (&a[p..], &b[p..]);
    if x.len() != y.len() { return if x.len() > y.len() { x[1..] == *y } else { y[1..] == *x }; }
    x[1..] == y[1..] || x.len() > 1 && x[0] == y[1] && x[1] == y[0] && x[2..] == y[2..]
}

/// Isi satu baris tabel: dipisah spasi atau koma; teks berspasi ditulis dalam kutip.
fn cells(l: &str) -> Result<Vec<String>, String> {
    let (mut o, mut w, mut q, mut any) = (vec![], String::new(), false, false);
    for c in l.chars() {
        if c == '"' { q = !q; any = true; } else if !q && (c.is_whitespace() || c == ',') { if any { o.push(std::mem::take(&mut w)); any = false; } } else { w.push(c); any = true; }
    }
    if q { return Err("tanda kutip belum ditutup".into()); }
    if any { o.push(w); }
    Ok(o)
}

impl BytecodeCompiler {
    pub fn compile(source: &str) -> Result<BytecodeProgram, String> { Self::compile_with(source, true) }

    /// `fast = false` mematikan percepatan perulangan (untuk pengujian).
    pub fn compile_with(source: &str, fast: bool) -> Result<BytecodeProgram, String> {
        let mut visited = HashSet::new();
        let mut src = Vec::new();
        preprocess_imports(source, "", &mut visited, &mut src)?;
        join_open(&mut src);
        let mut lines: Vec<u32> = Vec::new();

        let mut c = Self {
            instructions: Vec::new(),
            constants: Vec::new(),
            var_slots: HashMap::new(),
            functions: HashMap::new(),
            classes: Vec::new(),
            class_ids: HashMap::new(),
            blocks: Vec::new(),
            pending_decorator: None,
            end_ctx: Vec::new(),
            temp_counter: 0,
            loops: Vec::new(),
            open_model: None,
            open_kind: "model",
            implicit: Vec::new(),
            at: 0,
            bodies: Vec::new(),
            free_loops: Vec::new(),
            sums: Vec::new(),
            formulas: HashMap::new(),
            inlining: 0,
            open_table: None,
        };

        for (line_no, (here, raw_line)) in src.iter().enumerate() {
            lines.resize(c.instructions.len(), line_no.saturating_sub(1) as u32);
            let line = strip_comment(raw_line).trim();
            if line.is_empty() { continue; }
            if let Some((_, body)) = &mut c.open_model {
                if line != "end" { body.push((line_no + 1, line.to_string())); continue; }
                c.close_model().map_err(|e| format!("{}: {}", here, e))?;
                continue;
            }
            if let Some((_, rows)) = &mut c.open_table {
                if line != "end" { rows.push(cells(line).map_err(|e| format!("{}: {}", here, e))?); continue; }
                c.close_table().map_err(|e| format!("{}: {}", here, e))?;
                continue;
            }
            c.at = line_no;
            c.compile_line(line)
                .map_err(|e| format!("{}: {}", here, e))?;
        }

        if let Some((n, _)) = &c.open_model {
            return Err(format!("Blok '{} {}' belum ditutup dengan 'end'", c.open_kind, n));
        }
        if let Some((n, _)) = &c.open_table { return Err(format!("Blok 'table {}' belum ditutup dengan 'end'", n)); }
        if !c.blocks.is_empty() {
            return Err("Ada blok (class/if/while/for/fn) yang belum ditutup dengan 'end'".into());
        }

        lines.resize(c.instructions.len(), src.len().saturating_sub(1) as u32);
        // Panggilan ke fungsi yang baru didefinisikan di bawahnya, dan ukuran bingkai untuk rekursi
        let size: HashMap<usize, usize> = c.functions.values().map(|f| (f.entry, f.num_locals)).collect();
        for (op, l) in c.instructions.iter_mut().zip(&lines) {
            match op {
                OpCode::CallNative { name, arity } => if let Some(f) = c.functions.get(name).or_else(|| c.functions.get(crate::front::canonical(name))) {
                    if f.arity != *arity { return Err(format!("{}: Fungsi '{}' butuh {} argumen", src[*l as usize].0, name, f.arity)); }
                    *op = OpCode::Call { entry: f.entry, arity: f.arity, num_locals: f.num_locals };
                } else { let k = crate::front::canonical(name); if k != name.as_str() { *name = k.to_string(); } },
                OpCode::Call { entry, num_locals, .. } => if let Some(n) = size.get(entry) { *num_locals = *n; },
                _ => {}
            }
        }
        if fast {
            last_use(&mut c.instructions, &c.bodies);
            let mut loops = crate::fastloop::find(&c.instructions, &c.constants, &c.sums);
            for (h, region) in &mut loops { region.par = c.free_loops.iter().find(|p| p.0 == *h).map(|p| p.1); }
            fuse(&mut c.instructions, &c.constants);
            for (h, region) in loops {
                c.instructions[h] = OpCode::Loop { first: Box::new(c.instructions[h].clone()), region: Arc::new(region) };
            }
        }

        // Tanpa `let`, salah ketik di kiri `=` membuat variabel baru. Tandai yang tidak pernah dibaca dan mirip nama lain.
        let mut warnings = vec![];
        if !c.implicit.is_empty() {
            let mut count: HashMap<&str, usize> = HashMap::new();
            for (_, l) in &src { for w in strip_comment(l).split(|ch: char| !(ch.is_alphanumeric() || ch == '_')).filter(|w| is_name(w)) { *count.entry(w).or_default() += 1; } }
            for (n, l) in &c.implicit {
                if n.chars().count() < 3 || count.get(n.as_str()) != Some(&1) { continue; }
                let letters = |s: &str| s.trim_end_matches(|c: char| c.is_ascii_digit()).to_string();
                if let Some(o) = count.iter().filter(|(o, k)| **k > 1 && near(n, o) && letters(n) != letters(o)).map(|(o, _)| *o).min() {
                    warnings.push(format!("[Peringatan] {}: '{}' diisi tetapi tidak pernah dipakai. Salah ketik dari '{}'?", src[*l].0, n, o));
                }
            }
        }

        Ok(BytecodeProgram {
            warnings,
            lines,
            origin: src.into_iter().map(|s| s.0).collect(),
            instructions: c.instructions,
            constants: c.constants,
            classes: c.classes,
            entries: c.functions.iter().map(|(n, f)| (n.clone(), (f.entry, f.arity, f.num_locals))).collect(),
            num_locals: c.var_slots.len(),
        })
    }

    /// `end` milik blok model: urai isinya dan ikat variabel AXIRO yang dipakai.
    fn close_model(&mut self) -> Result<(), String> {
        let (name, body) = self.open_model.take().unwrap();
        if self.open_kind == "fuzzy" {
            let v = crate::control::from_fuzzy(&name, &body)?;
            let k = self.add_const(v);
            self.instructions.push(OpCode::LoadConst(k));
            let slot = self.get_or_create_slot(&name);
            self.instructions.push(OpCode::StoreVar(slot));
            return Ok(());
        }
        if self.open_kind == "diagram" {
            let t = crate::control::diagram::parse(&name, &body)?;
            let mut slots = vec![];
            for v in &t.captures { slots.push(*self.var_slots.get(v).ok_or_else(|| format!("diagram {}: '{}' bukan sinyal, param, fungsi alih, maupun variabel program", name, v))?); }
            self.instructions.push(OpCode::BuildDiagram { tpl: Arc::new(t), slots });
            let slot = self.get_or_create_slot(&name);
            self.instructions.push(OpCode::StoreVar(slot));
            return Ok(());
        }
        if self.open_kind == "system" {
            let t = crate::control::sys::parse(&name, &body)?;
            let mut slots = vec![];
            for v in &t.captures { slots.push(*self.var_slots.get(v).ok_or_else(|| format!("system {}: '{}' bukan state, input, param, maupun variabel program", name, v))?); }
            self.instructions.push(OpCode::BuildSystem { tpl: Arc::new(t), slots });
            let slot = self.get_or_create_slot(&name);
            self.instructions.push(OpCode::StoreVar(slot));
            return Ok(());
        }
        let tpl = aml::dsl::parse_model(&name, &body)?;
        let mut slots = Vec::with_capacity(tpl.captures.len());
        for v in &tpl.captures {
            slots.push(*self.var_slots.get(v)
                .ok_or_else(|| format!("model {}: '{}' bukan variabel model maupun variabel AXIRO yang sudah dideklarasikan", name, v))?);
        }
        self.instructions.push(OpCode::BuildModel { tpl: Arc::new(tpl), slots });
        let slot = self.get_or_create_slot(&name);
        self.instructions.push(OpCode::StoreVar(slot));
        Ok(())
    }

    /// `end` milik blok table: tiap kolom menjadi satu variabel, dan nama tabel berisi banyaknya baris.
    fn close_table(&mut self) -> Result<(), String> {
        let (name, mut rows) = self.open_table.take().unwrap();
        if rows.len() < 2 { return Err(format!("table {}: butuh baris judul dan minimal satu baris isi", name)); }
        let head = rows.remove(0);
        for (k, r) in rows.iter().enumerate() { if r.len() != head.len() { return Err(format!("table {}: baris isi ke-{} memuat {} kolom, judulnya {}", name, k + 1, r.len(), head.len())); } }
        for (j, h) in head.iter().enumerate() {
            if !is_name(h) || *h == name || head[..j].contains(h) { return Err(format!("table {}: '{}' bukan nama kolom yang sah atau sudah dipakai", name, h)); }
            let num: Option<Vec<f64>> = rows.iter().map(|r| r[j].parse().ok()).collect();
            let v = match num {
                Some(d) => Value::Tensor(Tensor::from_vec(d.len(), 1, d)),
                None => Value::List(rows.iter().map(|r| Value::Str(r[j].clone())).collect()),
            };
            self.store_const(h, v);
        }
        self.store_const(&name, Value::Scalar(rows.len() as f64));
        Ok(())
    }
    fn store_const(&mut self, name: &str, v: Value) {
        let k = self.add_const(v);
        self.instructions.push(OpCode::LoadConst(k));
        let slot = self.get_or_create_slot(name);
        self.instructions.push(OpCode::StoreVar(slot));
    }

    fn hidden(&mut self, w: &str) -> String { self.temp_counter += 1; format!("__{}_{}", w, self.temp_counter) }
    fn is_simple(e: &str) -> bool { is_name(e) || e.parse::<f64>().is_ok() }
    /// Buka perulangan untuk tiap indeks; hasilnya penggantian nama indeks dan slot (pencacah, batas) yang terluar.
    fn open_indices(&mut self, specs: &[(String, String, String)]) -> Result<(Vec<(String, String)>, usize, usize, usize), String> {
        let mut map: Vec<(String, String)> = vec![];
        let mut outer = (0, 0, 0);
        for (q, (n, lo, hi)) in specs.iter().enumerate() {
            if map.iter().any(|m| m.0 == *n) { return Err(format!("indeks '{}' dipakai dua kali", n)); }
            let (v, h) = (self.hidden(n), self.hidden("hi"));
            let (lo, hi) = (rename(lo, &map), rename(hi, &map));
            self.compile_line(&format!("{h} = {hi}"))?;
            self.compile_line(&format!("for {v} in {lo}..{h}"))?;
            if q == 0 { let Some(Block::For { loop_start, .. }) = self.blocks.last() else { unreachable!() }; outer = (*loop_start, self.var_slots[&v], self.var_slots[&h]); }
            map.push((n.clone(), v));
        }
        Ok((map, outer.0, outer.1, outer.2))
    }
    /// sum[i < n, j < m | syarat] suku, juga min, max, prod. Nilainya ditinggalkan di tumpukan.
    fn compile_reducer(&mut self, kind: u8, inner: &str, term: &str) -> Result<(), String> {
        let (inner, cond) = match split_top_level_first(inner, "|") { Some((a, b)) => (a, Some(b)), None => (inner, None) };
        let specs = split_top_level_args(inner).into_iter().map(index_range).collect::<Result<Vec<_>, _>>()?;
        let acc = self.hidden("acc");
        let start = [0.0, f64::INFINITY, f64::NEG_INFINITY, 1.0][kind as usize];
        self.store_const(&acc, Value::Scalar(start));
        let a = self.var_slots[&acc];
        let (map, head, i, hi) = self.open_indices(&specs)?;
        if let Some(c) = cond { self.compile_line(&format!("if {}", rename(c, &map)))?; }
        let term = rename(term, &map);
        self.compile_line(&match kind { 0 => format!("{acc} = {acc} + ({term})"), 1 => format!("{acc} = min({acc}, {term})"), 2 => format!("{acc} = max({acc}, {term})"), _ => format!("{acc} = {acc} * ({term})") })?;
        if cond.is_some() { self.compile_line("end")?; }
        for _ in &specs { self.compile_line("end")?; }
        self.sums.push((a, kind));
        self.free_loops.push((head, crate::fastloop::Par { i, hi, acc: Some((a, kind)), done: self.instructions.len() }));
        self.instructions.push(OpCode::LoadVar(a));
        Ok(())
    }
    /// A[i < n, j < m | syarat] = suku: array baru tanpa zeros() dan tanpa perulangan yang ditulis tangan.
    fn compile_each(&mut self, name: &str, inner: &str, term: &str) -> Result<(), String> {
        let (inner, cond) = match split_top_level_first(inner, "|") { Some((a, b)) => (a, Some(b)), None => (inner, None) };
        let mut specs = split_top_level_args(inner).into_iter().map(index_range).collect::<Result<Vec<_>, _>>()?;
        if specs.is_empty() { return Err(format!("indeks {name}[] kosong")); }
        if specs.iter().any(|s| s.1 != "0") { return Err(format!("{name}[...] = ... membuat array baru, jadi indeksnya mulai dari 0; batasi isinya dengan syarat, misalnya {name}[i < n | i > 0]")); }
        let arr = self.hidden("arr");
        for s in &mut specs { if !Self::is_simple(&s.2) { let h = self.hidden("n"); self.compile_line(&format!("{h} = {}", s.2))?; s.2 = h; } }
        self.compile_line(&format!("{arr} = zeros({})", if specs.len() == 1 { format!("{}, 1", specs[0].2) } else { specs.iter().map(|s| s.2.clone()).collect::<Vec<_>>().join(", ") }))?;
        let (map, head, i, hi) = self.open_indices(&specs)?;
        if let Some(c) = cond { self.compile_line(&format!("if {}", rename(c, &map)))?; }
        let ix = map.iter().map(|m| m.1.clone()).collect::<Vec<_>>().join(", ");
        let term = rename(term, &map);
        if term.contains("sum[") || term.contains("max[") || term.contains("min[") || term.contains("prod[") {
            let v = self.hidden("val");
            self.compile_line(&format!("{v} = {term}"))?;
            self.compile_line(&format!("{arr}[{ix}] = {v}"))?;
        } else { self.compile_line(&format!("{arr}[{ix}] = {term}"))?; }
        if cond.is_some() { self.compile_line("end")?; }
        for _ in &specs { self.compile_line("end")?; }
        self.free_loops.push((head, crate::fastloop::Par { i, hi, acc: None, done: self.instructions.len() }));
        let (a, slot) = (self.var_slots[&arr], self.get_or_create_slot(name));
        // Pindahkan, supaya larik lama dengan nama yang sama langsung bebas
        self.instructions.push(OpCode::TakeVar(a));
        self.instructions.push(OpCode::StoreVar(slot));
        Ok(())
    }
    /// Rumus yang memakai rumus lain dijabarkan menjadi satu teks.
    fn expand(&self, body: &str, depth: usize) -> Result<String, String> {
        if depth > 24 { return Err("rumus memanggil dirinya sendiri".into()); }
        let cs: Vec<(usize, char)> = body.char_indices().collect();
        let mut st = None;
        for (k, (i, c)) in cs.iter().enumerate() {
            if c.is_alphanumeric() || *c == '_' { if st.is_none() { st = Some(*i); } continue; }
            if let (Some(a), '(') = (st, c) {
                if let Some((par, inner)) = self.formulas.get(&body[a..*i]) {
                    let mut d = 0;
                    let Some(e) = cs[k..].iter().find(|(_, c)| { if *c == '(' { d += 1 } else if *c == ')' { d -= 1 } d == 0 }).map(|x| x.0) else { return Err("kurung rumus belum ditutup".into()) };
                    let args = split_top_level_args(&body[i + 1..e]);
                    if args.len() != par.len() { return Err(format!("rumus {} butuh {} argumen", &body[a..*i], par.len())); }
                    let map: Vec<(String, String)> = par.iter().zip(&args).map(|(p, a)| (p.clone(), format!("({a})"))).collect();
                    return self.expand(&format!("{}({}){}", &body[..a], rename(inner, &map), &body[e + 1..]), depth + 1);
                }
            }
            st = None;
        }
        Ok(body.to_string())
    }
    /// Jabarkan rumus `f(x) = ...` di tempat pemanggilannya.
    fn compile_formula(&mut self, name: &str, args: &[&str]) -> Result<(), String> {
        let (par, body) = self.formulas[name].clone();
        if args.len() != par.len() { return Err(format!("rumus {}({}) butuh {} argumen", name, par.join(", "), par.len())); }
        if self.inlining > 24 { return Err(format!("rumus '{}' memanggil dirinya sendiri; untuk rekursi pakai func ... end", name)); }
        self.inlining += 1;
        let mut map = vec![];
        for (p, a) in par.iter().zip(args) {
            if Self::is_simple(a) { map.push((p.clone(), a.to_string())); continue; }
            let h = self.hidden(p);
            self.compile_expr(a)?;
            let slot = self.get_or_create_slot(&h);
            self.instructions.push(OpCode::StoreVar(slot));
            map.push((p.clone(), h));
        }
        let r = self.compile_expr(&rename(&body, &map)).map_err(|e| format!("rumus {}({}): {}", name, par.join(", "), e));
        self.inlining -= 1;
        r
    }

    fn add_const(&mut self, val: Value) -> usize {
        let idx = self.constants.len();
        self.constants.push(val);
        idx
    }

    fn get_or_create_slot(&mut self, name: &str) -> usize {
        let next = self.var_slots.len();
        *self.var_slots.entry(name.to_string()).or_insert(next)
    }

    fn current_class_block(&self) -> Option<usize> {
        match self.blocks.last() {
            Some(Block::Class { class_id }) => Some(*class_id),
            _ => None,
        }
    }

    fn enclosing_method_class(&self) -> Option<usize> {
        for b in self.blocks.iter().rev() {
            if let Block::Method { class_id, .. } = b {
                return Some(*class_id);
            }
        }
        None
    }

    fn compile_line(&mut self, line: &str) -> Result<(), String> {
        // Pembuka blok bernama: `model Nama`, `system Nama`, `fuzzy Nama`
        for kind in ["model", "system", "fuzzy", "diagram"] {
            let Some(name) = line.strip_prefix(kind).filter(|r| r.starts_with(' ')).map(str::trim) else { continue };
            if !name.is_empty() && !name.starts_with(|c: char| c.is_ascii_digit()) && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
                self.open_model = Some((name.to_string(), Vec::new()));
                self.open_kind = kind;
                return Ok(());
            }
        }

        if let Some(name) = line.strip_prefix("table ").map(str::trim).filter(|n| is_name(n)) { self.open_table = Some((name.to_string(), vec![])); return Ok(()); }

        // Blok gambar: `figure "Judul"` ... `end`
        let word = |w: &str| line.strip_prefix(w).filter(|r| r.is_empty() || r.starts_with(' ')).map(str::trim).filter(|r| !(r.starts_with('=') && !r.starts_with("==")) && !["+=", "-=", "*=", "/="].iter().any(|o| r.starts_with(o)));
        // Di dalam figure, `grid` tetap perintah garis bantu
        if let Some(n) = word("grid").filter(|n| is_name(n) && !self.blocks.iter().any(|b| matches!(b, Block::Figure | Block::Scene | Block::Grid(_)))) {
            let slot = self.get_or_create_slot(n);
            self.instructions.push(OpCode::GridBegin);
            self.blocks.push(Block::Grid(slot));
            return Ok(());
        }
        let scene = word("scene");
        if let Some(rest) = scene.or(word("figure")) {
            if self.blocks.iter().rev().any(|b| matches!(b, Block::Figure | Block::Scene)) {
                if scene.is_some() { return Err("blok 'scene' tidak boleh berada di dalam blok figure atau scene lain".into()); }
                return Err("blok 'figure' tidak boleh bersarang; untuk beberapa panel gunakan 'panel'".into()); }
            if rest.is_empty() { let k = self.add_const(Value::Str(String::new())); self.instructions.push(OpCode::LoadConst(k)); } else { self.compile_expr(rest)?; }
            self.instructions.push(OpCode::FigBegin);
            self.blocks.push(if scene.is_some() { Block::Scene } else { Block::Figure });
            return Ok(());
        }
        let words = self.blocks.iter().rev().take_while(|b| !matches!(b, Block::Fn { .. } | Block::Method { .. } | Block::Class { .. })).find_map(|b| match b { Block::Figure => Some(FIG_WORDS), Block::Scene => Some(crate::sim::WORDS), Block::Grid(_) => Some(crate::grid::WORDS), _ => None });
        if let Some(words) = words {
            for w in words {
                let Some(rest) = word(w) else { continue };
                let (mut npos, mut opts) = (0, vec![]);
                for a in split_top_level_args(rest) {
                    // nama = nilai adalah pilihan; selainnya data berurutan
                    match split_top_level_first(a, "=") {
                        Some((n, v)) if !v.starts_with('=') && !n.is_empty() && n.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') => { self.compile_expr(v)?; opts.push(n.to_string()); }
                        _ => { if !opts.is_empty() { return Err(format!("{}: data harus ditulis sebelum pilihan nama = nilai", w)); } self.compile_expr(a)?; npos += 1; }
                    }
                }
                self.instructions.push(OpCode::Fig { cmd: w.to_string(), npos, opts });
                return Ok(());
            }
        }

        // 0. Decorators untuk OOP (@abstractmethod, @property, @<prop>.setter, @classmethod, @staticmethod)
        if line == "@abstractmethod" {
            self.pending_decorator = Some(PendingDecorator::AbstractMethod);
            return Ok(());
        }
        if line == "@property" {
            self.pending_decorator = Some(PendingDecorator::Property);
            return Ok(());
        }
        if line == "@classmethod" {
            self.pending_decorator = Some(PendingDecorator::ClassMethod);
            return Ok(());
        }
        if line == "@staticmethod" {
            self.pending_decorator = Some(PendingDecorator::StaticMethod);
            return Ok(());
        }
        if line.starts_with('@') && line.ends_with(".setter") {
            let prop_name = line[1..line.len() - 7].trim().to_string();
            self.pending_decorator = Some(PendingDecorator::PropertySetter(prop_name));
            return Ok(());
        }

        // 1. Class Declaration: `class Name`, `class Child(Parent)`, `class D(B, C)`, `abstract class Shape`
        if line.starts_with("class ") || line.starts_with("abstract class ") {
            let (is_abstract, rest) = if let Some(r) = line.strip_prefix("abstract class ") {
                (true, r.trim())
            } else {
                (false, line.strip_prefix("class ").unwrap().trim())
            };

            let (cname, parent_names): (String, Vec<String>) = if let Some(open) = rest.find('(') {
                let close = rest.rfind(')').ok_or("Kurung tutup ')' pada deklarasi class hilang")?;
                let name = rest[..open].trim().to_string();
                let parents_str = rest[open + 1..close].trim();
                let parents = if parents_str.is_empty() {
                    vec![]
                } else {
                    parents_str.split(',').map(|s| s.trim().to_string()).collect()
                };
                (name, parents)
            } else {
                (rest.to_string(), vec![])
            };

            let mut parent_ids = Vec::new();
            for pname in parent_names {
                let pid = *self
                    .class_ids
                    .get(&pname)
                    .ok_or_else(|| format!("Parent class '{}' belum didefinisikan", pname))?;
                parent_ids.push(pid);
            }

            let class_id = self.classes.len();
            self.classes.push(ClassDef::new(class_id, cname.clone(), parent_ids, is_abstract));
            self.class_ids.insert(cname, class_id);
            self.blocks.push(Block::Class { class_id });
            return Ok(());
        }

        // 2. Class-level attribute (`let wheels = 4` langsung di dalam `class ...`)
        if let Some(class_id) = self.current_class_block() {
            let plain = split_top_level_first(line, "=").is_some_and(|(n, v)| is_name(n) && !v.starts_with('='));
            if let Some(rest) = line.strip_prefix("let ").or(plain.then_some(line)) {
                let (attr_name, val_str) = split_top_level_first(rest, "=")
                    .ok_or("Syntax error pada class attribute 'let'")?;
                let val = if val_str.starts_with('"') && val_str.ends_with('"') && val_str.len() >= 2 {
                    Value::Str(val_str[1..val_str.len() - 1].to_string())
                } else if let Ok(num) = val_str.parse::<f64>() {
                    Value::Scalar(num)
                } else {
                    return Err(format!("Class attribute '{}' harus konstanta angka atau string", attr_name));
                };
                self.classes[class_id].class_attrs.insert(attr_name.to_string(), val);
                return Ok(());
            }
            if line == "pass" {
                return Ok(());
            }
        }

        // 3. Function or Class Method (`fn name(args)`)
        if let Some(rest) = line.strip_prefix("fn ") {
            let open = rest.find('(').ok_or("Format fungsi: fn nama(arg1, arg2)")?;
            let close = rest.rfind(')').ok_or("Kurung tutup ')' fungsi hilang")?;
            let name = rest[..open].trim().to_string();
            let params_str = rest[open + 1..close].trim();
            let params: Vec<&str> = if params_str.is_empty() {
                vec![]
            } else {
                params_str.split(',').map(|s| s.trim()).collect()
            };

            // Jika berada di dalam `class ...`
            if let Some(class_id) = self.current_class_block() {
                let dec = self.pending_decorator.take();
                let (kind, prop_name) = match dec {
                    Some(PendingDecorator::AbstractMethod) => (MethodKind::Abstract, None),
                    Some(PendingDecorator::Property) => (MethodKind::PropertyGetter, Some(name.clone())),
                    Some(PendingDecorator::PropertySetter(p)) => (MethodKind::PropertySetter, Some(p)),
                    Some(PendingDecorator::ClassMethod) => (MethodKind::ClassMethod, None),
                    Some(PendingDecorator::StaticMethod) => (MethodKind::StaticMethod, None),
                    None => (MethodKind::Instance, None),
                };

                // Abstract method deklarasi 1-baris (jika tidak diikuti body, pakai `abstract fn area(self)`)
                let skip_jump = self.instructions.len();
                self.instructions.push(OpCode::Jump(0));
                let entry = self.instructions.len();

                let saved_slots = std::mem::take(&mut self.var_slots);
                for p in &params {
                    self.get_or_create_slot(p);
                }

                self.blocks.push(Block::Method {
                    class_id,
                    name,
                    kind,
                    prop_name,
                    skip_jump,
                    entry,
                    arity: params.len(),
                    saved_slots,
                });
                return Ok(());
            }

            // Top-level function
            let skip_jump = self.instructions.len();
            self.instructions.push(OpCode::Jump(0));
            let entry = self.instructions.len();

            let saved_slots = std::mem::take(&mut self.var_slots);
            for p in &params { self.get_or_create_slot(p); }

            self.functions.insert(name.clone(), FnMeta {
                entry, arity: params.len(), num_locals: params.len(),
            });
            self.blocks.push(Block::Fn { name, skip_jump, entry, arity: params.len(), saved_slots });
            return Ok(());
        }

        if line == "pass" {
            return Ok(());
        }

        if line == "return" {
            let z = self.add_const(Value::Scalar(0.0));
            self.instructions.push(OpCode::LoadConst(z));
            self.instructions.push(OpCode::Return);
            return Ok(());
        }
        // Kebiasaan dari bahasa lain: tunjukkan padanan AXIRO
        let first = line.split_whitespace().next().unwrap_or("");
        for (w, ax) in [("elif", "else if"), ("elseif", "else if"), ("def", "func")] {
            if first == w && !self.var_slots.contains_key(w) { return Err(format!("'{}' bukan kata AXIRO; gunakan '{}'", w, ax)); }
        }
        if line.starts_with("else if ") { return Err("'else if' tanpa 'if' yang sesuai".into()); }
        if line == "stop" || line == "skip" {
            let inside = self.blocks.iter().rev().find_map(|b| match b { Block::While { .. } | Block::For { .. } | Block::ForIter { .. } => Some(true), Block::Fn { .. } | Block::Method { .. } => Some(false), _ => None });
            if inside != Some(true) { return Err(format!("'{}' hanya boleh di dalam while/for", if line == "stop" { "break" } else { "continue" })); }
            let at = self.instructions.len();
            self.instructions.push(OpCode::Jump(0));
            let l = self.loops.last_mut().unwrap();
            if line == "stop" { l.0.push(at) } else { l.1.push(at) }
            return Ok(());
        }

        if let Some(expr) = line.strip_prefix("return ") {
            self.compile_expr(expr.trim())?;
            self.instructions.push(OpCode::Return);
            return Ok(());
        }

        if let Some(expr) = line.strip_prefix("raise ") {
            self.compile_expr(expr.trim())?;
            self.instructions.push(OpCode::Raise);
            return Ok(());
        }

        if let Some(cond) = line.strip_prefix("if ") {
            self.compile_expr(cond.trim())?;
            let jump_false = self.instructions.len();
            self.instructions.push(OpCode::JumpIfFalse(0));
            self.blocks.push(Block::If { jump_false, ends: Vec::new() });
            return Ok(());
        }

        if let Some(cond) = line.strip_prefix("orif ") {
            let Some(Block::If { jump_false, mut ends }) = self.blocks.pop() else { return Err("'else if' tanpa 'if' yang sesuai".into()) };
            ends.push(self.instructions.len());
            self.instructions.push(OpCode::Jump(0));
            self.instructions[jump_false] = OpCode::JumpIfFalse(self.instructions.len());
            self.compile_expr(cond.trim())?;
            let jump_false = self.instructions.len();
            self.instructions.push(OpCode::JumpIfFalse(0));
            self.blocks.push(Block::If { jump_false, ends });
            return Ok(());
        }

        if line == "else" {
            match self.blocks.pop() {
                Some(Block::If { jump_false, mut ends }) => {
                    ends.push(self.instructions.len());
                    self.instructions.push(OpCode::Jump(0));
                    let else_start = self.instructions.len();
                    self.instructions[jump_false] = OpCode::JumpIfFalse(else_start);
                    self.blocks.push(Block::Else { ends });
                    return Ok(());
                }
                _ => return Err("'else' tanpa 'if' yang sesuai".into()),
            }
        }

        if let Some(cond) = line.strip_prefix("while ") {
            let loop_start = self.instructions.len();
            self.compile_expr(cond.trim())?;
            let jump_exit = self.instructions.len();
            self.instructions.push(OpCode::JumpIfFalse(0));
            self.loops.push(Default::default());
            self.blocks.push(Block::While { loop_start, jump_exit });
            return Ok(());
        }

        // `for x in start..end` ATAU `for pet in [Cat(), Duck()]`
        if let Some(rest) = line.strip_prefix("for ") {
            let (var_part, iter_part) = rest.split_once(" in ").ok_or("perulangan ditulis for i in 0..n atau for x in daftar")?;
            let var_slot = self.get_or_create_slot(var_part.trim());

            if let Some((start_expr, end_expr)) = split_top_level_first(iter_part, "..") {
                self.compile_expr(start_expr.trim())?;
                self.instructions.push(OpCode::StoreVar(var_slot));

                let loop_start = self.instructions.len();
                self.instructions.push(OpCode::LoadVar(var_slot));
                self.compile_expr(end_expr.trim())?;
                self.instructions.push(OpCode::Lt);

                let jump_exit = self.instructions.len();
                self.instructions.push(OpCode::JumpIfFalse(0));
                self.loops.push(Default::default());
            self.blocks.push(Block::For { var_slot, loop_start, jump_exit });
                return Ok(());
            } else {
                // List iterator: `for pet in [Cat(), Duck()]`
                self.temp_counter += 1;
                let list_slot = self.get_or_create_slot(&format!("__iter_list_{}", self.temp_counter));
                let idx_slot = self.get_or_create_slot(&format!("__iter_idx_{}", self.temp_counter));

                self.compile_expr(iter_part.trim())?;
                self.instructions.push(OpCode::StoreVar(list_slot));
                let zero_idx = self.add_const(Value::Scalar(0.0));
                self.instructions.push(OpCode::LoadConst(zero_idx));
                self.instructions.push(OpCode::StoreVar(idx_slot));

                let loop_start = self.instructions.len();
                self.instructions.push(OpCode::LoadVar(idx_slot));
                self.instructions.push(OpCode::LenOf(list_slot));
                self.instructions.push(OpCode::Lt);

                let jump_exit = self.instructions.len();
                self.instructions.push(OpCode::JumpIfFalse(0));

                // var = list[idx]
                self.instructions.push(OpCode::LoadVar(idx_slot));
                self.instructions.push(OpCode::GetIndex { slot: list_slot, n: 1 });
                self.instructions.push(OpCode::StoreVar(var_slot));

                self.loops.push(Default::default());
            self.blocks.push(Block::ForIter {
                    list_slot,
                    idx_slot,
                    var_slot,
                    loop_start,
                    jump_exit,
                });
                return Ok(());
            }
        }

        if line == "end" {
            match self.blocks.pop() {
                Some(Block::If { jump_false, ends }) => {
                    let target = self.instructions.len();
                    self.instructions[jump_false] = OpCode::JumpIfFalse(target);
                    for e in ends { self.instructions[e] = OpCode::Jump(target); }
                }
                Some(Block::Else { ends }) => {
                    let target = self.instructions.len();
                    for e in ends { self.instructions[e] = OpCode::Jump(target); }
                }
                Some(Block::While { loop_start, jump_exit }) => {
                    let (brk, cont) = self.loops.pop().unwrap_or_default();
                    for j in cont { self.instructions[j] = OpCode::Jump(loop_start); }
                    self.instructions.push(OpCode::Jump(loop_start));
                    let target = self.instructions.len();
                    for j in brk { self.instructions[j] = OpCode::Jump(target); }
                    self.instructions[jump_exit] = OpCode::JumpIfFalse(target);
                }
                Some(Block::For { var_slot, loop_start, jump_exit }) => {
                    let (brk, cont) = self.loops.pop().unwrap_or_default();
                    let step = self.instructions.len();
                    for j in cont { self.instructions[j] = OpCode::Jump(step); }
                    let one_idx = self.add_const(Value::Scalar(1.0));
                    self.instructions.push(OpCode::LoadVar(var_slot));
                    self.instructions.push(OpCode::LoadConst(one_idx));
                    self.instructions.push(OpCode::Add);
                    self.instructions.push(OpCode::StoreVar(var_slot));
                    self.instructions.push(OpCode::Jump(loop_start));
                    let target = self.instructions.len();
                    for j in brk { self.instructions[j] = OpCode::Jump(target); }
                    self.instructions[jump_exit] = OpCode::JumpIfFalse(target);
                }
                Some(Block::ForIter { idx_slot, loop_start, jump_exit, .. }) => {
                    let (brk, cont) = self.loops.pop().unwrap_or_default();
                    let step = self.instructions.len();
                    for j in cont { self.instructions[j] = OpCode::Jump(step); }
                    let one_idx = self.add_const(Value::Scalar(1.0));
                    self.instructions.push(OpCode::LoadVar(idx_slot));
                    self.instructions.push(OpCode::LoadConst(one_idx));
                    self.instructions.push(OpCode::Add);
                    self.instructions.push(OpCode::StoreVar(idx_slot));
                    self.instructions.push(OpCode::Jump(loop_start));
                    let target = self.instructions.len();
                    for j in brk { self.instructions[j] = OpCode::Jump(target); }
                    self.instructions[jump_exit] = OpCode::JumpIfFalse(target);
                }
                Some(Block::Fn { name, skip_jump, entry, arity, saved_slots }) => {
                    let zero = self.add_const(Value::Scalar(0.0));
                    self.instructions.push(OpCode::LoadConst(zero));
                    self.instructions.push(OpCode::Return);

                    let total_locals = self.var_slots.len();
                    self.functions.insert(name, FnMeta { entry, arity, num_locals: total_locals });
                    self.var_slots = saved_slots;

                    let after_fn = self.instructions.len();
                    self.bodies.push((entry, after_fn));
                    self.instructions[skip_jump] = OpCode::Jump(after_fn);
                }
                Some(Block::Method { class_id, name, kind, prop_name, skip_jump, entry, arity, saved_slots }) => {
                    let zero = self.add_const(Value::Scalar(0.0));
                    self.instructions.push(OpCode::LoadConst(zero));
                    self.instructions.push(OpCode::Return);

                    let total_locals = self.var_slots.len();
                    self.var_slots = saved_slots;

                    let mdef = MethodDef {
                        name: name.clone(),
                        owner_class_id: class_id,
                        entry,
                        arity,
                        num_locals: total_locals,
                        kind,
                    };

                    match kind {
                        MethodKind::PropertyGetter => {
                            let pname = prop_name.unwrap_or(name);
                            self.classes[class_id].prop_getters.insert(pname, mdef);
                        }
                        MethodKind::PropertySetter => {
                            let pname = prop_name.unwrap_or(name);
                            self.classes[class_id].prop_setters.insert(pname, mdef);
                        }
                        _ => {
                            self.classes[class_id].own_methods.insert(name, mdef);
                        }
                    }

                    let after_fn = self.instructions.len();
                    self.bodies.push((entry, after_fn));
                    self.instructions[skip_jump] = OpCode::Jump(after_fn);
                }
                Some(Block::Figure) => self.instructions.push(OpCode::FigEnd),
                Some(Block::Scene) => self.instructions.push(OpCode::SceneEnd),
                Some(Block::Grid(slot)) => { self.instructions.push(OpCode::GridEnd); self.instructions.push(OpCode::StoreVar(slot)); }
                Some(Block::Class { class_id }) => {
                    finalize_class_layout(class_id, &mut self.classes)?;
                }
                None => return Err("'end' berlebih tanpa pembuka blok".into()),
            }
            return Ok(());
        }

        if line == "zero_tape()" {
            self.instructions.push(OpCode::ZeroTape);
            return Ok(());
        }

        if line.starts_with("backward(") && line.ends_with(')') {
            self.compile_expr(line[9..line.len() - 1].trim())?;
            self.instructions.push(OpCode::Backward);
            return Ok(());
        }

        if line.starts_with("plot(") && line.ends_with(')') {
            let args = split_top_level_args(&line[5..line.len() - 1]);
            if args.len() != 3 { return Err("Format plot: plot(\"series\", x, y)".into()); }
            self.compile_expr(args[0])?;
            self.compile_expr(args[1])?;
            self.compile_expr(args[2])?;
            self.instructions.push(OpCode::Plot);
            return Ok(());
        }

        if let Some(rest) = line.strip_prefix("let ") {
            let (name, expr) = split_top_level_first(rest, "=").ok_or("Syntax error pada 'let'")?;
            self.compile_expr(expr)?;
            let slot = self.get_or_create_slot(name);
            self.instructions.push(OpCode::StoreVar(slot));
            return Ok(());
        }

        if line.starts_with("print(") && line.ends_with(')') {
            let args = split_top_level_args(&line[6..line.len() - 1]);
            match args.len() {
                0 => { let k = self.add_const(Value::Str(String::new())); self.instructions.push(OpCode::LoadConst(k)); }
                1 => self.compile_expr(args[0])?,
                n => { for a in &args { self.compile_expr(a)?; } self.instructions.push(OpCode::CallNative { name: "text".into(), arity: n }); }
            }
            self.instructions.push(OpCode::Print);
            return Ok(());
        }

        if line.starts_with("train_xor(") && line.ends_with(')') {
            let args = split_top_level_args(&line[10..line.len() - 1]);
            let epochs: usize = args[0].parse().map_err(|_| "Epochs harus integer")?;
            let lr: f64 = args[1].parse().map_err(|_| "Learning rate harus float")?;
            self.instructions.push(OpCode::TrainXor(epochs, lr));
            return Ok(());
        }

        // Compound assignment: `self.__bal += amt`, `x += 1`
        for (sym, op) in [("+=", OpCode::Add), ("-=", OpCode::Sub), ("*=", OpCode::Mul), ("/=", OpCode::Div)] {
            if let Some((lhs, rhs)) = split_top_level_first(line, sym) {
                if split_index(lhs).is_some() { return self.compile_set(lhs, rhs, Some(op)); }
                if let Some(dot) = find_top_level_last_dot(lhs) {
                    let obj_expr = lhs[..dot].trim();
                    let field = lhs[dot + 1..].trim();
                    if obj_expr == "self" {
                        if let Some(cid) = self.enclosing_method_class() {
                            self.classes[cid].get_or_alloc_field(field);
                        }
                    }
                    self.compile_expr(obj_expr)?;
                    self.compile_expr(lhs)?;
                    self.compile_expr(rhs)?;
                    self.instructions.push(op);
                    self.instructions.push(OpCode::SetAttr(field.to_string()));
                    return Ok(());
                } else {
                    let slot = *self.var_slots.get(lhs)
                        .ok_or_else(|| format!("Variabel '{}' belum punya nilai; isi dulu, misalnya {} = 0", lhs, lhs))?;
                    self.instructions.push(OpCode::LoadVar(slot));
                    self.compile_expr(rhs)?;
                    self.instructions.push(op);
                    self.instructions.push(OpCode::StoreVar(slot));
                    return Ok(());
                }
            }
        }

        // Assignment biasa: `obj.field = expr` atau `x = expr`
        if let Some((lhs, rhs)) = split_top_level_first(line, "=") {
            if !lhs.ends_with('=') && !lhs.ends_with('!') && !lhs.ends_with('<') && !lhs.ends_with('>') && !rhs.starts_with('=') {
                if let Some((base, inner)) = split_index(lhs).filter(|(b, i)| is_name(b) && index_spec(i)) { return self.compile_each(base, inner, rhs); }
                if split_index(lhs).is_some() && split_top_level_args(lhs).len() == 1 { return self.compile_set(lhs, rhs, None); }
                // a, b = 1, 2 dan P, Q = zeros(3, 3): semua sisi kanan dihitung dulu
                let names = split_top_level_args(lhs);
                if names.len() > 1 {
                    let vals = split_top_level_args(rhs);
                    if vals.len() != 1 && vals.len() != names.len() { return Err(format!("{} nama di kiri, {} nilai di kanan", names.len(), vals.len())); }
                    if let Some(n) = names.iter().find(|n| !is_name(n) && split_index(n).is_none()) { return Err(format!("'{}' bukan nama variabel yang sah", n)); }
                    let tmp: Vec<String> = vals.iter().map(|_| self.hidden("t")).collect();
                    for (t, v) in tmp.iter().zip(&vals) { self.compile_line(&format!("{t} = {v}"))?; }
                    self.implicit.retain(|i| !i.0.starts_with("__"));
                    for (k, n) in names.iter().enumerate() { self.compile_line(&format!("{n} = {}", tmp[if tmp.len() == 1 { 0 } else { k }]))?; }
                    return Ok(());
                }
                // Rumus: f(x, y) = ekspresi
                if let Some((f, p)) = lhs.strip_suffix(')').and_then(|l| l.split_once('(')) {
                    let par = split_top_level_args(p);
                    if is_name(f.trim()) && !par.is_empty() && par.iter().all(|p| is_name(p)) {
                        self.formulas.insert(f.trim().to_string(), (par.iter().map(|p| p.to_string()).collect(), rhs.to_string()));
                        return Ok(());
                    }
                }
                if let Some(dot) = find_top_level_last_dot(lhs) {
                    let obj_expr = lhs[..dot].trim();
                    let field = lhs[dot + 1..].trim();
                    if obj_expr == "self" {
                        if let Some(cid) = self.enclosing_method_class() {
                            self.classes[cid].get_or_alloc_field(field);
                        }
                    }
                    self.compile_expr(obj_expr)?;
                    self.compile_expr(rhs)?;
                    self.instructions.push(OpCode::SetAttr(field.to_string()));
                    return Ok(());
                } else {
                    if !is_name(lhs) { return Err(format!("'{}' bukan nama variabel yang sah (huruf atau _, lalu huruf, angka, _)", lhs)); }
                    if ["if", "orif", "else", "end", "while", "for", "in", "fn", "return", "stop", "skip", "true", "false", "let"].contains(&lhs) { return Err(format!("'{}' adalah kata AXIRO, tidak dapat menjadi nama variabel", lhs)); }
                    self.compile_expr(rhs)?;
                    if !self.var_slots.contains_key(lhs) { self.implicit.push((lhs.to_string(), self.at)); }
                    let slot = self.get_or_create_slot(lhs);
                    self.instructions.push(OpCode::StoreVar(slot));
                    return Ok(());
                }
            }
        }

        // Expression statement (contoh: `car1.show()`, `acc.deposit(500)`, `super().__init__(name, pay)`)
        self.compile_expr(line)?;
        self.instructions.push(OpCode::Pop);
        Ok(())
    }

    /// Isi kurung siku: 1 atau 2 indeks.
    fn compile_ix(&mut self, inner: &str) -> Result<usize, String> {
        let ix = split_top_level_args(inner);
        if ix.is_empty() { return Err("indeks ditulis x[i], x[i, j], x[i, j, k], ...".into()); }
        for i in &ix { self.compile_expr(i)?; }
        Ok(ix.len())
    }

    /// Pemilih umum: `:`, `a..b`, `a..`, `..b`, `end`, atau indeks biasa. `None` bila semuanya indeks biasa tanpa `end`.
    fn compile_sel(&mut self, inner: &str, slot: Option<usize>) -> Result<Option<Vec<SelKind>>, String> {
        let ix = split_top_level_args(inner);
        let has_end = |s: &str| s.match_indices("end").any(|(i, _)| { let b = s.as_bytes(); let w = |c: u8| c.is_ascii_alphanumeric() || c == b'_'; (i == 0 || !w(b[i - 1])) && (i + 3 >= b.len() || !w(b[i + 3])) });
        if !ix.iter().any(|s| *s == ":" || s.starts_with('[') || split_top_level_first(s, "..").is_some() || has_end(s)) { return Ok(None); }
        if ix.iter().any(|s| has_end(s)) && slot.is_none() { return Err("'end' di dalam indeks hanya dapat dipakai pada variabel; simpan dulu nilainya, misalnya v = ...".into()); }
        let n = ix.len();
        let mut out = vec![];
        for (k, s) in ix.iter().enumerate() {
            let go = |me: &mut Self, e: &str, last: bool, flat: bool| -> Result<(), String> { me.end_ctx.push((slot.unwrap_or(0), k, n, last, slot.is_some(), flat)); let r = me.compile_expr(e); me.end_ctx.pop(); r };
            if *s == ":" { out.push(SelKind::All); continue; }
            if let Some((a, b)) = split_top_level_first(s, "..") {
                if split_top_level_first(b, "..").is_some() { return Err("rentang indeks ditulis a..b".into()); }
                if !a.is_empty() { go(self, a, true, false)?; }
                // Batas akhir tidak ikut, jadi `..end` berarti sampai elemen terakhir
                if !b.is_empty() { go(self, b, false, false)?; }
                out.push(match (a.is_empty(), b.is_empty()) { (false, false) => SelKind::Range, (false, true) => SelKind::From, (true, false) => SelKind::To, _ => SelKind::All });
                continue;
            }
            go(self, s, true, n == 1)?;
            out.push(SelKind::Item);
        }
        Ok(Some(out))
    }

    /// `x[i] = v`, `x[i, j] += v`, `obj.x[i] = v`
    fn compile_set(&mut self, lhs: &str, rhs: &str, op: Option<OpCode>) -> Result<(), String> {
        let (base, inner) = split_index(lhs).unwrap();
        if let Some(&slot) = self.var_slots.get(base) {
            if let Some(sel) = self.compile_sel(inner, Some(slot))? {
                if op.is_some() { self.compile_expr(lhs)?; }
                self.compile_expr(rhs)?;
                self.instructions.extend(op);
                self.instructions.push(OpCode::SetSlice { slot, sel });
                return Ok(());
            }
            let n = self.compile_ix(inner)?;
            if op.is_some() { self.compile_expr(lhs)?; }
            self.compile_expr(rhs)?;
            self.instructions.extend(op);
            self.instructions.push(OpCode::SetIndex { slot, n });
            return Ok(());
        }
        let dot = find_top_level_last_dot(base).ok_or_else(|| format!("Variabel '{}' belum punya nilai; isi dulu, misalnya {} = [] atau {} = zeros(3, 3)", base, base, base))?;
        self.compile_expr(&base[..dot])?;
        self.compile_expr(base)?;
        let n = self.compile_ix(inner)?;
        if op.is_some() { self.compile_expr(lhs)?; }
        self.compile_expr(rhs)?;
        self.instructions.extend(op);
        self.instructions.push(OpCode::CallNative { name: "set_at".into(), arity: n + 2 });
        self.instructions.push(OpCode::SetAttr(base[dot + 1..].trim().to_string()));
        Ok(())
    }

    fn compile_expr(&mut self, expr: &str) -> Result<(), String> {
        let mut expr = expr.trim();
        while is_wrapped_in_parens(expr) {
            expr = expr[1..expr.len() - 1].trim();
        }
        if expr == "end" { if let Some(&(slot, k, n, last, true, flat)) = self.end_ctx.last() { self.instructions.push(OpCode::EndOf { slot, k, n, last, flat }); return Ok(()); } }

        // 0. String literal
        if expr.starts_with('"') && expr.ends_with('"') && expr.len() >= 2 && !expr[1..expr.len() - 1].contains('"') {
            let s = expr[1..expr.len() - 1].to_string();
            let idx = self.add_const(Value::Str(s));
            self.instructions.push(OpCode::LoadConst(idx));
            return Ok(());
        }

        // 0.5 List literal: `[Cat(), Duck()]` atau `[1, 2, 3]`
        if expr.starts_with('[') && split_index(expr).is_none() && expr.ends_with(']') {
            let inner = expr[1..expr.len() - 1].trim();
            // Matriks: [1, 2; 3, 4]
            if split_top_level_first(inner, ";").is_some() {
                let (mut rest, mut n) = (inner, 0);
                while !rest.is_empty() {
                    let (row, tail) = split_top_level_first(rest, ";").unwrap_or((rest, ""));
                    self.compile_expr(&format!("[{}]", row))?;
                    n += 1;
                    rest = tail;
                }
                self.instructions.push(OpCode::CallNative { name: "matrix".into(), arity: n });
                return Ok(());
            }
            let items = split_top_level_args(inner);
            for item in &items {
                self.compile_expr(item)?;
            }
            self.instructions.push(OpCode::BuildList(items.len()));
            return Ok(());
        }

        // 0.7 Angka tunggal, termasuk 1e-5 dan -2.5
        if expr.starts_with(|c: char| c.is_ascii_digit() || c == '-' || c == '.') {
            if let Ok(num) = expr.parse::<f64>() {
                let idx = self.add_const(Value::Scalar(num));
                self.instructions.push(OpCode::LoadConst(idx));
                return Ok(());
            }
        }

        // 0.8 Logika hubung-pendek: | (atau) paling lemah, lalu & (dan)
        for (sym, is_or) in [("|", true), ("&", false)] {
            if let Some((lhs, rhs)) = split_top_level_last(expr, sym) {
                if lhs.is_empty() || rhs.is_empty() || lhs.ends_with(sym) { return Err(format!("operator logika AXIRO ditulis satu kali: a {} b", sym)); }
                self.compile_expr(lhs)?;
                let j = self.instructions.len();
                self.instructions.push(OpCode::JumpIfFalse(0));
                let k = self.add_const(Value::Scalar(if is_or { 1.0 } else { 0.0 }));
                if is_or { self.instructions.push(OpCode::LoadConst(k)); } else { self.compile_expr(rhs)?; }
                let e = self.instructions.len();
                self.instructions.push(OpCode::Jump(0));
                self.instructions[j] = OpCode::JumpIfFalse(e + 1);
                if is_or { self.compile_expr(rhs)?; } else { self.instructions.push(OpCode::LoadConst(k)); }
                self.instructions[e] = OpCode::Jump(self.instructions.len());
                return Ok(());
            }
        }

        // 1. Operator Perbandingan
        for (sym, op) in [
            ("==", OpCode::Eq), ("!=", OpCode::Neq), ("<=", OpCode::Le), (">=", OpCode::Ge),
            ("<", OpCode::Lt), (">", OpCode::Gt),
        ] {
            if let Some((lhs, rhs)) = split_top_level_last(expr, sym) {
                self.compile_expr(lhs)?;
                self.compile_expr(rhs)?;
                self.instructions.push(op);
                return Ok(());
            }
        }

        // 2. Penjumlahan & Pengurangan
        if let Some((lhs, rhs)) = split_binary_last(expr, b'+') {
            self.compile_expr(lhs)?;
            self.compile_expr(rhs)?;
            self.instructions.push(OpCode::Add);
            return Ok(());
        }
        if let Some((lhs, rhs)) = split_binary_last(expr, b'-') {
            self.compile_expr(lhs)?;
            self.compile_expr(rhs)?;
            self.instructions.push(OpCode::Sub);
            return Ok(());
        }

        // 2.5 Penjumlahan berindeks berlaku untuk seluruh perkalian sesudahnya: 2 * sum[i < n] a[i] * b[i]
        if let Some((at, kind, inner, term)) = reducer(expr) {
            let before = expr[..at].trim();
            if before.is_empty() { return self.compile_reducer(kind, inner, term); }
            let (op, left) = match before.as_bytes()[before.len() - 1] { b'*' => (Some(OpCode::Mul), &before[..before.len() - 1]), b'/' => (Some(OpCode::Div), &before[..before.len() - 1]), b'-' if before.len() == 1 => (None, "-1"), _ => return Err("tulis tanda operasi di depan sum[...]".into()) };
            self.compile_expr(left)?;
            self.compile_reducer(kind, inner, term)?;
            self.instructions.push(op.unwrap_or(OpCode::Mul));
            return Ok(());
        }

        // 3. Perkalian, Pembagian, Modulo, MatMul
        // Bila ada %, urut kiri ke kanan seperti bahasa lain: i * 7 % 13 = (i * 7) % 13
        if split_binary_last(expr, b'%').is_some() {
            let last = [(b'*', OpCode::Mul), (b'/', OpCode::Div), (b'%', OpCode::Mod)].into_iter()
                .filter_map(|(c, op)| split_binary_last(expr, c).map(|(l, r)| (l, r, op))).max_by_key(|x| x.0.len());
            if let Some((lhs, rhs, op)) = last {
                self.compile_expr(lhs)?;
                self.compile_expr(rhs)?;
                self.instructions.push(op);
                return Ok(());
            }
        }
        if let Some((lhs, rhs)) = split_binary_last(expr, b'*') {
            self.compile_expr(lhs)?;
            self.compile_expr(rhs)?;
            self.instructions.push(OpCode::Mul);
            return Ok(());
        }
        if let Some((lhs, rhs)) = split_binary_last(expr, b'/') {
            self.compile_expr(lhs)?;
            self.compile_expr(rhs)?;
            self.instructions.push(OpCode::Div);
            return Ok(());
        }
        if let Some((lhs, rhs)) = split_binary_last(expr, b'%') {
            self.compile_expr(lhs)?;
            self.compile_expr(rhs)?;
            self.instructions.push(OpCode::Mod);
            return Ok(());
        }
        if let Some((lhs, rhs)) = split_top_level_last(expr, "@") {
            self.compile_expr(lhs)?;
            self.compile_expr(rhs)?;
            self.instructions.push(OpCode::MatMul);
            return Ok(());
        }

        // 3.5 Minus tunggal dan pangkat: -x^2 = -(x^2)
        if let Some(rest) = expr.strip_prefix('-') {
            let k = self.add_const(Value::Scalar(-1.0));
            self.instructions.push(OpCode::LoadConst(k));
            self.compile_expr(rest)?;
            self.instructions.push(OpCode::Mul);
            return Ok(());
        }
        if let Some(rest) = expr.strip_prefix('!') {
            self.compile_expr(rest)?;
            let (z, o) = (self.add_const(Value::Scalar(0.0)), self.add_const(Value::Scalar(1.0)));
            let j = self.instructions.len();
            self.instructions.extend([OpCode::JumpIfFalse(j + 3), OpCode::LoadConst(z), OpCode::Jump(j + 4), OpCode::LoadConst(o)]);
            return Ok(());
        }
        if split_top_level_first(expr, "**").is_some() { return Err("pangkat AXIRO ditulis ^, misalnya x^2".into()); }
        if let Some((lhs, rhs)) = split_top_level_first(expr, "^") {
            self.compile_expr(lhs)?;
            self.compile_expr(rhs)?;
            self.instructions.push(OpCode::CallNative { name: "pow".into(), arity: 2 });
            return Ok(());
        }

        // 3.7 Pengindeksan: x[i], x[i, j], x[a..b] (baris a sampai b - 1)
        if let Some((base, inner)) = split_index(expr) {
            if ["sum", "min", "max", "prod"].contains(&base) && index_spec(inner) && !self.var_slots.contains_key(base) { return Err(format!("{base}[{inner}] butuh suku sesudahnya; suku yang diawali tanda minus ditulis dalam kurung: {base}[{inner}] (-x)")); }
            let slot = self.var_slots.get(base).copied();
            let at = self.instructions.len();
            if slot.is_none() { self.compile_expr(base)?; }
            if let Some(sel) = self.compile_sel(inner, slot)? { self.instructions.push(OpCode::Slice { slot, sel }); return Ok(()); }
            self.instructions.truncate(at);
            if let Some(&slot) = self.var_slots.get(base) {
                let n = self.compile_ix(inner)?;
                self.instructions.push(OpCode::GetIndex { slot, n });
                return Ok(());
            }
            self.compile_expr(base)?;
            let n = self.compile_ix(inner)?;
            self.instructions.push(OpCode::CallNative { name: "get".into(), arity: n + 1 });
            return Ok(());
        }

        // 4. Member access & Method calls: `obj.method(args)`, `super().method(args)`, `obj.field`
        if let Some(dot) = find_top_level_last_dot(expr) {
            let receiver = expr[..dot].trim();
            let member = expr[dot + 1..].trim();

            if let Some(open) = member.find('(') {
                if member.ends_with(')') {
                    let mname = member[..open].trim().to_string();
                    let inner = member[open + 1..member.len() - 1].trim();
                    let args = split_top_level_args(inner);

                    if receiver == "super()" || receiver == "super" {
                        // Load `self` sebagai receiver untuk super call
                        let self_slot = *self.var_slots.get("self")
                            .ok_or("super() hanya bisa dipanggil di dalam method yang memiliki 'self'")?;
                        self.instructions.push(OpCode::LoadVar(self_slot));
                        for arg in &args {
                            self.compile_expr(arg)?;
                        }
                        self.instructions.push(OpCode::CallSuper { name: mname, arity: args.len() });
                        return Ok(());
                    }

                    self.compile_expr(receiver)?;
                    for arg in &args {
                        self.compile_expr(arg)?;
                    }
                    self.instructions.push(OpCode::CallMethod { name: mname, arity: args.len() });
                    return Ok(());
                }
            }

            // Field / Property access: `obj.field` atau `Car.wheels`
            self.compile_expr(receiver)?;
            self.instructions.push(OpCode::GetAttr(member.to_string()));
            return Ok(());
        }

        // 5. Built-in, Class Instantiation (`Car("Toyota")`), Custom Fn, Dynamic `cls(...)`, & Native Lib
        if let Some(open) = expr.find('(') {
            if expr.ends_with(')') {
                let fname = expr[..open].trim();
                let inner = expr[open + 1..expr.len() - 1].trim();
                let args = split_top_level_args(inner);

                match fname {
                    "relu" => { self.compile_expr(inner)?; self.instructions.push(OpCode::Relu); return Ok(()); }
                    "sigmoid" => { self.compile_expr(inner)?; self.instructions.push(OpCode::Sigmoid); return Ok(()); }
                    "param" => { self.compile_expr(inner)?; self.instructions.push(OpCode::Param); return Ok(()); }
                    "grad" => { self.compile_expr(inner)?; self.instructions.push(OpCode::Grad); return Ok(()); }
                    "item" => { self.compile_expr(inner)?; self.instructions.push(OpCode::Item); return Ok(()); }
                    "mse" => {
                        self.compile_expr(args[0])?;
                        self.compile_expr(args[1])?;
                        self.instructions.push(OpCode::Mse);
                        return Ok(());
                    }
                    "ridge_head" => {
                        if args.len() != 3 { return Err("Format: ridge_head(H, Y, log_lambda)".into()); }
                        for a in &args { self.compile_expr(a)?; }
                        self.instructions.push(OpCode::RidgeHead);
                        return Ok(());
                    }
                    "randn" if args.len() > 2 || args.iter().any(|a| a.parse::<usize>().is_err()) => {
                        for a in &args { self.compile_expr(a)?; }
                        for v in [0.0, 1.0] { let k = self.add_const(Value::Scalar(v)); self.instructions.push(OpCode::LoadConst(k)); }
                        self.instructions.push(OpCode::CallNative { name: "next_seed".into(), arity: 0 });
                        self.instructions.push(OpCode::CallNative { name: "rand_normal".into(), arity: args.len() + 3 });
                        return Ok(());
                    }
                    "randn" => {
                        if args.len() != 2 { return Err("randn(baris, kolom) atau randn(d1, d2, d3, ...)".into()); }
                        let r: usize = args[0].parse().map_err(|_| "Baris randn invalid")?;
                        let c: usize = args[1].parse().map_err(|_| "Kolom randn invalid")?;
                        self.instructions.push(OpCode::Randn(r, c));
                        return Ok(());
                    }
                    "tensor" => {
                        let br = inner.find('[').ok_or("Format: tensor(r, c, [..])")?;
                        let dims: Vec<&str> = inner[..br].split(',').map(|s| s.trim()).filter(|s| !s.is_empty()).collect();
                        let r: usize = dims[0].parse().map_err(|_| "Baris tensor invalid")?;
                        let c: usize = dims[1].parse().map_err(|_| "Kolom tensor invalid")?;
                        let nums: Result<Vec<f64>, _> = inner[br + 1..inner.len() - 1]
                            .split(',').map(|n| n.trim().parse::<f64>()).collect();
                        let idx = self.add_const(Value::Tensor(Tensor::from_vec(r, c, nums.map_err(|_| "Angka invalid")?)));
                        self.instructions.push(OpCode::LoadConst(idx));
                        return Ok(());
                    }
                    _ => {
                        if self.formulas.contains_key(fname) { return self.compile_formula(fname, &args); }
                        // Class constructor call: `Car("Toyota")`
                        if let Some(&class_id) = self.class_ids.get(fname) {
                            for arg in &args { self.compile_expr(arg)?; }
                            self.instructions.push(OpCode::NewObject { class_id, arity: args.len() });
                            return Ok(());
                        }
                        // Local variable holding a ClassRef (e.g. `cls("S")` inside `@classmethod`)
                        if let Some(&slot) = self.var_slots.get(fname) {
                            self.instructions.push(OpCode::LoadVar(slot));
                            for arg in &args { self.compile_expr(arg)?; }
                            self.instructions.push(OpCode::CallDynamic { arity: args.len() });
                            return Ok(());
                        }
                        // User-defined function
                        if let Some(meta) = self.functions.get(fname).cloned() {
                            if args.len() != meta.arity {
                                return Err(format!("Fungsi '{}' butuh {} argumen", fname, meta.arity));
                            }
                            for arg in args { self.compile_expr(arg)?; }
                            self.instructions.push(OpCode::Call {
                                entry: meta.entry, arity: meta.arity, num_locals: meta.num_locals,
                            });
                            return Ok(());
                        }
                        // get(x, i) pada variabel: tanpa menyalin x
                        if fname == "get" && args.len() >= 2 {
                            if let Some(&slot) = self.var_slots.get(args[0]) {
                                for arg in &args[1..] { self.compile_expr(arg)?; }
                                self.instructions.push(OpCode::GetIndex { slot, n: args.len() - 1 });
                                return Ok(());
                            }
                        }
                        // Argumen kedua solve_with(M, periksa) adalah nama fungsi
                        if crate::front::canonical(fname) == "solve_with" && args.len() >= 2 && is_name(args[1]) && !self.var_slots.contains_key(args[1]) {
                            self.compile_expr(args[0])?;
                            let k = self.add_const(Value::Str(args[1].to_string()));
                            self.instructions.push(OpCode::LoadConst(k));
                            for arg in &args[2..] { self.compile_expr(arg)?; }
                            self.instructions.push(OpCode::CallNative { name: "solve_with".into(), arity: args.len() });
                            return Ok(());
                        }
                        // External Native Library function
                        let arity = args.len();
                        for arg in args { self.compile_expr(arg)?; }
                        self.instructions.push(OpCode::CallNative { name: fname.to_string(), arity });
                        return Ok(());
                    }
                }
            }
        }

        // 6. Scalar literal
        if let Ok(num) = expr.parse::<f64>() {
            let idx = self.add_const(Value::Scalar(num));
            self.instructions.push(OpCode::LoadConst(idx));
            return Ok(());
        }

        // 7. Class reference by name (e.g. `Pizza` in `Pizza.small()`, `Car.wheels`)
        if let Some(&class_id) = self.class_ids.get(expr) {
            let idx = self.add_const(Value::ClassRef(class_id));
            self.instructions.push(OpCode::LoadConst(idx));
            return Ok(());
        }

        // 8. Local variable
        if let Some(&slot) = self.var_slots.get(expr) {
            self.instructions.push(OpCode::LoadVar(slot));
            return Ok(());
        }

        // Rumus tanpa kurung menjadi teks ekspresi untuk diff, integral, solve_ode, ...
        if let Some((_, body)) = self.formulas.get(expr).cloned() {
            let text = self.expand(&body, 0)?;
            let idx = self.add_const(Value::Str(text));
            self.instructions.push(OpCode::LoadConst(idx));
            return Ok(());
        }

        // 9. Konstanta bawaan
        if let Some(x) = match expr { "pi" => Some(std::f64::consts::PI), "true" => Some(1.0), "false" => Some(0.0), _ => None } {
            let idx = self.add_const(Value::Scalar(x));
            self.instructions.push(OpCode::LoadConst(idx));
            return Ok(());
        }

        for (w, ax) in [(" and ", "&"), (" or ", "|"), ("not ", "!")] {
            if expr.contains(w) { return Err(format!("'{}' bukan operator AXIRO; gunakan '{}'", w.trim(), ax)); }
        }
        Err(format!("Ekspresi atau variabel tidak dikenal: '{}'", expr))
    }
}

struct CallFrame {
    return_ip: usize,
    locals: Vec<Option<Value>>,
    active_class_id: Option<usize>,
    /// Jika pemanggilan ini adalah constructor (`__init__`), kembalikan Object(id) saat Return
    return_override: Option<Value>,
    /// Jika ini adalah `__str__` yang dipicu oleh `print(obj)`, cetak hasilnya saat Return
    print_on_return: bool,
    /// Jika ini adalah `@prop.setter`, buang return dummy saat Return
    discard_on_return: bool,
}

pub struct BytecodeVM {
    pub output_log: Vec<String>,
    pub plot_data: HashMap<String, Vec<(f64, f64)>>,
    pub registry: LibraryRegistry,
    /// Gambar dari blok `figure ... end` (teks JSON)
    pub figures: Vec<String>,
    /// Struktur tiap blok model yang terikat selama program berjalan
    pub advice: Vec<aml::advisor::Advice>,
    /// Blok figure yang sedang dibuka: judul dan perintahnya
    open_fig: Option<(String, Vec<String>)>,
    open_grid: Option<Vec<crate::grid::Item>>,
    entry: Option<(usize, Vec<Option<Value>>)>,
    result: Option<Value>,
    ip: usize,
    /// Batas waktu; hanya dipakai saat agen menguji program
    pub deadline: Option<std::time::Instant>,
    /// Dinyalakan tombol Stop untuk menghentikan program apa pun
    pub stop: Option<Arc<std::sync::atomic::AtomicBool>>,
    /// Hasil tiap `solve`: nama model dan isinya (paling banyak 60 terakhir)
    pub solves: Vec<(String, Arc<Record>)>,
}

impl BytecodeVM {
    pub fn new() -> Self {
        let mut registry = LibraryRegistry::new();
        registry.load_library(crate::metaheuristics::MetaheuristicsLib);
        registry.load_library(crate::gpu::GpuLib);
        registry.load_library(crate::cuda_backend::CudaLib);
        registry.load_library(crate::scientific::ScientificLib);
        registry.load_library(crate::io_lib::StdIoLib);
        registry.load_library(crate::jit::JitLib);
        registry.load_library(crate::oop::OopBenchLib);
        registry.load_library(crate::aml::AxiroEngineLib);
        registry.load_library(crate::control::ControlLib);
        registry.load_library(crate::grid::GridLib);
        registry.keep(&["ctrb", "obsv", "dlqr", "dlyap", "is_stable", "kalman", "margins", "place", "step_response"]);
        registry.load_library(crate::mathlib::MathLib);
        registry.load_library(crate::realtime::RealtimeLib);
        registry.load_library(crate::nd::NdLib);
        registry.load_library(crate::sim::SimLib);
        registry.load_library(crate::robot::RobotLib);
        crate::robot::clear();
        #[cfg(feature = "agent")]
        registry.load_library(crate::agent::AgentLib);
        Self {
            output_log: Vec::new(),
            plot_data: HashMap::new(),
            deadline: None,
            stop: None,
            solves: Vec::new(),
            registry,
            figures: Vec::new(),
            advice: Vec::new(),
            open_fig: None,
            open_grid: None,
            entry: None,
            result: None,
            ip: 0,
        }
    }

    /// Panggil satu fungsi pengguna pada mesin baru yang terpisah.
    pub fn call(&mut self, prog: &BytecodeProgram, name: &str, args: Vec<Value>) -> Result<Value, String> {
        let &(entry, arity, nl) = prog.entries.get(name).ok_or_else(|| format!("fungsi '{}' tidak ada", name))?;
        if args.len() != arity { return Err(format!("fungsi '{}' punya {} argumen, tetapi dipanggil dengan {}", name, arity, args.len())); }
        let mut vm = BytecodeVM::new();
        vm.stop = self.stop.clone();
        vm.deadline = self.deadline;
        let mut l: Vec<Option<Value>> = args.into_iter().map(Some).collect();
        l.resize(nl.max(arity), None);
        vm.entry = Some((entry, l));
        let r = vm.run(prog);
        self.output_log.append(&mut vm.output_log);
        r.map_err(|e| format!("{}(): {}", name, e))?;
        Ok(vm.result.take().unwrap_or(Value::Scalar(0.0)))
    }

    /// solve_with(M, periksa [, data [, batas_detik]])
    fn solve_with(&mut self, prog: &BytecodeProgram, a: &[Value]) -> Result<Value, String> {
        let u = "solve_with(Model, fungsi [, data [, batas_detik]])";
        let (Some(Value::Model(m)), Some(Value::Str(f))) = (a.first(), a.get(1)) else { return Err(format!("pemakaian: {}", u)) };
        let tl = match a.get(3) { None => 60.0, Some(Value::Scalar(t)) if *t > 0.0 => *t, _ => return Err(format!("pemakaian: {}", u)) };
        let mut ask = |s: Record| -> Result<Vec<String>, String> {
            let mut v = vec![Value::Record(Arc::new(s))];
            if let Some(d) = a.get(2) { v.push(d.clone()); }
            Ok(match self.call(prog, f, v)? { Value::Str(s) if s.trim().is_empty() => vec![], Value::Str(s) => vec![s], Value::List(l) => l.into_iter().map(|x| if let Value::Str(s) = x { Ok(s) } else { Err(format!("{}() harus mengembalikan teks kendala, daftar teks, \"stop\", atau 0", f)) }).collect::<Result<_, _>>()?, _ => vec![] })
        };
        let r = Arc::new(aml::solve_ext(m, "auto", tl, &mut aml::Ext { start: None, check: Some(&mut ask), gap: None })?);
        if self.solves.len() >= 60 { self.solves.remove(0); }
        self.solves.push((m.tpl.name.clone(), r.clone()));
        Ok(Value::Record(r))
    }

    /// Jalankan program; galat diberi nama berkas dan nomor baris asalnya.
    pub fn run(&mut self, prog: &BytecodeProgram) -> Result<(), String> {
        crate::mathlib::set_seed(12345);
        self.exec(prog).map_err(|e| match prog.lines.get(self.ip).and_then(|l| prog.origin.get(*l as usize)) { Some(o) => format!("{}: {}", o, e), None => e })
    }

    /// Tombol Stop ditekan, atau batas waktu uji habis.
    #[inline(always)]
    fn halted(&self) -> Result<(), String> {
        if self.stop.as_ref().is_some_and(|s| s.load(std::sync::atomic::Ordering::Relaxed)) { return Err("dihentikan pengguna".into()); }
        if self.deadline.is_some_and(|d| std::time::Instant::now() > d) { return Err("batas waktu uji habis; perulangan tidak selesai atau terlalu berat".into()); }
        Ok(())
    }
    fn exec(&mut self, prog: &BytecodeProgram) -> Result<(), String> {
        if self.entry.is_none() { self.output_log.extend(prog.warnings.iter().cloned()); }
        let mut stack: Vec<Value> = Vec::with_capacity(64);
        let mut locals: Vec<Option<Value>> = vec![None; prog.num_locals];
        let mut call_stack: Vec<CallFrame> = Vec::new();
        let mut active_class_id: Option<usize> = None;
        let mut arena = ObjectArena::new();
        let mut tape = Tape::new();
        let mut ip: usize = 0;
        if let Some((e, l)) = self.entry.take() {
            locals = l;
            ip = e;
            call_stack.push(CallFrame { return_ip: usize::MAX, locals: vec![], active_class_id: None, return_override: None, print_on_return: false, discard_on_return: false });
        }

        let mut fs = [0.0f64; 16];
        let mut pool: Vec<Vec<Option<Value>>> = Vec::new();
        while ip < prog.instructions.len() {
            let mut op = &prog.instructions[ip];
            if let OpCode::Loop { first, region } = op {
                if let Some(next) = crate::fastloop::run(region, &mut locals, &|| self.halted().is_err()) {
                    if next == usize::MAX { self.ip = ip; return Err(self.halted().err().unwrap_or_default()); }
                    if next != ip { ip = next; continue; }
                }
                op = first;
            }
            if let OpCode::Calc { first, code, next, free } = op {
                let v = if run_fx(code, &locals, &mut fs).is_some() { Some(Value::Scalar(fs[0])) } else { crate::lane::value(code, &mut locals, free) };
                if let Some(v) = v { stack.push(v); for s in free { locals[*s] = None; } ip = *next; continue; }
                op = first;
            }
            if let OpCode::Reduce { first, code, kind, next, free } = op {
                if let Some(v) = crate::lane::total(*kind, code, &locals) { stack.push(Value::Scalar(v)); for s in free { locals[*s] = None; } ip = *next; continue; }
                op = first;
            }
            if let OpCode::Fused { first, code, end, next, free } = op {
                if run_fx(code, &locals, &mut fs).is_some() {
                    let done = match *end {
                        FEnd::JumpIfFalse(t) => { ip = if fs[0] != 0.0 { *next } else { t }; true }
                        FEnd::Store(v) => match locals.get_mut(v) { Some(Some(Value::Scalar(x))) => { *x = fs[0]; true } Some(c) => { *c = Some(Value::Scalar(fs[0])); true } None => false },
                        FEnd::Set(v, n) => match locals.get_mut(v) { Some(Some(Value::Tensor(t))) => match at(t.rows, t.cols, t.data.len(), &fs[..n]) { Some(k) => { t.data[k] = fs[n]; true } None => false }, _ => false },
                    };
                    if done { if !matches!(end, FEnd::JumpIfFalse(_)) { if *next <= ip { self.halted()?; } ip = *next; } continue; }
                } else if let FEnd::Store(v) = *end {
                    let mut old = free.clone();
                    old.push(v);
                    if let Some(x) = crate::lane::value(code, &mut locals, &old) {
                        for s in free { locals[*s] = None; }
                        if v >= locals.len() { locals.resize(v + 1, None); }
                        locals[v] = Some(x);
                        if *next <= ip { self.halted()?; }
                        ip = *next;
                        continue;
                    }
                }
                op = first;
            }
            self.ip = ip;
            match op {
                OpCode::Fused { .. } | OpCode::Loop { .. } | OpCode::Calc { .. } | OpCode::Reduce { .. } => unreachable!(),
                OpCode::TakeVar(slot) => { let v = locals.get_mut(*slot).and_then(|v| v.take()).ok_or("Variabel belum diinisialisasi")?; stack.push(v); }
                OpCode::FigBegin => match stack.pop() {
                    Some(Value::Str(s)) => self.open_fig = Some((s, Vec::new())),
                    _ => return Err("judul figure atau scene harus teks".into()),
                },
                OpCode::GridBegin => self.open_grid = Some(vec![]),
                OpCode::GridEnd => { let g = self.open_grid.take().ok_or("'end' grid tanpa pembuka")?; let v = crate::grid::pack(g); crate::grid::case(&v)?; stack.push(v); }
                OpCode::Fig { cmd, npos, opts } if self.open_grid.is_some() => {
                    let at = stack.len().checked_sub(npos + opts.len()).ok_or("Stack underflow")?;
                    let mut vals = stack.split_off(at);
                    let o = opts.iter().cloned().zip(vals.split_off(*npos)).collect();
                    self.open_grid.as_mut().unwrap().push((cmd.clone(), vals, o));
                }
                OpCode::Fig { cmd, npos, opts } => {
                    let mut o = String::from("{\"k\":");
                    json_str(cmd, &mut o);
                    let at = stack.len().checked_sub(npos + opts.len()).ok_or("Stack underflow")?;
                    let vals: Vec<Value> = stack.split_off(at).into_iter().map(|v| match v { Value::Var(id) => Value::Tensor(tape.nodes[id].val.clone()), v => v }).collect();
                    let mut vals = vals;
                    let mut npos = *npos;
                    if cmd == "blocks" {
                        let sym = match vals.get(1) { Some(Value::Str(s)) if npos > 1 && s == "symbol" => true, None => false, _ if npos < 2 => false, _ => return Err("blocks: pakai blocks D atau blocks D, \"symbol\"".into()) };
                        let l = crate::control::scheme(vals.first().ok_or("blocks: diagram belum diberikan")?, sym).map_err(|e| format!("blocks: {}", e))?;
                        vals.splice(..npos, [Value::List(l.into_iter().map(Value::Str).collect())]);
                        npos = 1;
                    }
                    let npos = &npos;
                    o.push_str(",\"a\":[");
                    for (i, v) in vals[..*npos].iter().enumerate() { if i > 0 { o.push(','); } json(v, &mut o).map_err(|e| format!("{}: {}", cmd, e))?; }
                    o.push_str("],\"o\":{");
                    for (i, (n, v)) in opts.iter().zip(&vals[*npos..]).enumerate() { if i > 0 { o.push(','); } json_str(n, &mut o); o.push(':'); json(v, &mut o).map_err(|e| format!("{}: {}", cmd, e))?; }
                    o.push_str("}}");
                    self.open_fig.as_mut().ok_or("perintah gambar di luar blok figure")?.1.push(o);
                }
                OpCode::FigEnd => {
                    let (t, c) = self.open_fig.take().ok_or("'end' figure tanpa pembuka")?;
                    let mut o = String::from("{\"title\":");
                    json_str(&t, &mut o);
                    o.push_str(&format!(",\"items\":[{}]}}", c.join(",")));
                    self.figures.push(o);
                }
                OpCode::SceneEnd => {
                    let (t, c) = self.open_fig.take().ok_or("'end' scene tanpa pembuka")?;
                    let mut o = String::from("{\"title\":");
                    json_str(&t, &mut o);
                    o.push_str(&format!(",\"items\":[{}]}}", c.join(",")));
                    crate::sim::open(&o).map_err(|e| format!("scene: {e}"))?;
                }
                OpCode::LenOf(slot) => match locals.get(*slot) {
                    Some(Some(Value::List(v))) => stack.push(Value::Scalar(v.len() as f64)),
                    Some(Some(Value::Tensor(t))) => stack.push(Value::Scalar(t.data.len() as f64)),
                    Some(Some(Value::Nd(t))) => stack.push(Value::Scalar(t.data.len() as f64)),
                    _ => return Err("for ... in butuh daftar [...], tensor, atau rentang a..b".into()),
                },
                OpCode::GetIndex { slot, n } => {
                    let mut few = [0.0; 4];
                    let mut many = vec![0.0; if *n > 4 { *n } else { 0 }];
                    let ix: &mut [f64] = if *n > 4 { &mut many } else { &mut few };
                    let base = stack.len().checked_sub(*n).ok_or("Stack underflow")?;
                    if stack[base..].iter().any(|v| !matches!(v, Value::Scalar(_))) {
                        // Indeks berupa daftar: x[baris], x[[0, 2], j]
                        let vals = stack.split_off(base);
                        let v = locals.get(*slot).and_then(|v| v.as_ref()).ok_or("Variabel belum diinisialisasi")?;
                        stack.push(slice_value(v, &vec![SelKind::Item; *n], &vals)?);
                        continue;
                    }
                    for k in (0..*n).rev() { ix[k] = match stack.pop() { Some(Value::Scalar(v)) => v, _ => return Err("indeks harus angka".into()) }; }
                    let v = locals.get(*slot).and_then(|v| v.as_ref()).ok_or("Variabel belum diinisialisasi")?;
                    stack.push(index_value(v, &ix[..*n])?);
                }
                OpCode::SetIndex { slot, n } => {
                    let val = stack.pop().ok_or("Stack underflow")?;
                    let mut few = [0.0; 4];
                    let mut many = vec![0.0; if *n > 4 { *n } else { 0 }];
                    let ix: &mut [f64] = if *n > 4 { &mut many } else { &mut few };
                    let base = stack.len().checked_sub(*n).ok_or("Stack underflow")?;
                    if stack[base..].iter().any(|v| !matches!(v, Value::Scalar(_))) || (matches!(val, Value::Tensor(_) | Value::Nd(_)) && !matches!(locals.get(*slot), Some(Some(Value::List(_))))) {
                        let vals = stack.split_off(base);
                        let v = locals.get_mut(*slot).and_then(|v| v.as_mut()).ok_or("Variabel belum diinisialisasi")?;
                        set_slice(v, &vec![SelKind::Item; *n], &vals, &val)?;
                        continue;
                    }
                    for k in (0..*n).rev() { ix[k] = match stack.pop() { Some(Value::Scalar(v)) => v, _ => return Err("indeks harus angka".into()) }; }
                    let v = locals.get_mut(*slot).and_then(|v| v.as_mut()).ok_or("Variabel belum diinisialisasi")?;
                    set_value(v, &ix[..*n], val)?;
                }
                OpCode::Slice { slot, sel } => {
                    let k = stack.len().checked_sub(sel.iter().map(|s| s.arity()).sum()).ok_or("Stack underflow")?;
                    let vals = stack.split_off(k);
                    let r = match slot { Some(s) => slice_value(locals.get(*s).and_then(|v| v.as_ref()).ok_or("Variabel belum diinisialisasi")?, sel, &vals)?, None => slice_value(&stack.pop().ok_or("Stack underflow")?, sel, &vals)? };
                    stack.push(r);
                }
                OpCode::SetSlice { slot, sel } => {
                    let x = stack.pop().ok_or("Stack underflow")?;
                    let k = stack.len().checked_sub(sel.iter().map(|s| s.arity()).sum()).ok_or("Stack underflow")?;
                    let vals = stack.split_off(k);
                    let v = locals.get_mut(*slot).and_then(|v| v.as_mut()).ok_or("Variabel belum diinisialisasi")?;
                    match (&*v, sel.as_slice()) {
                        (Value::List(l), [SelKind::Item]) if !l.is_empty() => match &vals[0] { Value::Scalar(i) => set_value(v, &[*i], x)?, _ => return Err("daftar hanya dapat diisi satu per satu".into()) },
                        _ => set_slice(v, sel, &vals, &x)?,
                    }
                }
                OpCode::EndOf { slot, k, n, last, flat } => {
                    let d = match locals.get(*slot) {
                        Some(Some(Value::Tensor(t))) => if *flat { t.data.len() } else { nd::frame(&[t.rows, t.cols], *n)?[*k] },
                        Some(Some(Value::Nd(t))) => if *flat { t.data.len() } else { nd::frame(&t.dims, *n)?[*k] },
                        Some(Some(Value::List(l))) => l.len(),
                        _ => return Err("'end' butuh array, matriks, atau daftar".into()),
                    };
                    stack.push(Value::Scalar(d as f64 - *last as u8 as f64));
                }
                OpCode::LoadConst(idx) => stack.push(prog.constants[*idx].clone()),
                OpCode::LoadVar(slot) => {
                    let val = locals.get(*slot).and_then(|v| v.as_ref()).ok_or("Variabel belum diinisialisasi")?.clone();
                    stack.push(val);
                }
                OpCode::StoreVar(slot) => {
                    let val = stack.pop().ok_or("Stack underflow")?;
                    if *slot >= locals.len() { locals.resize(*slot + 1, None); }
                    locals[*slot] = Some(val);
                }
                OpCode::Pop => { let _ = stack.pop(); }
                OpCode::BuildDiagram { tpl, slots } => {
                    let mut vals = vec![];
                    for (n, s) in tpl.captures.iter().zip(slots) { vals.push(match locals.get(*s).and_then(|v| v.clone()).ok_or_else(|| format!("diagram {}: variabel '{}' belum diisi", tpl.name, n))? { Value::Var(id) => Value::Tensor(tape.nodes[id].val.clone()), v => v }); }
                    stack.push(crate::control::from_diagram(tpl, vals)?);
                }
                OpCode::BuildSystem { tpl, slots } => {
                    let mut vals = vec![];
                    for (n, s) in tpl.captures.iter().zip(slots) { vals.push(match locals.get(*s).and_then(|v| v.clone()).ok_or_else(|| format!("system {}: variabel '{}' belum diisi", tpl.name, n))? { Value::Var(id) => Value::Tensor(tape.nodes[id].val.clone()), v => v }); }
                    stack.push(crate::control::from_sys(&crate::control::sys::bind(tpl, vals)?));
                }
                OpCode::BuildModel { tpl, slots } => {
                    let mut vals = Vec::with_capacity(slots.len());
                    for (n, s) in tpl.captures.iter().zip(slots) {
                        let v = locals.get(*s).and_then(|v| v.clone())
                            .ok_or_else(|| format!("model {}: variabel '{}' belum diinisialisasi", tpl.name, n))?;
                        vals.push(match v { Value::Var(id) => Value::Tensor(tape.nodes[id].val.clone()), v => v });
                    }
                    let v = aml::bind(tpl, vals)?;
                    // Penasihat solver: cukup sekali per nama model agar perulangan MPC tidak melambat
                    if let Value::Model(m) = &v { if !self.advice.iter().any(|a| a.name == m.tpl.name) { if let Ok(a) = aml::advisor::analyze(m) { for w in a.warnings.iter().filter(|w| w.contains("tidak punya anggota")) { self.output_log.push(format!("[Peringatan] model {}: {}", a.name, w)); } self.advice.push(a); } } }
                    stack.push(v);
                }
                OpCode::RidgeHead => {
                    let mut id = [0usize; 3];
                    for k in (0..3).rev() {
                        id[k] = match stack.pop().ok_or("Stack underflow")? {
                            Value::Var(i) => i,
                            Value::Tensor(t) => tape.leaf(t),
                            Value::Scalar(v) => tape.leaf(Tensor::from_vec(1, 1, vec![v])),
                            _ => return Err("ridge_head(H, Y, log_lambda) butuh Var/Tensor/Scalar".into()),
                        };
                    }
                    stack.push(Value::Var(tape.ridge_head(id[0], id[1], id[2])?));
                }
                OpCode::Raise => {
                    let val = stack.pop().ok_or("Stack underflow")?;
                    let msg = match val {
                        Value::Str(s) => s,
                        Value::Scalar(n) => format!("{}", n),
                        other => format!("{:?}", other),
                    };
                    return Err(format!("Exception: {}", msg));
                }
                OpCode::BuildList(n) => {
                    let mut items = vec![Value::Scalar(0.0); *n];
                    for i in (0..*n).rev() {
                        items[i] = stack.pop().ok_or("Stack underflow pada BuildList")?;
                    }
                    stack.push(Value::List(items.into()));
                }
                OpCode::IterLen => match stack.pop().ok_or("Stack underflow")? {
                    Value::List(v) => stack.push(Value::Scalar(v.len() as f64)),
                    _ => return Err("Iterator hanya mendukung List [...]".into()),
                },
                OpCode::IterGet => {
                    let idx = match stack.pop().ok_or("Stack underflow")? {
                        Value::Scalar(v) => v as usize,
                        _ => return Err("Index iterator harus angka".into()),
                    };
                    match stack.pop().ok_or("Stack underflow")? {
                        Value::List(v) => {
                            let item = v.get(idx).cloned().ok_or("Index list out of bounds")?;
                            stack.push(item);
                        }
                        _ => return Err("IterGet membutuhkan List".into()),
                    }
                }
                OpCode::Randn(r, c) => stack.push(Value::Tensor(Tensor::randn(*r, *c, crate::mathlib::next_seed()))),
                OpCode::ZeroTape => tape.clear(),
                OpCode::Param => match stack.pop().ok_or("Stack underflow")? {
                    Value::Tensor(t) => stack.push(Value::Var(tape.leaf(t))),
                    Value::Var(id) => stack.push(Value::Var(id)),
                    Value::Nd(_) => return Err("param() baru mendukung matriks 2 dimensi".into()),
                    _ => return Err("param() membutuhkan Tensor".into()),
                },
                OpCode::Mse => {
                    let target = stack.pop().ok_or("Stack underflow")?;
                    let pred = stack.pop().ok_or("Stack underflow")?;
                    match (pred, target) {
                        (Value::Var(p), Value::Var(t)) => stack.push(Value::Var(tape.mse(p, t))),
                        (Value::Var(p), Value::Tensor(t)) => {
                            let tid = tape.leaf(t);
                            stack.push(Value::Var(tape.mse(p, tid)));
                        }
                        (Value::Tensor(p), Value::Tensor(t)) => stack.push(Value::Scalar(p.mse(&t))),
                        _ => return Err("Tipe tidak cocok untuk mse()".into()),
                    }
                }
                OpCode::Backward => match stack.pop().ok_or("Stack underflow")? {
                    Value::Var(id) => {
                        if tape.nodes[id].val.data.len() != 1 { return Err("backward() butuh nilai tunggal, misalnya hasil mse(), sum(), atau cross_entropy()".into()); }
                        tape.backward(id)
                    }
                    _ => return Err("backward() membutuhkan Var hasil operasi param()".into()),
                },
                OpCode::Grad => match stack.pop().ok_or("Stack underflow")? {
                    Value::Var(id) => stack.push(Value::Tensor(tape.nodes[id].grad.clone())),
                    _ => return Err("grad() membutuhkan Var".into()),
                },
                OpCode::Item => match stack.pop().ok_or("Stack underflow")? {
                    Value::Var(id) => stack.push(Value::Scalar(tape.nodes[id].val.data[0])),
                    Value::Tensor(t) => stack.push(Value::Scalar(t.data[0])),
                    Value::Scalar(s) => stack.push(Value::Scalar(s)),
                    _ => return Err("item() hanya mendukung Var/Tensor/Scalar".into()),
                },
                OpCode::MatMul => {
                    let b = crate::autodiff::column(stack.pop().ok_or("Stack underflow")?);
                    let a = crate::autodiff::column(stack.pop().ok_or("Stack underflow")?);
                    if matches!(a, Value::Nd(_)) || matches!(b, Value::Nd(_)) {
                        let (Some(x), Some(y)) = (Nd::of(&a), Nd::of(&b)) else { return Err("'@' antara array N-dimensi dan param() belum didukung".into()) };
                        stack.push(nd::matmul(&x, &y)?.value());
                        ip += 1;
                        continue;
                    }
                    let dim = |v: &Value| match v { Value::Tensor(t) => Some((t.rows, t.cols)), Value::Var(i) => tape.nodes.get(*i).map(|n| (n.val.rows, n.val.cols)), _ => None };
                    if let (Some(p), Some(q)) = (dim(&a), dim(&b)) {
                        if p.1 != q.0 { return Err(format!("ukuran tidak cocok untuk '@': {}x{} @ {}x{}", p.0, p.1, q.0, q.1)); }
                    }
                    match (a, b) {
                        (Value::Tensor(ta), Value::Tensor(tb)) => stack.push(Value::Tensor(ta.matmul(&tb))),
                        (Value::Var(ia), Value::Var(ib)) => stack.push(Value::Var(tape.matmul(ia, ib))),
                        (Value::Tensor(ta), Value::Var(ib)) => {
                            let ia = tape.leaf(ta);
                            stack.push(Value::Var(tape.matmul(ia, ib)));
                        }
                        (Value::Var(ia), Value::Tensor(tb)) => {
                            let ib = tape.leaf(tb);
                            stack.push(Value::Var(tape.matmul(ia, ib)));
                        }
                        _ => return Err("Operator '@' hanya untuk Tensor/Var".into()),
                    }
                }
                OpCode::Add | OpCode::Sub | OpCode::Mul | OpCode::Div => {
                    let b = stack.pop().ok_or("Stack underflow")?;
                    let a = stack.pop().ok_or("Stack underflow")?;
                    // Operator Overloading Dunder Methods pada Object (`__add__`, `__sub__`, `__mul__`, `__div__`)
                    if let Value::Object(obj_id) = a {
                        let dunder = match op {
                            OpCode::Add => "__add__",
                            OpCode::Sub => "__sub__",
                            OpCode::Mul => "__mul__",
                            OpCode::Div => "__div__",
                            _ => unreachable!(),
                        };
                        let cid = arena.objects[obj_id].class_id;
                        if let Some(mdef) = prog.classes[cid].methods.get(dunder) {
                            let mut fn_locals = vec![None; mdef.num_locals.max(2)];
                            fn_locals[0] = Some(Value::Object(obj_id));
                            fn_locals[1] = Some(b);
                            let prev_locals = std::mem::replace(&mut locals, fn_locals);
                            let prev_cls = active_class_id.replace(mdef.owner_class_id);
                            call_stack.push(CallFrame {
                                return_ip: ip + 1,
                                locals: prev_locals,
                                active_class_id: prev_cls,
                                return_override: None,
                                print_on_return: false,
                                discard_on_return: false,
                            });
                            ip = mdef.entry;
                            continue;
                        }
                        return Err(format!("Class '{}' tidak mendefinisikan {}", prog.classes[cid].name, dunder));
                    }

                    match (op, a, b) {
                        (OpCode::Add, Value::Scalar(x), Value::Scalar(y)) => stack.push(Value::Scalar(x + y)),
                        (OpCode::Add, Value::Tensor(x), Value::Tensor(y)) if x.data.len() == y.data.len() => stack.push(Value::Tensor(x.add(&y))),
                        (OpCode::Add, Value::Var(ia), Value::Var(ib)) if tape.same(ia, ib) => stack.push(Value::Var(tape.add(ia, ib))),
                        (OpCode::Add, Value::Str(s1), Value::Str(s2)) => stack.push(Value::Str(format!("{}{}", s1, s2))),
                        (OpCode::Add, Value::Str(s), Value::Scalar(n)) => {
                            if (n.fract()).abs() < 1e-12 {
                                stack.push(Value::Str(format!("{}{}", s, n as i64)));
                            } else {
                                stack.push(Value::Str(format!("{}{:.6}", s, n)));
                            }
                        }
                        (OpCode::Add, Value::Str(s), v @ (Value::Tensor(_) | Value::Nd(_) | Value::Record(_) | Value::Model(_))) =>
                            stack.push(Value::Str(format!("{}{}", s, aml::show(&v)))),
                        (OpCode::Add, Value::Scalar(n), Value::Str(s)) => stack.push(Value::Str(format!("{}{}", n, s))),
                        (OpCode::Sub, Value::Scalar(x), Value::Scalar(y)) => stack.push(Value::Scalar(x - y)),
                        (OpCode::Sub, Value::Tensor(x), Value::Tensor(y)) if x.data.len() == y.data.len() => stack.push(Value::Tensor(x.sub(&y))),
                        (OpCode::Sub, Value::Var(ia), Value::Var(ib)) if tape.same(ia, ib) => stack.push(Value::Var(tape.sub(ia, ib))),
                        (OpCode::Mul, Value::Scalar(x), Value::Scalar(y)) => stack.push(Value::Scalar(x * y)),
                        (OpCode::Mul, Value::Scalar(s), Value::Tensor(mut t))
                        | (OpCode::Mul, Value::Tensor(mut t), Value::Scalar(s)) => {
                            for v in &mut t.data { *v *= s; }
                            stack.push(Value::Tensor(t));
                        }
                        (OpCode::Div, Value::Scalar(x), Value::Scalar(y)) => stack.push(Value::Scalar(x / y)),
                        (_, a, b) if matches!(a, Value::Nd(_)) || matches!(b, Value::Nd(_)) => {
                            let (Some(x), Some(y)) = (Nd::of(&a), Nd::of(&b)) else { return Err("operator antara array N-dimensi dan tipe ini belum didukung".into()) };
                            let f: fn(f64, f64) -> f64 = match op { OpCode::Add => |p, q| p + q, OpCode::Sub => |p, q| p - q, OpCode::Mul => |p, q| p * q, _ => |p, q| p / q };
                            stack.push(nd::bin(&x, &y, f)?.value());
                        }
                        (_, a, b) => { let k = match op { OpCode::Add => 0, OpCode::Sub => 1, OpCode::Mul => 2, _ => 3 }; stack.push(tape.arith(k, a, b)?) }
                    }
                }
                OpCode::Mod => {
                    let b = stack.pop().ok_or("Stack underflow")?;
                    let a = stack.pop().ok_or("Stack underflow")?;
                    match (a, b) {
                        (Value::Scalar(x), Value::Scalar(y)) => stack.push(Value::Scalar(x % y)),
                        _ => return Err("Operator '%' hanya untuk Scalar".into()),
                    }
                }
                OpCode::Relu => match stack.pop().ok_or("Stack underflow")? {
                    Value::Var(id) => stack.push(Value::Var(tape.relu(id))),
                    Value::Tensor(t) => stack.push(Value::Tensor(t.relu())),
                    Value::Scalar(v) => stack.push(Value::Scalar(v.max(0.0))),
                    _ => return Err("relu() tidak mendukung tipe ini".into()),
                },
                OpCode::Sigmoid => match stack.pop().ok_or("Stack underflow")? {
                    Value::Var(id) => stack.push(Value::Var(tape.sigmoid(id))),
                    Value::Tensor(t) => stack.push(Value::Tensor(t.sigmoid())),
                    Value::Scalar(v) => stack.push(Value::Scalar(1.0 / (1.0 + (-v).exp()))),
                    _ => return Err("sigmoid() tidak mendukung tipe ini".into()),
                },
                OpCode::Lt | OpCode::Gt | OpCode::Le | OpCode::Ge | OpCode::Eq | OpCode::Neq => {
                    let b = stack.pop().ok_or("Stack underflow")?;
                    let a = stack.pop().ok_or("Stack underflow")?;
                    if matches!(op, OpCode::Eq) {
                        if let Value::Object(obj_id) = a {
                            let cid = arena.objects[obj_id].class_id;
                            if let Some(mdef) = prog.classes[cid].methods.get("__eq__") {
                                let mut fn_locals = vec![None; mdef.num_locals.max(2)];
                                fn_locals[0] = Some(Value::Object(obj_id));
                                fn_locals[1] = Some(b);
                                let prev_locals = std::mem::replace(&mut locals, fn_locals);
                                let prev_cls = active_class_id.replace(mdef.owner_class_id);
                                call_stack.push(CallFrame {
                                    return_ip: ip + 1,
                                    locals: prev_locals,
                                    active_class_id: prev_cls,
                                    return_override: None,
                                    print_on_return: false,
                                    discard_on_return: false,
                                });
                                ip = mdef.entry;
                                continue;
                            }
                        }
                        if let (Value::Str(s1), Value::Str(s2)) = (&a, &b) {
                            stack.push(Value::Scalar(if s1 == s2 { 1.0 } else { 0.0 }));
                            ip += 1;
                            continue;
                        }
                    }
                    let (x, y) = match (a, b) {
                        (Value::Scalar(x), Value::Scalar(y)) => (x, y),
                        _ => return Err("Perbandingan membutuhkan Scalar atau String".into()),
                    };
                    let res = match op {
                        OpCode::Lt => x < y,
                        OpCode::Gt => x > y,
                        OpCode::Le => x <= y,
                        OpCode::Ge => x >= y,
                        OpCode::Eq => (x - y).abs() < 1e-12,
                        OpCode::Neq => (x - y).abs() >= 1e-12,
                        _ => unreachable!(),
                    };
                    stack.push(Value::Scalar(if res { 1.0 } else { 0.0 }));
                }
                OpCode::Jump(target) => { self.halted()?; ip = *target; continue; }
                OpCode::JumpIfFalse(target) => {
                    let cond = stack.pop().ok_or("Stack underflow")?;
                    if !cond.is_truthy() { ip = *target; continue; }
                }
                // ===========================================================
                // ZERO-GC OOP EXECUTION
                // ===========================================================
                OpCode::NewObject { class_id, arity } => {
                    let mut args = vec![Value::Scalar(0.0); *arity];
                    for i in (0..*arity).rev() {
                        args[i] = stack.pop().ok_or("Argumen constructor kurang")?;
                    }
                    let cdef = &prog.classes[*class_id];
                    if cdef.is_abstract {
                        return Err(format!("TypeError: Cannot instantiate abstract class '{}'", cdef.name));
                    }
                    let obj_id = arena.alloc(*class_id, cdef.field_slots.len());
                    let ctor = cdef.methods.get("__init__").or_else(|| cdef.methods.get("init"));
                    if let Some(mdef) = ctor {
                        if args.len() + 1 != mdef.arity {
                            return Err(format!(
                                "Constructor '{}' butuh {} argumen, diberikan {}",
                                cdef.name,
                                mdef.arity.saturating_sub(1),
                                args.len()
                            ));
                        }
                        let mut fn_locals = vec![None; mdef.num_locals];
                        fn_locals[0] = Some(Value::Object(obj_id));
                        for (i, v) in args.into_iter().enumerate() {
                            fn_locals[i + 1] = Some(v);
                        }
                        let prev_locals = std::mem::replace(&mut locals, fn_locals);
                        let prev_cls = active_class_id.replace(mdef.owner_class_id);
                        call_stack.push(CallFrame {
                            return_ip: ip + 1,
                            locals: prev_locals,
                            active_class_id: prev_cls,
                            return_override: Some(Value::Object(obj_id)),
                            print_on_return: false,
                            discard_on_return: false,
                        });
                        ip = mdef.entry;
                        continue;
                    } else {
                        stack.push(Value::Object(obj_id));
                    }
                }
                OpCode::CallDynamic { arity } => {
                    let mut args = vec![Value::Scalar(0.0); *arity];
                    for i in (0..*arity).rev() {
                        args[i] = stack.pop().ok_or("Argumen kurang")?;
                    }
                    let target = stack.pop().ok_or("Stack underflow")?;
                    match target {
                        Value::ClassRef(class_id) => {
                            let cdef = &prog.classes[class_id];
                            if cdef.is_abstract {
                                return Err(format!("TypeError: Cannot instantiate abstract class '{}'", cdef.name));
                            }
                            let obj_id = arena.alloc(class_id, cdef.field_slots.len());
                            let ctor = cdef.methods.get("__init__").or_else(|| cdef.methods.get("init"));
                            if let Some(mdef) = ctor {
                                let mut fn_locals = vec![None; mdef.num_locals];
                                fn_locals[0] = Some(Value::Object(obj_id));
                                for (i, v) in args.into_iter().enumerate() {
                                    fn_locals[i + 1] = Some(v);
                                }
                                let prev_locals = std::mem::replace(&mut locals, fn_locals);
                                let prev_cls = active_class_id.replace(mdef.owner_class_id);
                                call_stack.push(CallFrame {
                                    return_ip: ip + 1,
                                    locals: prev_locals,
                                    active_class_id: prev_cls,
                                    return_override: Some(Value::Object(obj_id)),
                                    print_on_return: false,
                                    discard_on_return: false,
                                });
                                ip = mdef.entry;
                                continue;
                            } else {
                                stack.push(Value::Object(obj_id));
                            }
                        }
                        _ => return Err("Target bukan callable class".into()),
                    }
                }
                OpCode::GetAttr(field) => {
                    let receiver = stack.pop().ok_or("Stack underflow")?;
                    match receiver {
                        Value::Object(obj_id) => {
                            let cid = arena.objects[obj_id].class_id;
                            let cdef = &prog.classes[cid];

                            // Enkapsulasi: blokir akses private field `__xxx` dari luar kelas
                            if field.starts_with("__") {
                                let allowed = active_class_id
                                    .map(|cur| cdef.mro.contains(&cur))
                                    .unwrap_or(false);
                                if !allowed {
                                    return Err(format!(
                                        "AttributeError: private field '{}' of class '{}' cannot be accessed from outside",
                                        field, cdef.name
                                    ));
                                }
                            }

                            // 1. Cek @property getter
                            if let Some(getter) = cdef.prop_getters.get(field) {
                                let mut fn_locals = vec![None; getter.num_locals.max(1)];
                                fn_locals[0] = Some(Value::Object(obj_id));
                                let prev_locals = std::mem::replace(&mut locals, fn_locals);
                                let prev_cls = active_class_id.replace(getter.owner_class_id);
                                call_stack.push(CallFrame {
                                    return_ip: ip + 1,
                                    locals: prev_locals,
                                    active_class_id: prev_cls,
                                    return_override: None,
                                    print_on_return: false,
                                    discard_on_return: false,
                                });
                                ip = getter.entry;
                                continue;
                            }

                            // 2. Cek fixed-offset flat slot (O(1))
                            if let Some(&slot) = cdef.field_slots.get(field) {
                                stack.push(arena.objects[obj_id].fields[slot].clone());
                            } else if let Some(val) = arena.objects[obj_id].extra_fields.get(field) {
                                stack.push(val.clone());
                            } else if let Some(val) = cdef.class_attrs.get(field) {
                                // 3. Shared class attribute (e.g. `car1.wheels`)
                                stack.push(val.clone());
                            } else {
                                return Err(format!("AttributeError: '{}' object has no attribute '{}'", cdef.name, field));
                            }
                        }
                        Value::ClassRef(cid) => {
                            let cdef = &prog.classes[cid];
                            if field == "__mro__" {
                                let mro_str: Vec<String> = cdef.mro.iter().map(|&id| prog.classes[id].name.clone()).collect();
                                stack.push(Value::Str(format!("{:?}", mro_str)));
                            } else if let Some(val) = cdef.class_attrs.get(field) {
                                stack.push(val.clone());
                            } else {
                                return Err(format!("AttributeError: class '{}' has no attribute '{}'", cdef.name, field));
                            }
                        }
                        Value::Record(r) => stack.push(r.get(field)?),
                        _ => return Err(format!("Tidak dapat mengakses atribut '{}' pada tipe bukan objek", field)),
                    }
                }
                OpCode::SetAttr(field) => {
                    let val = stack.pop().ok_or("Stack underflow")?;
                    let receiver = stack.pop().ok_or("Stack underflow")?;
                    match receiver {
                        Value::Object(obj_id) => {
                            let cid = arena.objects[obj_id].class_id;
                            let cdef = &prog.classes[cid];

                            if field.starts_with("__") {
                                let allowed = active_class_id
                                    .map(|cur| cdef.mro.contains(&cur))
                                    .unwrap_or(false);
                                if !allowed {
                                    return Err(format!(
                                        "AttributeError: cannot modify private field '{}' of class '{}' from outside",
                                        field, cdef.name
                                    ));
                                }
                            }

                            // 1. Cek @prop.setter
                            if let Some(setter) = cdef.prop_setters.get(field) {
                                let mut fn_locals = vec![None; setter.num_locals.max(2)];
                                fn_locals[0] = Some(Value::Object(obj_id));
                                fn_locals[1] = Some(val);
                                let prev_locals = std::mem::replace(&mut locals, fn_locals);
                                let prev_cls = active_class_id.replace(setter.owner_class_id);
                                call_stack.push(CallFrame {
                                    return_ip: ip + 1,
                                    locals: prev_locals,
                                    active_class_id: prev_cls,
                                    return_override: None,
                                    print_on_return: false,
                                    discard_on_return: true,
                                });
                                ip = setter.entry;
                                continue;
                            }

                            // 2. Simpan ke flat slot atau extra_fields
                            if let Some(&slot) = cdef.field_slots.get(field) {
                                arena.objects[obj_id].fields[slot] = val;
                            } else {
                                arena.objects[obj_id].extra_fields.insert(field.clone(), val);
                            }
                        }
                        _ => return Err(format!("SetAttr '{}' hanya mendukung Object", field)),
                    }
                }
                OpCode::CallMethod { name, arity } => {
                    let mut args = vec![Value::Scalar(0.0); *arity];
                    for i in (0..*arity).rev() {
                        args[i] = stack.pop().ok_or("Argumen method kurang")?;
                    }
                    let receiver = stack.pop().ok_or("Stack underflow")?;
                    match receiver {
                        Value::Object(obj_id) => {
                            let cid = arena.objects[obj_id].class_id;
                            let cdef = &prog.classes[cid];
                            let mdef = cdef
                                .methods
                                .get(name)
                                .ok_or_else(|| format!("AttributeError: '{}' object has no method '{}'", cdef.name, name))?;

                            let mut fn_locals = vec![None; mdef.num_locals];
                            match mdef.kind {
                                MethodKind::StaticMethod => {
                                    if args.len() != mdef.arity {
                                        return Err(format!("Static method '{}' butuh {} argumen", name, mdef.arity));
                                    }
                                    for (i, v) in args.into_iter().enumerate() { fn_locals[i] = Some(v); }
                                }
                                MethodKind::ClassMethod => {
                                    if args.len() + 1 != mdef.arity {
                                        return Err(format!("Class method '{}' butuh {} argumen", name, mdef.arity - 1));
                                    }
                                    fn_locals[0] = Some(Value::ClassRef(cid));
                                    for (i, v) in args.into_iter().enumerate() { fn_locals[i + 1] = Some(v); }
                                }
                                _ => {
                                    if args.len() + 1 != mdef.arity {
                                        return Err(format!("Method '{}' butuh {} argumen", name, mdef.arity - 1));
                                    }
                                    fn_locals[0] = Some(Value::Object(obj_id));
                                    for (i, v) in args.into_iter().enumerate() { fn_locals[i + 1] = Some(v); }
                                }
                            }
                            let prev_locals = std::mem::replace(&mut locals, fn_locals);
                            let prev_cls = active_class_id.replace(mdef.owner_class_id);
                            call_stack.push(CallFrame {
                                return_ip: ip + 1,
                                locals: prev_locals,
                                active_class_id: prev_cls,
                                return_override: None,
                                print_on_return: false,
                                discard_on_return: false,
                            });
                            ip = mdef.entry;
                            continue;
                        }
                        Value::ClassRef(cid) => {
                            let cdef = &prog.classes[cid];
                            if name == "mro" {
                                let mro_str: Vec<String> = cdef.mro.iter().map(|&id| prog.classes[id].name.clone()).collect();
                                stack.push(Value::Str(format!("{:?}", mro_str)));
                                ip += 1;
                                continue;
                            }
                            let mdef = cdef
                                .methods
                                .get(name)
                                .ok_or_else(|| format!("Class '{}' tidak memiliki method '{}'", cdef.name, name))?;
                            let mut fn_locals = vec![None; mdef.num_locals];
                            match mdef.kind {
                                MethodKind::StaticMethod => {
                                    for (i, v) in args.into_iter().enumerate() { fn_locals[i] = Some(v); }
                                }
                                MethodKind::ClassMethod => {
                                    fn_locals[0] = Some(Value::ClassRef(cid));
                                    for (i, v) in args.into_iter().enumerate() { fn_locals[i + 1] = Some(v); }
                                }
                                _ => return Err(format!("Method '{}' butuh instance (bukan class)", name)),
                            }
                            let prev_locals = std::mem::replace(&mut locals, fn_locals);
                            let prev_cls = active_class_id.replace(mdef.owner_class_id);
                            call_stack.push(CallFrame {
                                return_ip: ip + 1,
                                locals: prev_locals,
                                active_class_id: prev_cls,
                                return_override: None,
                                print_on_return: false,
                                discard_on_return: false,
                            });
                            ip = mdef.entry;
                            continue;
                        }
                        _ => return Err(format!("Tidak dapat memanggil method '{}' pada nilai bukan objek", name)),
                    }
                }
                OpCode::CallSuper { name, arity } => {
                    let mut args = vec![Value::Scalar(0.0); *arity];
                    for i in (0..*arity).rev() {
                        args[i] = stack.pop().ok_or("Argumen super() kurang")?;
                    }
                    let self_val = stack.pop().ok_or("Stack underflow pada super()")?;
                    let obj_id = match self_val {
                        Value::Object(id) => id,
                        _ => return Err("super() membutuhkan instance self".into()),
                    };
                    let obj_cid = arena.objects[obj_id].class_id;
                    let cur_cid = active_class_id.ok_or("super() hanya valid di dalam method class")?;
                    let mro = &prog.classes[obj_cid].mro;
                    let pos = mro.iter().position(|&id| id == cur_cid).unwrap_or(0);

                    let mut found_method: Option<&MethodDef> = None;
                    for &next_cid in &mro[pos + 1..] {
                        if let Some(m) = prog.classes[next_cid].own_methods.get(name) {
                            found_method = Some(m);
                            break;
                        }
                    }
                    let mdef = found_method.ok_or_else(|| {
                        format!("super(): tidak ditemukan method '{}' di parent class", name)
                    })?;

                    let mut fn_locals = vec![None; mdef.num_locals];
                    fn_locals[0] = Some(Value::Object(obj_id));
                    for (i, v) in args.into_iter().enumerate() {
                        fn_locals[i + 1] = Some(v);
                    }
                    let prev_locals = std::mem::replace(&mut locals, fn_locals);
                    let prev_cls = active_class_id.replace(mdef.owner_class_id);
                    call_stack.push(CallFrame {
                        return_ip: ip + 1,
                        locals: prev_locals,
                        active_class_id: prev_cls,
                        return_override: None,
                        print_on_return: false,
                        discard_on_return: false,
                    });
                    ip = mdef.entry;
                    continue;
                }
                OpCode::Call { entry, arity, num_locals } => {
                    let mut fn_locals = pool.pop().unwrap_or_default();
                    fn_locals.resize(*num_locals, None);
                    for i in (0..*arity).rev() {
                        fn_locals[i] = Some(stack.pop().ok_or("Argumen fungsi kurang")?);
                    }
                    let prev_locals = std::mem::replace(&mut locals, fn_locals);
                    let prev_cls = active_class_id.take();
                    call_stack.push(CallFrame {
                        return_ip: ip + 1,
                        locals: prev_locals,
                        active_class_id: prev_cls,
                        return_override: None,
                        print_on_return: false,
                        discard_on_return: false,
                    });
                    ip = *entry;
                    continue;
                }
                OpCode::CallNative { name, arity } => {
                    let mut args = vec![Value::Scalar(0.0); *arity];
                    for i in (0..*arity).rev() {
                        args[i] = stack.pop().ok_or("Argumen fungsi native kurang")?;
                    }
                    if name == "solve_with" { let r = self.solve_with(prog, &args)?; stack.push(r); ip += 1; continue; }
                    let var = if args.iter().any(|v| matches!(v, Value::Var(_))) { tape.native(name, &args) } else { native_index(name, &args).or_else(|| nd::call(&self.registry, name, &args)) };
                    let res = match var { Some(r) => r?, None => { let r = self.registry.call(name, &args); if name == "solve" { if let (Some(Value::Model(m)), Ok(Value::Record(x))) = (args.first(), &r) { if self.solves.len() >= 60 { self.solves.remove(0); } self.solves.push((m.tpl.name.clone(), x.clone())); } } #[cfg(feature = "agent")] if name == "assist" { let s = crate::agent::side(); self.output_log.extend(s.log); self.figures.extend(s.figures); self.advice.extend(s.advice); } r? } };
                    stack.push(res);
                }
                OpCode::Return => {
                    let ret_val = stack.pop().unwrap_or(Value::Scalar(0.0));
                    let frame = call_stack.pop().ok_or("Return di luar fungsi")?;
                    let mut old = std::mem::replace(&mut locals, frame.locals);
                    old.clear();
                    if pool.len() < 64 { pool.push(old); }
                    active_class_id = frame.active_class_id;
                    ip = frame.return_ip;
                    if ip == usize::MAX { self.result = Some(ret_val); return Ok(()); }

                    if frame.print_on_return {
                        match ret_val {
                            Value::Str(s) => self.output_log.push(s),
                            Value::Scalar(v) => self.output_log.push(format!("{}", v)),
                            other => self.output_log.push(format!("{:?}", other)),
                        }
                    } else if frame.discard_on_return {
                        // Setter tidak mendorong nilai ke stack
                    } else if let Some(ov) = frame.return_override {
                        stack.push(ov);
                    } else {
                        stack.push(ret_val);
                    }
                    continue;
                }
                OpCode::Plot => {
                    let y = match stack.pop().ok_or("Stack underflow")? {
                        Value::Scalar(v) => v,
                        _ => return Err("plot(series, x, y): y harus angka".into()),
                    };
                    let x = match stack.pop().ok_or("Stack underflow")? {
                        Value::Scalar(v) => v,
                        _ => return Err("plot(series, x, y): x harus angka".into()),
                    };
                    let series = match stack.pop().ok_or("Stack underflow")? {
                        Value::Str(s) => s,
                        _ => return Err("plot(series, x, y): series harus String".into()),
                    };
                    self.plot_data.entry(series).or_default().push((x, y));
                }
                OpCode::Print => match stack.pop().ok_or("Stack underflow")? {
                    Value::Scalar(v) => self.output_log.push(format!("{}", v)),
                    Value::Str(s) => self.output_log.push(s),
                    v @ (Value::List(_) | Value::Nd(_)) => self.output_log.push(aml::show(&v)),
                    Value::ClassRef(cid) => self.output_log.push(format!("<class '{}'>", prog.classes[cid].name)),
                    Value::Object(obj_id) => {
                        let cid = arena.objects[obj_id].class_id;
                        if let Some(str_m) = prog.classes[cid].methods.get("__str__") {
                            let mut fn_locals = vec![None; str_m.num_locals.max(1)];
                            fn_locals[0] = Some(Value::Object(obj_id));
                            let prev_locals = std::mem::replace(&mut locals, fn_locals);
                            let prev_cls = active_class_id.replace(str_m.owner_class_id);
                            call_stack.push(CallFrame {
                                return_ip: ip + 1,
                                locals: prev_locals,
                                active_class_id: prev_cls,
                                return_override: None,
                                print_on_return: true,
                                discard_on_return: false,
                            });
                            ip = str_m.entry;
                            continue;
                        }
                        self.output_log.push(format!("<{} object @arena#{}>", prog.classes[cid].name, obj_id));
                    }
                    Value::Tensor(t) => {
                        if t.data.len() <= 16 {
                            self.output_log.push(format!("Tensor[{}x{}] = {:?}", t.rows, t.cols, t.data));
                        } else {
                            self.output_log.push(format!(
                                "Tensor[{}x{}] (first 4: [{:.4}, {:.4}, {:.4}, {:.4}], ...)",
                                t.rows, t.cols, t.data[0], t.data[1], t.data[2], t.data[3]
                            ));
                        }
                    }
                    v @ (Value::Model(_) | Value::Record(_)) => self.output_log.push(aml::show(&v)),
                    Value::Var(id) => {
                        let t = &tape.nodes[id].val;
                        self.output_log.push(format!("Var[{}x{}] = {:?}", t.rows, t.cols, t.data));
                    }
                },
                OpCode::TrainXor(epochs, lr) => {
                    let (loss, preds) = train_mlp_xor(*epochs, *lr);
                    self.output_log.push(format!(
                        "Training XOR ({} epochs, lr={}) -> Loss: {:.6} | Pred: [{:.3}, {:.3}, {:.3}, {:.3}]",
                        epochs, lr, loss, preds[0], preds[1], preds[2], preds[3]
                    ));
                }
            }
            ip += 1;
        }
        Ok(())
    }
}
