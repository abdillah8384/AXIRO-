//! Himpunan berlabel, himpunan pasangan (tuple), dan domain variabel/data berindeks.
//!
//! Label disimpan sebagai satu bilangan 64 bit: angka bulat apa adanya, teks sebagai nomor urut pada
//! kamus global. Karena itu membandingkan dan mencari label sama cepatnya untuk angka maupun teks.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use crate::bytecode::Value;
use crate::nd::Nd;

pub type Key = i64;
const TEXT: i64 = 1 << 60;
/// Label yang tidak ada (misalnya `prev` dari anggota pertama); tidak pernah menjadi anggota himpunan.
pub const NONE: Key = i64::MIN;
/// Batas jumlah anggota satu himpunan atau domain, agar salah tulis tidak menghabiskan memori.
pub const LIMIT: usize = 50_000_000;

#[derive(Default)]
struct Words { id: HashMap<Arc<str>, i64>, name: Vec<Arc<str>> }
fn words() -> &'static RwLock<Words> { static W: OnceLock<RwLock<Words>> = OnceLock::new(); W.get_or_init(Default::default) }

pub fn text(s: &str) -> Key {
    if let Some(k) = words().read().unwrap().id.get(s) { return *k; }
    let mut w = words().write().unwrap();
    if let Some(k) = w.id.get(s) { return *k; }
    let k = TEXT + w.name.len() as i64;
    let a: Arc<str> = s.into();
    w.name.push(a.clone());
    w.id.insert(a, k);
    k
}
pub fn is_text(k: Key) -> bool { k >= TEXT }
pub fn number(v: f64) -> Option<Key> { (v.fract() == 0.0 && v.abs() < 1e15).then_some(v as i64) }
pub fn word(k: Key) -> String {
    if k == NONE { return "(tidak ada)".into(); }
    if is_text(k) { words().read().unwrap().name.get((k - TEXT) as usize).map(|s| s.to_string()).unwrap_or_default() } else { k.to_string() }
}
pub fn label(k: Key) -> Value { if is_text(k) { Value::Str(word(k)) } else { Value::Scalar(k as f64) } }
pub fn tuple(k: &[Key]) -> String { k.iter().map(|v| word(*v)).collect::<Vec<_>>().join(", ") }

/// Pengacak cepat untuk kunci bilangan bulat.
#[derive(Default)]
pub struct Fast(u64);
impl Hasher for Fast {
    fn finish(&self) -> u64 { self.0 ^ (self.0 >> 29) }
    fn write(&mut self, b: &[u8]) { for c in b.chunks(8) { let mut a = [0u8; 8]; a[..c.len()].copy_from_slice(c); self.write_u64(u64::from_le_bytes(a)); } }
    fn write_u64(&mut self, v: u64) { self.0 = (self.0.rotate_left(5) ^ v).wrapping_mul(0x9E37_79B9_7F4A_7C15); }
    fn write_i64(&mut self, v: i64) { self.write_u64(v as u64) }
    fn write_u32(&mut self, v: u32) { self.write_u64(v as u64) }
    fn write_usize(&mut self, v: usize) { self.write_u64(v as u64) }
}
pub type Map<K, V> = HashMap<K, V, BuildHasherDefault<Fast>>;
type Look = Map<Box<[Key]>, Vec<u32>>;

/// Himpunan terurut tanpa anggota kembar. Anggotanya label tunggal (`arity` 1) atau pasangan label.
pub struct Set {
    pub arity: usize,
    keys: Vec<Key>,
    /// Anggota pertama bila isinya bilangan bulat berurutan (pencarian tanpa tabel)
    run: Option<Key>,
    pos: Map<Box<[Key]>, u32>,
    one: Map<Key, u32>,
    /// Himpunan induk tiap kolom: posisi data dihitung menurut induknya
    pub comp: Vec<Option<Arc<Set>>>,
    look: Mutex<HashMap<u64, Look>>,
}
impl std::fmt::Debug for Set { fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result { write!(f, "{}", self.show()) } }

impl Set {
    /// Anggota kembar dibuang; urutan kemunculan pertama dipertahankan.
    pub fn new(arity: usize, raw: Vec<Key>, mut comp: Vec<Option<Arc<Set>>>) -> Set {
        comp.resize(arity, None);
        let (mut keys, mut pos, mut one) = (Vec::with_capacity(raw.len()), Map::default(), Map::default());
        let mut run = None;
        if arity == 1 {
            if raw.iter().all(|k| !is_text(*k)) && raw.windows(2).all(|w| w[1] == w[0].wrapping_add(1)) { run = raw.first().copied(); keys = raw; }
            else { for k in raw { let n = keys.len() as u32; one.entry(k).or_insert_with(|| { keys.push(k); n }); } }
        } else if arity > 0 {
            for t in raw.chunks(arity) { let n = (keys.len() / arity) as u32; pos.entry(t.into()).or_insert_with(|| { keys.extend_from_slice(t); n }); }
        }
        Set { arity, keys, run, pos, one, comp, look: Mutex::default() }
    }
    pub fn len(&self) -> usize { self.keys.len() / self.arity.max(1) }
    pub fn is_empty(&self) -> bool { self.keys.is_empty() }
    pub fn get(&self, i: usize) -> &[Key] { &self.keys[i * self.arity..(i + 1) * self.arity] }
    pub fn iter(&self) -> impl Iterator<Item = &[Key]> { self.keys.chunks(self.arity.max(1)) }
    pub fn find(&self, k: &[Key]) -> Option<usize> {
        if k.len() != self.arity { return None; }
        if self.arity == 1 { return self.find1(k[0]); }
        self.pos.get(k).map(|v| *v as usize)
    }
    #[inline]
    pub fn find1(&self, k: Key) -> Option<usize> {
        if let Some(a) = self.run { return (k >= a && ((k - a) as usize) < self.keys.len()).then(|| (k - a) as usize); }
        self.one.get(&k).map(|v| *v as usize)
    }
    /// Himpunan induk teratas untuk kolom `c` (himpunan tunggal tanpa induk adalah induknya sendiri).
    pub fn root(self: &Arc<Set>, c: usize) -> Option<Arc<Set>> {
        match self.comp.get(c)? { Some(p) => p.root(0).or_else(|| Some(p.clone())), None if self.arity == 1 => Some(self.clone()), None => None }
    }
    /// Bilangan bulat berurutan mulai dari 0, jadi label sama dengan posisi.
    pub fn natural(&self) -> bool { self.run == Some(0) }
    /// Nomor anggota yang cocok dengan sebagian label (bit `mask` menandai kolom yang sudah diketahui).
    pub fn matching(&self, mask: u64, want: &[Key]) -> Vec<u32> {
        let mut l = self.look.lock().unwrap();
        l.entry(mask).or_insert_with(|| {
            let mut m = Look::default();
            for (i, k) in self.iter().enumerate() { m.entry((0..self.arity).filter(|c| mask >> c & 1 == 1).map(|c| k[c]).collect()).or_default().push(i as u32); }
            m
        }).get(want).cloned().unwrap_or_default()
    }
    pub fn show(&self) -> String {
        if let (Some(a), true) = (self.run, self.keys.len() > 2) { return format!("{}..{}", a, a + self.keys.len() as i64 - 1); }
        let one = |k: &[Key]| if self.arity == 1 { word(k[0]) } else { format!("({})", tuple(k)) };
        let n = self.len();
        format!("{{{}{}}}", self.iter().take(8).map(one).collect::<Vec<_>>().join(", "), if n > 8 { format!(", ... {} anggota", n) } else { String::new() })
    }
}

/// Domain satu variabel, data, atau kendala berindeks: hasil kali himpunan, boleh berlubang karena syarat.
#[derive(Debug)]
pub struct Dom {
    pub sets: Vec<Arc<Set>>,
    pub arity: usize,
    pub n: usize,
    /// Sel yang ada bila domain berlubang: sel -> nomor urut
    hole: Option<Map<u64, u32>>,
    cells: Vec<u64>,
}

impl Dom {
    pub fn full(sets: Vec<Arc<Set>>) -> Result<Dom, String> {
        let n = sets.iter().try_fold(1usize, |p, s| p.checked_mul(s.len())).filter(|n| *n <= LIMIT)
            .ok_or("ukuran domain melebihi 50 juta; pakai himpunan pasangan atau syarat '|' agar hanya kombinasi yang ada yang dibuat")?;
        Ok(Dom { arity: sets.iter().map(|s| s.arity).sum(), n, sets, hole: None, cells: vec![] })
    }
    /// `keys` berisi label lengkap tiap anggota, berurutan.
    pub fn sparse(sets: Vec<Arc<Set>>, keys: &[Key]) -> Dom {
        let arity: usize = sets.iter().map(|s| s.arity).sum();
        let mut d = Dom { arity, n: 0, sets, hole: None, cells: vec![] };
        let (mut m, mut c) = (Map::default(), vec![]);
        for t in keys.chunks(arity.max(1)) { let k = d.cell(t).expect("label domain"); m.insert(k, c.len() as u32); c.push(k); }
        d.n = c.len();
        d.hole = Some(m);
        d.cells = c;
        d
    }
    fn cell(&self, k: &[Key]) -> Option<u64> {
        let (mut p, mut a) = (0u64, 0);
        for s in &self.sets {
            let i = if s.arity == 1 { s.find1(k[a])? } else { s.find(&k[a..a + s.arity])? };
            p = p * s.len() as u64 + i as u64;
            a += s.arity;
        }
        Some(p)
    }
    pub fn find(&self, k: &[Key]) -> Option<usize> {
        if k.len() != self.arity { return None; }
        let c = self.cell(k)?;
        match &self.hole { Some(h) => h.get(&c).map(|v| *v as usize), None => Some(c as usize) }
    }
    pub fn key(&self, i: usize) -> Vec<Key> {
        let mut c = self.cells.get(i).copied().unwrap_or(i as u64);
        let mut part = vec![];
        for s in self.sets.iter().rev() { let l = s.len().max(1) as u64; part.push(s.get((c % l) as usize)); c /= l; }
        part.iter().rev().flat_map(|p| p.iter().copied()).collect()
    }
    /// Kebalikan `shape`.
    pub fn unshape(&self, v: &[f64]) -> Vec<f64> {
        if self.hole.is_none() || (v.len() == self.n && self.cells.iter().any(|c| *c as usize >= v.len())) { v.to_vec() } else { self.cells.iter().map(|c| v[*c as usize]).collect() }
    }
    pub fn dims(&self) -> Vec<usize> { self.sets.iter().map(|s| s.len()).collect() }
    /// Susun nilai menurut posisi anggota; sel yang tidak ada diisi `fill`.
    pub fn shape(&self, v: &[f64], fill: f64) -> Value {
        let size = self.sets.iter().try_fold(1usize, |p, s| p.checked_mul(s.len()));
        let data = match (&self.hole, size) {
            (None, _) => v.to_vec(),
            // Terlalu jarang untuk ditulis penuh: kembalikan kolom sesuai urutan anggota
            (_, None) => return Nd { dims: vec![v.len()], data: v.to_vec().into() }.value(),
            (Some(_), Some(n)) if n > 20_000_000 => return Nd { dims: vec![v.len()], data: v.to_vec().into() }.value(),
            (Some(_), Some(n)) => { let mut d = vec![fill; n]; for (c, x) in self.cells.iter().zip(v) { d[*c as usize] = *x; } d }
        };
        Nd { dims: self.dims(), data: data.into() }.value()
    }
}

/// Semua himpunan dan domain satu model; dihitung sekali saat data diikat.
#[derive(Debug, Default, Clone)]
pub struct World {
    /// Notasi buku: label angka = posisi di array data
    pub paper: bool,
    pub sets: HashMap<String, Arc<Set>>,
    /// Himpunan berindeks, mis. `set Keluar[n in N] = ...`
    pub fam: HashMap<String, (usize, usize, HashMap<Box<[Key]>, Arc<Set>>)>,
    pub doms: HashMap<String, Arc<Dom>>,
    /// Domain kendala, per nomor baris
    pub cons: HashMap<usize, Arc<Dom>>,
    /// Ukuran array data berdimensi 3 atau lebih
    pub dims: HashMap<String, Vec<usize>>,
    /// Data yang memuat teks: isi tiap baris (daftar nama = satu kolom, tabel = beberapa kolom)
    pub raw: HashMap<String, Arc<Vec<Vec<Cell>>>>,
    /// Titik awal per variabel (NaN = tidak diketahui)
    pub start: HashMap<String, Vec<f64>>,
    /// Param yang nilainya teks
    pub words: HashMap<String, Arc<Vec<Key>>>,
}

/// Satu sel tabel yang memuat campuran teks dan angka.
#[derive(Clone, Copy, Debug)]
pub enum Cell { Num(f64), Text(Key) }
impl Cell {
    pub fn key(self) -> Result<Key, String> { match self { Cell::Text(k) => Ok(k), Cell::Num(v) => number(v).ok_or_else(|| format!("label {} bukan bilangan bulat atau teks", v)) } }
}
/// Daftar yang memuat teks atau tabel campuran. `None` bila bukan daftar yang rapi.
pub fn cells(v: &Value) -> Option<Vec<Vec<Cell>>> {
    let one = |v: &Value| match v { Value::Str(s) => Some(Cell::Text(text(s))), Value::Scalar(x) => Some(Cell::Num(*x)), _ => None };
    let Value::List(l) = v else { return None };
    let rows: Option<Vec<Vec<Cell>>> = l.iter().map(|r| match r {
        Value::List(c) => c.iter().map(one).collect(),
        Value::Tensor(t) => Some(t.data.iter().map(|x| Cell::Num(*x)).collect()),
        r => one(r).map(|c| vec![c]),
    }).collect();
    rows.filter(|r| r.windows(2).all(|w| w[0].len() == w[1].len()))
}
