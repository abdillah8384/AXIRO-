//! Matriks jarang CSC dan faktorisasi LDL' untuk matriks simetris kuasi-definit.
//!
//! Rujukan: George & Liu, *Computer Solution of Large Sparse Positive Definite Systems* (1981);
//! Vanderbei, "Symmetric quasi-definite matrices", SIAM J. Optim. 5 (1995).

/// Matriks jarang tersusun per kolom; indeks baris tiap kolom terurut dan unik.
#[derive(Clone, Debug, Default)]
pub struct Csc { pub m: usize, pub n: usize, pub p: Vec<usize>, pub i: Vec<usize>, pub x: Vec<f64> }

impl Csc {
    pub fn zeros(m: usize, n: usize) -> Csc { Csc { m, n, p: vec![0; n + 1], i: vec![], x: vec![] } }

    /// Entri ganda dijumlahkan.
    pub fn from_triplets(m: usize, n: usize, t: &[(usize, usize, f64)]) -> Csc {
        // Dua kali pengurutan cacah: per baris lalu per kolom, sehingga baris di tiap kolom terurut.
        let mut rp = vec![0usize; m + 1];
        for &(r, c, _) in t { assert!(r < m && c < n, "indeks matriks di luar ukuran"); rp[r + 1] += 1; }
        for k in 0..m { rp[k + 1] += rp[k]; }
        let mut by_row = vec![0usize; t.len()];
        for (k, e) in t.iter().enumerate() { by_row[rp[e.0]] = k; rp[e.0] += 1; }
        let mut cp = vec![0usize; n + 1];
        for e in t { cp[e.1 + 1] += 1; }
        for k in 0..n { cp[k + 1] += cp[k]; }
        let mut next = cp.clone();
        let mut ord = vec![0usize; t.len()];
        for &k in &by_row { let c = t[k].1; ord[next[c]] = k; next[c] += 1; }
        let mut a = Csc { m, n, p: Vec::with_capacity(n + 1), i: Vec::with_capacity(t.len()), x: Vec::with_capacity(t.len()) };
        a.p.push(0);
        for c in 0..n {
            let st = a.i.len();
            for &k in &ord[cp[c]..cp[c + 1]] {
                let (r, _, v) = t[k];
                if a.i.len() > st && *a.i.last().unwrap() == r { *a.x.last_mut().unwrap() += v; } else { a.i.push(r); a.x.push(v); }
            }
            a.p.push(a.i.len());
        }
        a
    }
    pub fn nnz(&self) -> usize { self.x.len() }
    #[inline] pub fn col(&self, j: usize) -> impl Iterator<Item = (usize, f64)> + '_ {
        let r = self.p[j]..self.p[j + 1];
        self.i[r.clone()].iter().copied().zip(self.x[r].iter().copied())
    }
    pub fn transpose(&self) -> Csc {
        let mut p = vec![0usize; self.m + 1];
        for &r in &self.i { p[r + 1] += 1; }
        for k in 0..self.m { p[k + 1] += p[k]; }
        let mut nx = p.clone();
        let (mut i, mut x) = (vec![0; self.nnz()], vec![0.0; self.nnz()]);
        for c in 0..self.n { for (r, v) in self.col(c) { let k = nx[r]; nx[r] += 1; i[k] = c; x[k] = v; } }
        Csc { m: self.n, n: self.m, p, i, x }
    }
    /// y += s * A x
    pub fn mul_add(&self, s: f64, x: &[f64], y: &mut [f64]) {
        for c in 0..self.n { let v = s * x[c]; if v != 0.0 { for (r, a) in self.col(c) { y[r] += a * v; } } }
    }
    /// y += s * A' x
    pub fn tmul_add(&self, s: f64, x: &[f64], y: &mut [f64]) {
        for c in 0..self.n { let mut t = 0.0; for (r, a) in self.col(c) { t += a * x[r]; } y[c] += s * t; }
    }
    /// y += s * P x dengan P simetris, hanya segitiga atas yang disimpan.
    pub fn sym_mul_add(&self, s: f64, x: &[f64], y: &mut [f64]) {
        for c in 0..self.n { for (r, a) in self.col(c) { y[r] += s * a * x[c]; if r != c { y[c] += s * a * x[r]; } } }
    }
}

pub fn dot(a: &[f64], b: &[f64]) -> f64 { a.iter().zip(b).map(|(x, y)| x * y).sum() }
pub fn norm_inf(a: &[f64]) -> f64 { a.iter().fold(0.0, |m, x| m.max(x.abs())) }

/// Urutan eliminasi derajat minimum (graf hasil bagi, derajat hampiran).
/// `up` adalah segitiga atas; mengembalikan perm[k] = simpul yang dieliminasi ke-k.
pub fn min_degree(up: &Csc) -> Vec<usize> {
    let n = up.n;
    let mut adj: Vec<Vec<u32>> = vec![vec![]; n];
    for c in 0..n { for (r, _) in up.col(c) { if r != c { adj[c].push(r as u32); adj[r].push(c as u32); } } }
    let mut elems: Vec<Vec<u32>> = vec![vec![]; n];  // elemen yang menyentuh simpul
    let mut members: Vec<Vec<u32>> = vec![vec![]; n]; // simpul hidup pada tiap elemen
    let mut deg: Vec<usize> = adj.iter().map(|a| a.len()).collect();
    let mut state = vec![0u8; n]; // 0 hidup, 1 elemen, 2 elemen terserap / simpul selesai
    // Daftar per derajat, dengan penghapusan malas
    let mut bucket: Vec<Vec<u32>> = vec![vec![]; n + 1];
    for v in (0..n).rev() { bucket[deg[v]].push(v as u32); }
    let (mut mark, mut stamp) = (vec![0u32; n], 0u32);
    let mut wt = vec![0usize; n];
    let mut wst = vec![0u32; n];
    let mut perm = Vec::with_capacity(n);
    let mut low = 0;
    while perm.len() < n {
        let v = loop {
            while bucket[low].is_empty() { low += 1; }
            let v = bucket[low].pop().unwrap() as usize;
            if state[v] == 0 && deg[v] == low { break v; }
        };
        // Elemen baru: gabungan tetangga langsung dan anggota elemen lama
        stamp += 1;
        mark[v] = stamp;
        let mut lp: Vec<u32> = Vec::new();
        for &u in &adj[v] { let u = u as usize; if state[u] == 0 && mark[u] != stamp { mark[u] = stamp; lp.push(u as u32); } }
        for e in std::mem::take(&mut elems[v]) {
            let e = e as usize;
            if state[e] != 1 { continue; }
            for u in std::mem::take(&mut members[e]) { let u = u as usize; if state[u] == 0 && mark[u] != stamp { mark[u] = stamp; lp.push(u as u32); } }
            state[e] = 2;
        }
        state[v] = 1;
        adj[v] = vec![];
        perm.push(v);
        // |Le \ Lp| untuk setiap elemen yang bersinggungan
        for &u in &lp { for &e in &elems[u as usize] { let e = e as usize; if state[e] != 1 { continue; } if wst[e] != stamp { wst[e] = stamp; members[e].retain(|&q| state[q as usize] == 0); wt[e] = members[e].len(); } wt[e] -= 1; } }
        let left = n - perm.len();
        for &u in &lp {
            let u = u as usize;
            elems[u].retain(|&e| state[e as usize] == 1);
            // Elemen yang seluruhnya tercakup elemen baru tidak perlu disimpan lagi
            elems[u].retain(|&e| wt[e as usize] > 0);
            let mut d = lp.len() - 1;
            for &e in &elems[u] { d += wt[e as usize]; }
            adj[u].retain(|&q| state[q as usize] == 0 && mark[q as usize] != stamp);
            d += adj[u].len();
            elems[u].push(v as u32);
            deg[u] = d.min(left.saturating_sub(1));
            bucket[deg[u]].push(u as u32);
            low = low.min(deg[u]);
        }
        members[v] = lp;
    }
    perm
}

/// Faktorisasi P K P' = L D L' (L segitiga bawah satuan). Pola dihitung sekali, angka dapat diulang.
pub struct Ldl {
    n: usize,
    iperm: Vec<usize>,
    perm: Vec<usize>,
    /// peta entri K -> entri segitiga atas terpermutasi
    map: Vec<usize>,
    up: Csc,
    parent: Vec<usize>,
    lp: Vec<usize>,
    li: Vec<usize>,
    lx: Vec<f64>,
    dinv: Vec<f64>,
    work: Vec<f64>,
}

const NONE: usize = usize::MAX;

impl Ldl {
    /// `k`: segitiga atas. Setiap entri diagonal harus ada di pola.
    pub fn new(k: &Csc) -> Ldl {
        let n = k.n;
        let perm = min_degree(k);
        let mut iperm = vec![0; n];
        for (a, &b) in perm.iter().enumerate() { iperm[b] = a; }
        let mut t = Vec::with_capacity(k.nnz());
        for c in 0..n { for (r, _) in k.col(c) { let (a, b) = (iperm[r], iperm[c]); t.push((a.min(b), a.max(b), t.len() as f64)); } }
        let mut up = Csc::from_triplets(n, n, &t);
        let mut map = vec![0; t.len()];
        for (q, v) in up.x.iter().enumerate() { map[*v as usize] = q; }
        up.x.iter_mut().for_each(|v| *v = 0.0);
        // Pohon eliminasi dan jumlah entri tiap kolom L
        let (mut parent, mut cnt, mut seen) = (vec![NONE; n], vec![0usize; n], vec![NONE; n]);
        for c in 0..n {
            seen[c] = c;
            for (r, _) in up.col(c) {
                let mut r = r;
                while seen[r] != c { if parent[r] == NONE { parent[r] = c; } cnt[r] += 1; seen[r] = c; r = parent[r]; }
            }
        }
        let mut lp = vec![0; n + 1];
        for c in 0..n { lp[c + 1] = lp[c] + cnt[c]; }
        let nz = lp[n];
        Ldl { n, iperm, perm, map, up, parent, lp, li: vec![0; nz], lx: vec![0.0; nz], dinv: vec![0.0; n], work: vec![0.0; n] }
    }
    pub fn nnz(&self) -> usize { self.li.len() }

    /// `sign[i]` = tanda pivot yang diharapkan; pivot yang terlalu kecil atau salah tanda digeser.
    pub fn factor(&mut self, k: &Csc, sign: &[f64], eps: f64) -> bool {
        let n = self.n;
        for (q, v) in k.x.iter().enumerate() { self.up.x[self.map[q]] = *v; }
        let mut y = vec![0.0; n];
        let mut next: Vec<usize> = self.lp[..n].to_vec();
        let mut seen = vec![NONE; n];
        let mut pat: Vec<usize> = Vec::with_capacity(n);
        for c in 0..n {
            // Baris ke-c dari L: selesaikan sistem segitiga pada pola yang dijangkau pohon eliminasi
            seen[c] = c;
            pat.clear();
            let mut d = 0.0;
            for (r, v) in self.up.col(c) {
                if r == c { d = v; continue; }
                y[r] += v;
                let mut r = r;
                while seen[r] != c { pat.push(r); seen[r] = c; r = self.parent[r]; }
            }
            // Induk selalu bernomor lebih besar dari anaknya, jadi urutan menaik sah untuk substitusi maju
            pat.sort_unstable();
            for &r in pat.iter() {
                let v = y[r];
                y[r] = 0.0;
                let (a, b) = (self.lp[r], next[r]);
                for q in a..b { y[self.li[q]] -= self.lx[q] * v; }
                let l = v * self.dinv[r];
                d -= l * v;
                self.li[b] = c;
                self.lx[b] = l;
                next[r] += 1;
            }
            let s = sign[self.perm[c]];
            if d * s < eps { d = s * eps.max(1e-7); }
            if !d.is_finite() { return false; }
            self.dinv[c] = 1.0 / d;
        }
        true
    }

    pub fn solve(&mut self, b: &mut [f64]) {
        let w = &mut self.work;
        for (i, v) in b.iter().enumerate() { w[self.iperm[i]] = *v; }
        for c in 0..self.n { let v = w[c]; if v != 0.0 { for q in self.lp[c]..self.lp[c + 1] { w[self.li[q]] -= self.lx[q] * v; } } }
        for c in 0..self.n { w[c] *= self.dinv[c]; }
        for c in (0..self.n).rev() { let mut v = w[c]; for q in self.lp[c]..self.lp[c + 1] { v -= self.lx[q] * w[self.li[q]]; } w[c] = v; }
        for (i, v) in b.iter_mut().enumerate() { *v = w[self.iperm[i]]; }
    }
}


#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ldl_solves_random_quasidefinite_systems() {
        let mut s = 7u64;
        let mut u = || { s ^= s << 13; s ^= s >> 7; s ^= s << 17; (s >> 11) as f64 / (1u64 << 53) as f64 };
        for k in 0..400 {
            let (n, m) = (1 + (u() * 15.0) as usize, (u() * 12.0) as usize);
            let mut t = vec![];
            for i in 0..n { t.push((i, i, if k % 2 == 0 { 1.0 } else { 1e-3 })); }
            for i in 0..m { t.push((n + i, n + i, -0.5)); for j in 0..n { if u() < 0.4 { t.push((j, n + i, 2.0 * u() - 1.0)); } } }
            let k0 = Csc::from_triplets(n + m, n + m, &t);
            let sg: Vec<f64> = (0..n + m).map(|i| if i < n { 1.0 } else { -1.0 }).collect();
            let x: Vec<f64> = (0..n + m).map(|_| u()).collect();
            let mut b = vec![0.0; n + m];
            k0.sym_mul_add(1.0, &x, &mut b);
            let mut f = Ldl::new(&k0);
            let mut p = f.perm.clone(); p.sort_unstable();
            assert!(p.iter().enumerate().all(|(a, b)| a == *b), "bukan permutasi");
            assert!(f.factor(&k0, &sg, 1e-12));
            f.solve(&mut b);
            let e = x.iter().zip(&b).fold(0.0f64, |a, (x, y)| a.max((x - y).abs()));
            assert!(e < 1e-8, "kasus {k}: {e}");
        }
    }
}
