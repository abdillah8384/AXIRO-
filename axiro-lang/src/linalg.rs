//! Aljabar linear padat: LU, QR, Cholesky, SVD, nilai eigen, eksponensial matriks, Lyapunov, LQR.
use crate::tensor::Tensor as M;

pub fn eye(n: usize) -> M { let mut m = M::zeros(n, n); for i in 0..n { m.data[i * n + i] = 1.0; } m }
pub fn mm(a: &M, b: &M) -> M { a.matmul(b) }
pub fn axpby(a: &M, x: f64, b: &M, y: f64) -> M { M::from_vec(a.rows, a.cols, a.data.iter().zip(&b.data).map(|(p, q)| x * p + y * q).collect()) }
pub fn fro(a: &M) -> f64 { a.norm_l2() }
fn sq(a: &M, f: &str) -> Result<usize, String> { if a.rows == a.cols && a.rows > 0 { Ok(a.rows) } else { Err(format!("{}: matriks harus persegi, ukurannya {}x{}", f, a.rows, a.cols)) } }

/// PA = LU, L dan U dalam satu matriks. Mengembalikan (LU, permutasi, tanda, rasio pivot).
pub fn lu(a: &M) -> Result<(M, Vec<usize>, f64, f64), String> {
    let n = sq(a, "lu")?;
    let mut m = a.clone();
    let mut p: Vec<usize> = (0..n).collect();
    let (mut s, mut lo, mut hi) = (1.0, f64::INFINITY, 0.0f64);
    for k in 0..n {
        let q = (k..n).max_by(|&i, &j| m.data[i * n + k].abs().total_cmp(&m.data[j * n + k].abs())).unwrap();
        if q != k { for j in 0..n { m.data.swap(k * n + j, q * n + j); } p.swap(k, q); s = -s; }
        let d = m.data[k * n + k];
        lo = lo.min(d.abs()); hi = hi.max(d.abs());
        if d == 0.0 { continue; }
        for i in k + 1..n {
            let f = m.data[i * n + k] / d;
            m.data[i * n + k] = f;
            if f != 0.0 { for j in k + 1..n { m.data[i * n + j] -= f * m.data[k * n + j]; } }
        }
    }
    Ok((m, p, s, if hi > 0.0 { lo / hi } else { 0.0 }))
}
pub fn lu_apply(f: &(M, Vec<usize>, f64, f64), b: &M) -> M {
    let (m, p, ..) = f;
    let (n, c) = (m.rows, b.cols);
    let mut x = M::zeros(n, c);
    for i in 0..n { x.data[i * c..(i + 1) * c].copy_from_slice(&b.data[p[i] * c..(p[i] + 1) * c]); }
    for k in 0..c {
        for i in 0..n { for j in 0..i { x.data[i * c + k] -= m.data[i * n + j] * x.data[j * c + k]; } }
        for i in (0..n).rev() { for j in i + 1..n { x.data[i * c + k] -= m.data[i * n + j] * x.data[j * c + k]; } x.data[i * c + k] /= m.data[i * n + i]; }
    }
    x
}
pub fn solve(a: &M, b: &M) -> Result<M, String> {
    let n = sq(a, "linsolve")?;
    if b.rows != n { return Err(format!("linsolve: A {}x{} tetapi b {}x{}", n, n, b.rows, b.cols)); }
    let f = lu(a)?;
    if !(f.3 > 1e-15) { return Err("matriks singular (tidak punya solusi tunggal); pakai lstsq atau pinv".into()); }
    let mut x = lu_apply(&f, b);
    let r = b.sub(&mm(a, &x)); // satu langkah perbaikan iteratif
    x = x.add(&lu_apply(&f, &r));
    Ok(x)
}
pub fn inv(a: &M) -> Result<M, String> { solve(a, &eye(sq(a, "inv")?)) }
pub fn det(a: &M) -> Result<f64, String> { let n = sq(a, "det")?; let f = lu(a)?; Ok((0..n).fold(f.2, |d, i| d * f.0.data[i * n + i])) }
pub fn chol(a: &M) -> Result<M, String> {
    let n = sq(a, "chol")?;
    let mut l = M::zeros(n, n);
    for i in 0..n { for j in 0..=i {
        if (a.data[i * n + j] - a.data[j * n + i]).abs() > 1e-9 * (1.0 + a.data[i * n + j].abs()) { return Err("chol: matriks tidak simetris".into()); }
        let s: f64 = a.data[i * n + j] - (0..j).map(|k| l.data[i * n + k] * l.data[j * n + k]).sum::<f64>();
        if i == j { if !(s > 0.0) { return Err("chol: matriks tidak definit positif".into()); } l.data[i * n + i] = s.sqrt(); } else { l.data[i * n + j] = s / l.data[j * n + j]; }
    } }
    Ok(l)
}
/// QR Householder; Q m x k, R k x n, k = min(m, n).
pub fn qr(a: &M) -> (M, M) {
    let (m, n) = (a.rows, a.cols);
    let k = m.min(n);
    let mut r = a.clone();
    let mut q = eye(m);
    for c in 0..k {
        let nr = (c..m).map(|i| r.data[i * n + c].powi(2)).sum::<f64>().sqrt();
        if nr == 0.0 { continue; }
        let mut v: Vec<f64> = (c..m).map(|i| r.data[i * n + c]).collect();
        v[0] += if v[0] >= 0.0 { nr } else { -nr };
        let vv: f64 = v.iter().map(|x| x * x).sum();
        for j in 0..n { let s = 2.0 / vv * (c..m).map(|i| v[i - c] * r.data[i * n + j]).sum::<f64>(); for i in c..m { r.data[i * n + j] -= s * v[i - c]; } }
        for i in 0..m { let s = 2.0 / vv * (c..m).map(|j| q.data[i * m + j] * v[j - c]).sum::<f64>(); for j in c..m { q.data[i * m + j] -= s * v[j - c]; } }
    }
    let (mut q2, mut r2) = (M::zeros(m, k), M::zeros(k, n));
    for c in 0..k {
        let s = if r.data[c * n + c] < 0.0 { -1.0 } else { 1.0 };
        for i in 0..m { q2.data[i * k + c] = s * q.data[i * m + c]; }
        for j in c..n { r2.data[c * n + j] = s * r.data[c * n + j]; }
    }
    (q2, r2)
}
/// SVD tipis (Jacobi satu sisi): A = U diag(s) V'.
pub fn svd(a: &M) -> Result<(M, Vec<f64>, M), String> {
    if a.data.iter().any(|x| !x.is_finite()) { return Err("svd: matriks memuat NaN/inf".into()); }
    if a.rows < a.cols { let (u, s, v) = svd(&a.transpose())?; return Ok((v, s, u)); }
    let (m, n) = (a.rows, a.cols);
    let mut u = a.transpose(); // baris = kolom A
    let mut v = eye(n);
    let tiny = 1e-33 * u.data.iter().map(|x| x * x).sum::<f64>();
    for sweep in 0.. {
        if sweep == 60 { return Err("svd: tidak konvergen".into()); }
        let mut off = false;
        for p in 0..n { for q in p + 1..n {
            let (mut x, mut y, mut z) = (0.0, 0.0, 0.0);
            for k in 0..m { let (a, b) = (u.data[p * m + k], u.data[q * m + k]); x += a * a; y += b * b; z += a * b; }
            if z.abs() <= 1e-15 * (x * y).sqrt() || z.abs() <= tiny { continue; }
            off = true;
            let t = (y - x) / (2.0 * z);
            let t = if t >= 0.0 { 1.0 } else { -1.0 } / (t.abs() + (1.0 + t * t).sqrt());
            let c = 1.0 / (1.0 + t * t).sqrt();
            let s = c * t;
            for (w, l) in [(&mut u, m), (&mut v, n)] { for k in 0..l { let (a, b) = (w.data[p * l + k], w.data[q * l + k]); w.data[p * l + k] = c * a - s * b; w.data[q * l + k] = s * a + c * b; } }
        } }
        if !off { break; }
    }
    let nrm: Vec<f64> = (0..n).map(|p| u.data[p * m..(p + 1) * m].iter().map(|x| x * x).sum::<f64>().sqrt()).collect();
    let mut o: Vec<usize> = (0..n).collect();
    o.sort_by(|&a, &b| nrm[b].total_cmp(&nrm[a]));
    let (mut uu, mut vv) = (M::zeros(m, n), M::zeros(n, n));
    for (j, &p) in o.iter().enumerate() {
        if nrm[p] > 0.0 { for i in 0..m { uu.data[i * n + j] = u.data[p * m + i] / nrm[p]; } }
        for i in 0..n { vv.data[i * n + j] = v.data[p * n + i]; }
    }
    Ok((uu, o.iter().map(|&p| nrm[p]).collect(), vv))
}
pub fn rank_of(s: &[f64], m: usize, n: usize) -> usize { let t = s.first().unwrap_or(&0.0) * m.max(n) as f64 * f64::EPSILON; s.iter().filter(|x| **x > t).count() }
pub fn pinv(a: &M) -> Result<M, String> {
    let (u, s, mut v) = svd(a)?;
    let (r, k) = (rank_of(&s, a.rows, a.cols), s.len());
    for i in 0..v.rows { for j in 0..k { v.data[i * k + j] *= if j < r { 1.0 / s[j] } else { 0.0 }; } }
    Ok(mm(&v, &u.transpose()))
}
/// Ruang nol: kolom ortonormal.
pub fn null(a: &M) -> Result<M, String> {
    let n = a.cols;
    let (w, v) = { let mut b = a.clone(); if b.rows < n { b.data.resize(n * n, 0.0); b.rows = n; } let (_, s, v) = svd(&b)?; (s, v) };
    let r = rank_of(&w, a.rows, n);
    let mut o = M::zeros(n, n - r);
    for i in 0..n { for j in r..n { o.data[i * (n - r) + j - r] = v.data[i * n + j]; } }
    Ok(o)
}
pub fn rref(a: &M) -> M {
    let (m, n) = (a.rows, a.cols);
    let mut r = a.clone();
    let tol = 1e-12 * a.data.iter().fold(0.0f64, |s, x| s.max(x.abs())) * m.max(n) as f64;
    let mut k = 0;
    for c in 0..n {
        if k == m { break; }
        let p = (k..m).max_by(|&i, &j| r.data[i * n + c].abs().total_cmp(&r.data[j * n + c].abs())).unwrap();
        if r.data[p * n + c].abs() <= tol { for i in k..m { r.data[i * n + c] = 0.0; } continue; }
        for j in 0..n { r.data.swap(k * n + j, p * n + j); }
        let d = r.data[k * n + c];
        for j in 0..n { r.data[k * n + j] /= d; }
        for i in 0..m { if i != k { let f = r.data[i * n + c]; if f != 0.0 { for j in 0..n { r.data[i * n + j] -= f * r.data[k * n + j]; } r.data[i * n + c] = 0.0; } } }
        k += 1;
    }
    r
}
/// Eigen matriks simetris (Jacobi), nilai menaik, vektor pada kolom.
pub fn eigh(a: &M) -> Result<(Vec<f64>, M), String> {
    let n = sq(a, "eigh")?;
    let sc = fro(a);
    if !sc.is_finite() { return Err("eigh: matriks memuat NaN/inf".into()); }
    if fro(&a.sub(&a.transpose())) > 1e-9 * sc.max(1e-300) { return Err("eigh: matriks tidak simetris; pakai eig".into()); }
    let mut d = a.clone();
    let mut v = eye(n);
    for _ in 0..100 {
        let off: f64 = (0..n).flat_map(|i| (0..i).map(move |j| (i, j))).map(|(i, j)| d.data[i * n + j].powi(2)).sum::<f64>().sqrt();
        if off <= 1e-16 * sc { break; }
        for p in 0..n { for q in p + 1..n {
            let z = d.data[p * n + q];
            if z == 0.0 { continue; }
            let t = (d.data[q * n + q] - d.data[p * n + p]) / (2.0 * z);
            let t = if t >= 0.0 { 1.0 } else { -1.0 } / (t.abs() + (1.0 + t * t).sqrt());
            let c = 1.0 / (1.0 + t * t).sqrt();
            let s = c * t;
            for k in 0..n { let (x, y) = (d.data[k * n + p], d.data[k * n + q]); d.data[k * n + p] = c * x - s * y; d.data[k * n + q] = s * x + c * y; }
            for k in 0..n { let (x, y) = (d.data[p * n + k], d.data[q * n + k]); d.data[p * n + k] = c * x - s * y; d.data[q * n + k] = s * x + c * y; }
            for k in 0..n { let (x, y) = (v.data[k * n + p], v.data[k * n + q]); v.data[k * n + p] = c * x - s * y; v.data[k * n + q] = s * x + c * y; }
        } }
    }
    let mut o: Vec<usize> = (0..n).collect();
    o.sort_by(|&i, &j| d.data[i * n + i].total_cmp(&d.data[j * n + j]));
    let mut w = M::zeros(n, n);
    for (j, &p) in o.iter().enumerate() { for i in 0..n { w.data[i * n + j] = v.data[i * n + p]; } }
    Ok((o.iter().map(|&i| d.data[i * n + i]).collect(), w))
}

#[derive(Clone, Copy, Debug)]
pub struct C(pub f64, pub f64);
impl C {
    fn add(self, o: C) -> C { C(self.0 + o.0, self.1 + o.1) }
    fn sub(self, o: C) -> C { C(self.0 - o.0, self.1 - o.1) }
    fn mul(self, o: C) -> C { C(self.0 * o.0 - self.1 * o.1, self.0 * o.1 + self.1 * o.0) }
    fn conj(self) -> C { C(self.0, -self.1) }
    fn abs(self) -> f64 { self.0.hypot(self.1) }
    fn sc(self, s: f64) -> C { C(self.0 * s, self.1 * s) }
    fn div(self, o: C) -> C { let d = o.abs(); self.mul(o.conj().sc(1.0 / d)).sc(1.0 / d) }
    fn sqrt(self) -> C { let r = self.abs(); let a = ((r + self.0) / 2.0).max(0.0).sqrt(); let b = ((r - self.0) / 2.0).max(0.0).sqrt(); C(a, if self.1 < 0.0 { -b } else { b }) }
}
/// Eigen matriks umum lewat bentuk Schur kompleks. Vektor pada kolom, bernorma satu.
pub fn eig(a: &M) -> Result<(Vec<C>, Vec<C>), String> {
    let n = sq(a, "eig")?;
    if n == 0 { return Ok((vec![], vec![])); }
    if a.data.iter().any(|x| !x.is_finite()) { return Err("eig: matriks memuat NaN/inf".into()); }
    let mut h: Vec<C> = a.data.iter().map(|&x| C(x, 0.0)).collect();
    let mut z: Vec<C> = eye(n).data.iter().map(|&x| C(x, 0.0)).collect();
    // rotasi Givens kompleks pada baris p, q
    let giv = |x: C, y: C| -> (C, C) { let r = x.abs().hypot(y.abs()); if r == 0.0 { (C(1.0, 0.0), C(0.0, 0.0)) } else { (x.sc(1.0 / r), y.sc(1.0 / r)) } };
    fn left(h: &mut [C], n: usize, p: usize, q: usize, g: (C, C), from: usize) { for j in from..n { let (a, b) = (h[p * n + j], h[q * n + j]); h[p * n + j] = g.0.conj().mul(a).add(g.1.conj().mul(b)); h[q * n + j] = g.0.mul(b).sub(g.1.mul(a)); } }
    fn right(h: &mut [C], n: usize, p: usize, q: usize, g: (C, C), to: usize) { for i in 0..to { let (a, b) = (h[i * n + p], h[i * n + q]); h[i * n + p] = a.mul(g.0).add(b.mul(g.1)); h[i * n + q] = b.mul(g.0.conj()).sub(a.mul(g.1.conj())); } }
    for c in 0..n.saturating_sub(2) { for i in (c + 2..n).rev() {
        if h[i * n + c].abs() == 0.0 { continue; }
        let g = giv(h[(i - 1) * n + c], h[i * n + c]);
        left(&mut h, n, i - 1, i, g, 0); right(&mut h, n, i - 1, i, g, n); right(&mut z, n, i - 1, i, g, n);
        h[i * n + c] = C(0.0, 0.0);
    } }
    let nrm = h.iter().map(|x| x.abs().powi(2)).sum::<f64>().sqrt();
    let (mut hi, mut it) = (n - 1, 0);
    while hi > 0 {
        let mut l = hi;
        while l > 0 {
            let mut s = h[(l - 1) * n + l - 1].abs() + h[l * n + l].abs();
            if s == 0.0 { s = nrm; }
            if h[l * n + l - 1].abs() <= f64::EPSILON * s { h[l * n + l - 1] = C(0.0, 0.0); break; }
            l -= 1;
        }
        if l == hi { hi -= 1; it = 0; continue; }
        it += 1;
        if it > 300 { return Err("eig: tidak konvergen".into()); }
        // geseran Wilkinson; geseran darurat untuk memecah siklus
        let (p, q, r, s) = (h[(hi - 1) * n + hi - 1], h[(hi - 1) * n + hi], h[hi * n + hi - 1], h[hi * n + hi]);
        let mu = if it % 11 == 10 { s.add(C(r.abs(), 0.0)) } else {
            let t = p.sub(s).sc(0.5);
            let d = t.mul(t).add(q.mul(r)).sqrt();
            let (u, v) = (t.add(d), t.sub(d));
            let w = if u.abs() > v.abs() { u } else { v };
            if w.abs() == 0.0 { s } else { s.sub(q.mul(r).div(w)) }
        };
        for i in l..=hi { h[i * n + i] = h[i * n + i].sub(mu); }
        let mut gs = vec![];
        for k in l..hi { let g = giv(h[k * n + k], h[(k + 1) * n + k]); left(&mut h, n, k, k + 1, g, k); gs.push(g); }
        for (j, g) in gs.into_iter().enumerate() { let k = l + j; right(&mut h, n, k, k + 1, g, (k + 2).min(hi + 1)); right(&mut z, n, k, k + 1, g, n); }
        for i in l..=hi { h[i * n + i] = h[i * n + i].add(mu); }
    }
    let w: Vec<C> = (0..n).map(|i| h[i * n + i]).collect();
    let mut vec = vec![C(0.0, 0.0); n * n];
    for k in 0..n {
        let mut x = vec![C(0.0, 0.0); n];
        x[k] = C(1.0, 0.0);
        for i in (0..k).rev() {
            let s = (i + 1..=k).fold(C(0.0, 0.0), |s, j| s.add(h[i * n + j].mul(x[j])));
            let mut d = w[k].sub(w[i]);
            if d.abs() < f64::EPSILON * nrm.max(1e-300) { d = C(f64::EPSILON * nrm.max(1e-300), 0.0); }
            x[i] = s.div(d);
        }
        let y: Vec<C> = (0..n).map(|i| (0..n).fold(C(0.0, 0.0), |s, j| s.add(z[i * n + j].mul(x[j])))).collect();
        let big = y.iter().cloned().fold(C(0.0, 0.0), |m, c| if c.abs() > m.abs() * (1.0 + 1e-9) { c } else { m });
        let nr = y.iter().map(|c| c.abs().powi(2)).sum::<f64>().sqrt();
        let ph = big.conj().sc(1.0 / big.abs());
        for i in 0..n { vec[i * n + k] = y[i].mul(ph).sc(1.0 / nr); }
    }
    let clean = |c: C| if c.1.abs() <= 1e-13 * c.0.abs().max(1e-3 * nrm) { C(c.0, 0.0) } else { c };
    let mut o: Vec<usize> = (0..n).collect();
    let w: Vec<C> = w.into_iter().map(clean).collect();
    o.sort_by(|&i, &j| if (w[i].0 - w[j].0).abs() > 1e-10 * nrm.max(1e-300) { w[i].0.total_cmp(&w[j].0) } else { w[i].1.total_cmp(&w[j].1) });
    let mut vs = vec![C(0.0, 0.0); n * n];
    for (j, &p) in o.iter().enumerate() { for i in 0..n { vs[i * n + j] = vec[i * n + p]; } }
    Ok((o.iter().map(|&i| w[i]).collect(), vs))
}
/// Akar polinom, koefisien dari pangkat tertinggi.
pub fn roots(c: &[f64]) -> Result<Vec<C>, String> {
    let c: Vec<f64> = c.iter().cloned().skip_while(|x| *x == 0.0).collect();
    if c.is_empty() { return Err("roots: semua koefisien nol".into()); }
    let z = c.iter().rev().take_while(|x| **x == 0.0).count();
    let c = &c[..c.len() - z];
    let n = c.len() - 1;
    let mut r = vec![C(0.0, 0.0); z];
    if n > 0 {
        let mut m = M::zeros(n, n);
        for j in 0..n { m.data[j] = -c[j + 1] / c[0]; }
        for i in 1..n { m.data[i * n + i - 1] = 1.0; }
        r.extend(eig(&m)?.0);
    }
    Ok(r)
}
pub fn expm(a: &M) -> Result<M, String> {
    let n = sq(a, "expm")?;
    let nr = (0..n).map(|i| a.data[i * n..(i + 1) * n].iter().map(|x| x.abs()).sum::<f64>()).fold(0.0, f64::max);
    if !(nr < 1e6) { return Err("expm: norma matriks terlalu besar".into()); }
    let s = if nr > 0.25 { (nr / 0.25).log2().ceil() as i32 } else { 0 };
    let b = axpby(a, 0.5f64.powi(s), a, 0.0);
    let (mut t, mut e) = (eye(n), eye(n));
    for k in 1..=14 { t = mm(&t, &b); for x in &mut t.data { *x /= k as f64; } e = e.add(&t); }
    for _ in 0..s { e = mm(&e, &e); }
    Ok(e)
}
pub fn kron(a: &M, b: &M) -> M {
    let (r, c) = (a.rows * b.rows, a.cols * b.cols);
    let mut o = M::zeros(r, c);
    for i in 0..r { for j in 0..c { o.data[i * c + j] = a.data[i / b.rows * a.cols + j / b.cols] * b.data[i % b.rows * b.cols + j % b.cols]; } }
    o
}
/// A X + X A' + Q = 0
pub fn lyap(a: &M, q: &M) -> Result<M, String> {
    let n = sq(a, "lyap")?;
    if q.rows != n || q.cols != n { return Err("lyap: Q harus seukuran A".into()); }
    if n > 40 { // iterasi fungsi tanda matriks; A harus stabil
        let bad = || "lyap: untuk ukuran ini A harus stabil (bagian riil semua nilai eigen < 0)".to_string();
        let (mut z, mut w) = (a.clone(), q.clone());
        for _ in 0..100 {
            let i = inv(&z).map_err(|_| bad())?;
            let c = (fro(&i) / fro(&z)).sqrt();
            let y = axpby(&z, 0.5 * c, &i, 0.5 / c);
            w = axpby(&w, 0.5 * c, &mm(&mm(&i, &w), &i.transpose()), 0.5 / c);
            let d = fro(&y.sub(&z)) / fro(&y);
            z = y;
            if d < 1e-13 { break; }
        }
        let x = axpby(&w, 0.5, &w, 0.0);
        let r = mm(a, &x).add(&mm(&x, &a.transpose())).add(q);
        return if fro(&r) < 1e-7 * (fro(q) + fro(a) * fro(&x)) { Ok(x) } else { Err(bad()) };
    }
    let k = kron(a, &eye(n)).add(&kron(&eye(n), a));
    let x = solve(&k, &M::from_vec(n * n, 1, q.data.iter().map(|x| -x).collect())).map_err(|e| format!("lyap: {}", e))?;
    Ok(M::of(n, n, x.data))
}
/// Riccati aljabar kontinu; (K, P) dengan u = -K x.
pub fn lqr(a: &M, b: &M, q: &M, r: &M) -> Result<(M, M), String> {
    let n = sq(a, "lqr")?;
    let m = b.cols;
    if b.rows != n || q.rows != n || q.cols != n || r.rows != m || r.cols != m { return Err("lqr(A, B, Q, R): ukuran tidak cocok".into()); }
    chol(r).map_err(|_| "lqr: R harus simetris definit positif")?;
    let g = mm(b, &solve(r, &b.transpose())?);
    let mut s = M::zeros(2 * n, 2 * n);
    for i in 0..n { for j in 0..n {
        s.data[i * 2 * n + j] = a.data[i * n + j]; s.data[i * 2 * n + n + j] = -g.data[i * n + j];
        s.data[(n + i) * 2 * n + j] = -q.data[i * n + j]; s.data[(n + i) * 2 * n + n + j] = -a.data[j * n + i];
    } }
    let bad = |_| "lqr: tidak ada solusi penstabil (periksa apakah (A, B) dapat distabilkan dan Q teramati)".to_string();
    for _ in 0..100 {
        let si = inv(&s).map_err(bad)?;
        let c = (fro(&si) / fro(&s)).sqrt();
        let t = axpby(&s, 0.5 * c, &si, 0.5 / c);
        let d = fro(&t.sub(&s)) / fro(&t);
        s = t;
        if d < 1e-13 { break; }
    }
    let (mut l, mut h) = (M::zeros(2 * n, n), M::zeros(2 * n, n));
    for i in 0..2 * n { for j in 0..n { l.data[i * n + j] = s.data[i * 2 * n + n + j] + (i == n + j) as u8 as f64; h.data[i * n + j] = -s.data[i * 2 * n + j] - (i == j) as u8 as f64; } }
    let p = mm(&pinv(&l)?, &h);
    let p = axpby(&p, 0.5, &p.transpose(), 0.5);
    let k = solve(r, &mm(&b.transpose(), &p))?;
    let res = mm(&a.transpose(), &p).add(&mm(&p, a)).add(q).sub(&mm(&mm(&p, &g), &p));
    let stable = eig(&a.sub(&mm(b, &k)))?.0.iter().all(|c| c.0 < 0.0);
    if !stable || !(fro(&res) < 1e-6 * (1.0 + fro(q) + fro(&p))) { return Err(bad(String::new())); }
    Ok((k, p))
}
