//! Kerucut matriks semidefinit positif untuk [`crate::ipm`], dengan skala Nesterov-Todd.
//!
//! Matriks simetris k x k disimpan sebagai segitiga atas kolom demi kolom; unsur luar diagonal dikali akar 2
//! sehingga hasil kali titik vektor sama dengan jejak hasil kali matriksnya.
//!
//! Rujukan: Nesterov & Todd, Math. Oper. Res. 22 (1997); Vandenberghe, "The CVXOPT linear and quadratic cone
//! program solvers" (2010), hanya rumusnya.

const Q: f64 = std::f64::consts::SQRT_2;
pub fn dim(k: usize) -> usize { k * (k + 1) / 2 }
pub fn mat(u: &[f64], k: usize) -> Vec<f64> { let mut m = vec![0.0; k * k]; let mut e = 0; for j in 0..k { for i in 0..=j { let v = if i == j { u[e] } else { u[e] / Q }; m[i * k + j] = v; m[j * k + i] = v; e += 1; } } m }
pub fn vec(m: &[f64], k: usize, o: &mut [f64]) { let mut e = 0; for j in 0..k { for i in 0..=j { o[e] = if i == j { m[i * k + j] } else { (m[i * k + j] + m[j * k + i]) / Q }; e += 1; } } }
pub fn mul(a: &[f64], b: &[f64], k: usize) -> Vec<f64> { let mut c = vec![0.0; k * k]; for i in 0..k { for t in 0..k { let v = a[i * k + t]; if v != 0.0 { for j in 0..k { c[i * k + j] += v * b[t * k + j]; } } } } c }
pub fn tr(a: &[f64], k: usize) -> Vec<f64> { let mut c = vec![0.0; k * k]; for i in 0..k { for j in 0..k { c[j * k + i] = a[i * k + j]; } } c }
/// L dengan A = L L'; `None` bila tidak definit positif.
pub fn chol(a: &[f64], k: usize) -> Option<Vec<f64>> {
    let mut l = vec![0.0; k * k];
    for i in 0..k { for j in 0..=i { let mut v = a[i * k + j]; for t in 0..j { v -= l[i * k + t] * l[j * k + t]; } if i == j { if !(v > 0.0) { return None; } l[i * k + i] = v.sqrt(); } else { l[i * k + j] = v / l[j * k + j]; } } }
    Some(l)
}
/// Nilai dan vektor eigen (kolom) matriks simetris lewat rotasi Jacobi.
pub fn eigh(a: &[f64], k: usize) -> (Vec<f64>, Vec<f64>) {
    let mut a = a.to_vec();
    let mut v = vec![0.0; k * k];
    for i in 0..k { v[i * k + i] = 1.0; }
    for _ in 0..60 {
        let off: f64 = (0..k).flat_map(|i| (0..i).map(move |j| (i, j))).map(|(i, j)| a[i * k + j] * a[i * k + j]).sum();
        let all: f64 = a.iter().map(|x| x * x).sum();
        if off <= 1e-30 * all || off == 0.0 { break; }
        for p in 0..k { for q in p + 1..k {
            let g = a[p * k + q];
            if g == 0.0 { continue; }
            let t = { let h = (a[q * k + q] - a[p * k + p]) / (2.0 * g); h.signum() / (h.abs() + (h * h + 1.0).sqrt()) };
            let t = if t == 0.0 { 1.0 } else { t };
            let c = 1.0 / (t * t + 1.0).sqrt();
            let s = t * c;
            for i in 0..k { let (x, y) = (a[i * k + p], a[i * k + q]); a[i * k + p] = c * x - s * y; a[i * k + q] = s * x + c * y; }
            for i in 0..k { let (x, y) = (a[p * k + i], a[q * k + i]); a[p * k + i] = c * x - s * y; a[q * k + i] = s * x + c * y; }
            for i in 0..k { let (x, y) = (v[i * k + p], v[i * k + q]); v[i * k + p] = c * x - s * y; v[i * k + q] = s * x + c * y; }
        } }
    }
    ((0..k).map(|i| a[i * k + i]).collect(), v)
}
pub fn min_eig(u: &[f64], k: usize) -> f64 { eigh(&mat(u, k), k).0.into_iter().fold(f64::INFINITY, f64::min) }

/// Skala: W(u) = R' U R, dengan W z = W^{-T} s = diag(lambda).
pub struct Nt { pub k: usize, pub r: Vec<f64>, pub ri: Vec<f64>, pub lam: Vec<f64> }
impl Nt {
    pub fn unit(k: usize) -> Nt { let mut r = vec![0.0; k * k]; for i in 0..k { r[i * k + i] = 1.0; } Nt { k, ri: r.clone(), r, lam: vec![1.0; k] } }
    pub fn new(s: &[f64], z: &[f64], k: usize) -> Option<Nt> {
        let (l1, l2) = (chol(&mat(s, k), k)?, chol(&mat(z, k), k)?);
        // SVD satu sisi (Jacobi) dari L2' L1 = U diag(lam) V'
        let mut a = mul(&tr(&l2, k), &l1, k);
        let mut v = vec![0.0; k * k];
        for i in 0..k { v[i * k + i] = 1.0; }
        for _ in 0..60 {
            let mut big = 0.0f64;
            for p in 0..k { for q in p + 1..k {
                let (mut x, mut y, mut g) = (0.0, 0.0, 0.0);
                for i in 0..k { x += a[i * k + p].powi(2); y += a[i * k + q].powi(2); g += a[i * k + p] * a[i * k + q]; }
                let c = g.abs() / (x * y).sqrt().max(1e-300);
                big = big.max(c);
                if c < 1e-15 { continue; }
                let h = (y - x) / (2.0 * g);
                let t = if h == 0.0 { 1.0 } else { h.signum() / (h.abs() + (h * h + 1.0).sqrt()) };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for m in [&mut a, &mut v] { for i in 0..k { let (x, y) = (m[i * k + p], m[i * k + q]); m[i * k + p] = c * x - s * y; m[i * k + q] = s * x + c * y; } }
            } }
            if big < 1e-15 { break; }
        }
        let lam: Vec<f64> = (0..k).map(|j| (0..k).map(|i| a[i * k + j].powi(2)).sum::<f64>().sqrt()).collect();
        if lam.iter().any(|l| !(*l > 0.0)) { return None; }
        // R = L1 V lam^-1/2,  R^-1 = lam^-1/2 U' L2',  U = A / lam
        let mut r = mul(&l1, &v, k);
        let mut ut = tr(&a, k);
        for i in 0..k { for j in 0..k { r[i * k + j] /= lam[j].sqrt(); ut[i * k + j] /= lam[i] * lam[i].sqrt(); } }
        let ri = mul(&ut, &tr(&l2, k), k);
        Some(Nt { k, r, ri, lam })
    }
    /// Unsur (e, f) dari W'W, e >= f menurut urutan segitiga atas.
    pub fn gram(&self) -> Vec<f64> {
        let k = self.k;
        let t = mul(&self.r, &tr(&self.r, k), k);
        let ix: Vec<(usize, usize)> = (0..k).flat_map(|j| (0..=j).map(move |i| (i, j))).collect();
        let mut o = Vec::with_capacity(dim(dim(k)));
        for (f, &(a, b)) in ix.iter().enumerate() { for &(i, j) in &ix[..=f] {
            let mut v = if a == b { t[i * k + a] * t[a * k + j] } else { (t[i * k + a] * t[b * k + j] + t[i * k + b] * t[a * k + j]) / Q };
            if i != j { v *= Q; }
            o.push(v);
        } }
        o
    }
    /// Sisi kanan korektor: W'( lam \ (-lam o lam - (W^-T ds) o (W dz) + sm I) )
    pub fn corr(&self, ds: &[f64], dz: &[f64], sm: f64, o: &mut [f64]) {
        let k = self.k;
        let a = mul(&mul(&self.ri, &mat(ds, k), k), &tr(&self.ri, k), k);
        let b = mul(&mul(&tr(&self.r, k), &mat(dz, k), k), &self.r, k);
        let (ab, ba) = (mul(&a, &b, k), mul(&b, &a, k));
        let mut x = vec![0.0; k * k];
        for i in 0..k { for j in 0..k {
            let mut v = -0.5 * (ab[i * k + j] + ba[i * k + j]);
            if i == j { v += sm - self.lam[i] * self.lam[i]; }
            x[i * k + j] = 2.0 * v / (self.lam[i] + self.lam[j]);
        } }
        vec(&mul(&mul(&self.r, &x, k), &tr(&self.r, k), k), k, o);
    }
}
pub fn max_step(u: &[f64], d: &[f64], k: usize) -> f64 {
    let Some(l) = chol(&mat(u, k), k) else { return 0.0 };
    // L^-1 D L^-T
    let mut m = mat(d, k);
    for _ in 0..2 { for c in 0..k { for i in 0..k { let mut v = m[i * k + c]; for t in 0..i { v -= l[i * k + t] * m[t * k + c]; } m[i * k + c] = v / l[i * k + i]; } } m = tr(&m, k); }
    for i in 0..k { for j in 0..i { let v = 0.5 * (m[i * k + j] + m[j * k + i]); m[i * k + j] = v; m[j * k + i] = v; } }
    let e = eigh(&m, k).0.into_iter().fold(f64::INFINITY, f64::min);
    if e < 0.0 { -1.0 / e } else { f64::INFINITY }
}
