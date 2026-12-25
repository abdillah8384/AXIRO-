#[cfg(feature = "parallel")]
use rayon::prelude::*;

use std::ops::{Deref, DerefMut};
use std::sync::Arc;

/// Larik yang dibagi pakai. Menyalin variabel atau memberikannya ke fungsi hanya menyalin satu penunjuk;
/// isinya baru digandakan ketika salah satu pemakai mengubahnya, sehingga arti program tidak berubah.
pub struct Shared<T>(Arc<Vec<T>>);
pub type Buf = Shared<f64>;
impl<T> Clone for Shared<T> { fn clone(&self) -> Self { Shared(self.0.clone()) } }
impl<T> Default for Shared<T> { fn default() -> Self { Shared(Arc::new(Vec::new())) } }
impl<T: std::fmt::Debug> std::fmt::Debug for Shared<T> { fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result { self.0.fmt(f) } }
impl<T> From<Vec<T>> for Shared<T> { fn from(v: Vec<T>) -> Self { Shared(Arc::new(v)) } }
impl<T: Clone> From<Shared<T>> for Vec<T> { fn from(v: Shared<T>) -> Self { Arc::try_unwrap(v.0).unwrap_or_else(|a| (*a).clone()) } }
impl<T> Deref for Shared<T> { type Target = Vec<T>; fn deref(&self) -> &Vec<T> { &self.0 } }
impl<T: Clone> DerefMut for Shared<T> { #[inline(always)]
    fn deref_mut(&mut self) -> &mut Vec<T> {
        if Arc::strong_count(&self.0) != 1 { self.0 = Arc::new((*self.0).clone()); }
        std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
        // SAFETY: Shared tidak pernah membuat Weak, dan `&mut self` memegang satu-satunya pemilik
        unsafe { &mut *(Arc::as_ptr(&self.0) as *mut Vec<T>) }
    } }
impl<T: Clone> IntoIterator for Shared<T> { type Item = T; type IntoIter = std::vec::IntoIter<T>; fn into_iter(self) -> Self::IntoIter { Vec::from(self).into_iter() } }
impl<'a, T> IntoIterator for &'a Shared<T> { type Item = &'a T; type IntoIter = std::slice::Iter<'a, T>; fn into_iter(self) -> Self::IntoIter { self.0.iter() } }
impl<'a, T: Clone> IntoIterator for &'a mut Shared<T> { type Item = &'a mut T; type IntoIter = std::slice::IterMut<'a, T>; fn into_iter(self) -> Self::IntoIter { (**self).iter_mut() } }
impl<T> FromIterator<T> for Shared<T> { fn from_iter<I: IntoIterator<Item = T>>(i: I) -> Self { Shared(Arc::new(i.into_iter().collect())) } }
impl<T: PartialEq> PartialEq for Shared<T> { fn eq(&self, o: &Self) -> bool { self.0 == o.0 } }
impl<T> Shared<T> {
    /// Isi yang boleh diubah tanpa menyalin; `None` bila masih dipakai pihak lain.
    pub fn sole(&mut self) -> Option<&mut Vec<T>> { Arc::get_mut(&mut self.0) }
}
impl<T: Clone> Shared<T> {
    /// Ambil isinya sebagai Vec; disalin hanya bila masih dipakai pihak lain.
    pub fn take(&mut self) -> Vec<T> { std::mem::take(self).into() }
}

#[derive(Clone, Debug)]
pub struct Tensor {
    pub data: Buf,
    pub rows: usize,
    pub cols: usize,
}

/// Kernel inner-loop ramah SIMD (LLVM auto-vectorization ke AVX2/NEON FMA)
#[inline(always)]
pub fn axpy_simd(out_row: &mut [f64], b_row: &[f64], a: f64) {
    let mut o_chunks = out_row.chunks_exact_mut(4);
    let mut b_chunks = b_row.chunks_exact(4);

    for (o, b) in (&mut o_chunks).zip(&mut b_chunks) {
        o[0] = a.mul_add(b[0], o[0]);
        o[1] = a.mul_add(b[1], o[1]);
        o[2] = a.mul_add(b[2], o[2]);
        o[3] = a.mul_add(b[3], o[3]);
    }
    for (o, b) in o_chunks.into_remainder().iter_mut().zip(b_chunks.remainder()) {
        *o = a.mul_add(*b, *o);
    }
}

/// Satu baris hasil A @ B: out += sum_k a[k] * B[k, :]. Urutan dan pembulatan FMA sama dengan `axpy_simd`.
#[inline(always)]
fn row_body(out: &mut [f64], a: &[f64], b: &[f64], n: usize) {
    let out = &mut out[..n];
    let m = a.len() / 4 * 4;
    for k in (0..m).step_by(4) {
        let (b0, b1, b2, b3) = (&b[k * n..][..n], &b[(k + 1) * n..][..n], &b[(k + 2) * n..][..n], &b[(k + 3) * n..][..n]);
        for j in 0..n { out[j] = a[k + 3].mul_add(b3[j], a[k + 2].mul_add(b2[j], a[k + 1].mul_add(b1[j], a[k].mul_add(b0[j], out[j])))); }
    }
    for k in m..a.len() { let r = &b[k * n..][..n]; for j in 0..n { out[j] = a[k].mul_add(r[j], out[j]); } }
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn row_avx(out: &mut [f64], a: &[f64], b: &[f64], n: usize) { row_body(out, a, b, n) }
fn matmul_row(out: &mut [f64], a: &[f64], b: &[f64], n: usize) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") { return unsafe { row_avx(out, a, b, n) }; }
    row_body(out, a, b, n)
}

impl Tensor {
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self { data: vec![0.0; rows * cols].into(), rows, cols }
    }

    pub fn from_vec(rows: usize, cols: usize, data: Vec<f64>) -> Self { Self::of(rows, cols, data.into()) }

    /// Bungkus larik yang sudah ada tanpa menyalinnya.
    pub fn of(rows: usize, cols: usize, data: Buf) -> Self {
        assert_eq!(rows * cols, data.len(), "Dimensi tensor tidak cocok");
        Self { data, rows, cols }
    }

    /// Sebaran normal baku (rata-rata 0, simpangan baku 1); hasil sama untuk benih yang sama.
    pub fn randn(rows: usize, cols: usize, seed: u64) -> Self {
        let mut s = seed;
        let mut u = || { s = s.wrapping_add(0x9E37_79B9_7F4A_7C15); let mut z = s; z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9); z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB); ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64 };
        let mut data = Vec::with_capacity(rows * cols + 1);
        while data.len() < rows * cols { let (r, a) = ((-2.0 * (1.0 - u()).ln()).sqrt(), std::f64::consts::TAU * u()); data.push(r * a.cos()); data.push(r * a.sin()); }
        data.truncate(rows * cols);
        Self { data: data.into(), rows, cols }
    }

    /// MatMul CPU Single-Thread murni (baseline perbandingan)
    pub fn matmul_cpu_single(&self, other: &Tensor) -> Tensor {
        assert_eq!(self.cols, other.rows, "Shape mismatch untuk matmul (@)");
        let mut out = vec![0.0; self.rows * other.cols];
        let cols_a = self.cols;
        let cols_b = other.cols;
        if out.is_empty() { return Tensor { data: out.into(), rows: self.rows, cols: cols_b }; }

        for (i, out_row) in out.chunks_exact_mut(cols_b).enumerate() {
            let a_row_offset = i * cols_a;
            matmul_row(out_row, &self.data[a_row_offset..a_row_offset + cols_a], &other.data, cols_b);
        }
        Tensor { data: out.into(), rows: self.rows, cols: cols_b }
    }

    /// MatMul Paralel CPU (Rayon Multi-Core) + SIMD FMA
    pub fn matmul_cpu_parallel(&self, other: &Tensor) -> Tensor {
        assert_eq!(self.cols, other.rows, "Shape mismatch untuk matmul (@)");
        let mut out = vec![0.0; self.rows * other.cols];
        let cols_a = self.cols;
        let cols_b = other.cols;

        #[cfg(feature = "parallel")]
        {
            out.par_chunks_mut(cols_b).enumerate().for_each(|(i, out_row)| {
                let a_row_offset = i * cols_a;
                matmul_row(out_row, &self.data[a_row_offset..a_row_offset + cols_a], &other.data, cols_b);
            });
            return Tensor { data: out.into(), rows: self.rows, cols: cols_b };
        }

        #[cfg(not(feature = "parallel"))]
        self.matmul_cpu_single(other)
    }

    pub fn matmul(&self, other: &Tensor) -> Tensor {
        if self.rows * other.cols >= 4096 {
            self.matmul_cpu_parallel(other)
        } else {
            self.matmul_cpu_single(other)
        }
    }

    pub fn transpose(&self) -> Tensor {
        let mut out = vec![0.0; self.rows * self.cols];
        for i in 0..self.rows {
            for j in 0..self.cols {
                out[j * self.rows + i] = self.data[i * self.cols + j];
            }
        }
        Tensor { data: out.into(), rows: self.cols, cols: self.rows }
    }

    pub fn relu(&self) -> Tensor {
        #[cfg(feature = "parallel")]
        let data: Vec<f64> = if self.data.len() >= 16_384 {
            self.data.par_iter().map(|&x| x.max(0.0)).collect()
        } else {
            self.data.iter().map(|&x| x.max(0.0)).collect()
        };

        #[cfg(not(feature = "parallel"))]
        let data: Vec<f64> = self.data.iter().map(|&x| x.max(0.0)).collect();

        Tensor { data: data.into(), rows: self.rows, cols: self.cols }
    }

    pub fn sigmoid(&self) -> Tensor {
        #[cfg(feature = "parallel")]
        let data: Vec<f64> = if self.data.len() >= 16_384 {
            self.data.par_iter().map(|&x| 1.0 / (1.0 + (-x).exp())).collect()
        } else {
            self.data.iter().map(|&x| 1.0 / (1.0 + (-x).exp())).collect()
        };

        #[cfg(not(feature = "parallel"))]
        let data: Vec<f64> = self.data.iter().map(|&x| 1.0 / (1.0 + (-x).exp())).collect();

        Tensor { data: data.into(), rows: self.rows, cols: self.cols }
    }

    pub fn add(&self, other: &Tensor) -> Tensor {
        assert_eq!(self.data.len(), other.data.len());
        let data: Vec<f64> = self.data.iter().zip(&other.data).map(|(a, b)| a + b).collect();
        Tensor { data: data.into(), rows: self.rows, cols: self.cols }
    }

    pub fn sub(&self, other: &Tensor) -> Tensor {
        assert_eq!(self.data.len(), other.data.len());
        let data: Vec<f64> = self.data.iter().zip(&other.data).map(|(a, b)| a - b).collect();
        Tensor { data: data.into(), rows: self.rows, cols: self.cols }
    }

    pub fn mse(&self, target: &Tensor) -> f64 {
        let sum: f64 = self.data.iter().zip(&target.data)
            .map(|(p, y)| (p - y).powi(2))
            .sum();
        sum / (self.data.len() as f64)
    }

    pub fn norm_l2(&self) -> f64 {
        self.data.iter().map(|&x| x * x).sum::<f64>().sqrt()
    }
}

pub fn train_mlp_xor(epochs: usize, lr: f64) -> (f64, Vec<f64>) {
    let x = Tensor::from_vec(4, 2, vec![0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0]);
    let y = Tensor::from_vec(4, 1, vec![0.0, 1.0, 1.0, 0.0]);

    let mut w1 = Tensor::randn(2, 8, 42);
    let mut w2 = Tensor::randn(8, 1, 99);
    let mut loss = 0.0;

    for _ in 0..epochs {
        let a1 = x.matmul(&w1).sigmoid();
        let pred = a1.matmul(&w2).sigmoid();
        loss = pred.mse(&y);

        let mut dz2 = Tensor::zeros(4, 1);
        for i in 0..4 {
            let p = pred.data[i];
            dz2.data[i] = (p - y.data[i]) * p * (1.0 - p);
        }

        let dw2 = a1.transpose().matmul(&dz2);
        let da1 = dz2.matmul(&w2.transpose());

        let mut dz1 = Tensor::zeros(4, 8);
        for i in 0..dz1.data.len() {
            let a = a1.data[i];
            dz1.data[i] = da1.data[i] * a * (1.0 - a);
        }
        let dw1 = x.transpose().matmul(&dz1);

        for i in 0..w1.data.len() { w1.data[i] -= lr * dw1.data[i]; }
        for i in 0..w2.data.len() { w2.data[i] -= lr * dw2.data[i]; }
    }

    let final_pred = x.matmul(&w1).sigmoid().matmul(&w2).sigmoid();
    (loss, final_pred.data.into())
}
