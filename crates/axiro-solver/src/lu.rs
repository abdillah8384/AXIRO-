//! Faktorisasi LU jarang untuk matriks basis, dengan pivot Markowitz berambang dan pembaruan bentuk-hasil-kali.
//!
//! Rujukan: Markowitz, Management Science 3 (1957); Suhl & Suhl, ORSA J. Comput. 2 (1990);
//! Dantzig & Orchard-Hays, "The product form for the inverse in the simplex method" (1954).

use crate::sparse::Csc;

#[derive(Clone, Debug, Default)]
pub struct Lu {
    m: usize,
    /// Langkah eliminasi ke-k: baris pivot, posisi kolom pivot
    pr: Vec<usize>,
    pc: Vec<usize>,
    piv: Vec<f64>,
    /// Pengali L per langkah: (baris, l)
    l: Vec<Vec<(usize, f64)>>,
    /// Baris U per langkah tanpa pivot: (posisi kolom, u)
    u: Vec<Vec<(usize, f64)>>,
    /// Pembaruan: posisi r, alpha_r, entri alpha lain
    eta: Vec<(usize, f64, Vec<(usize, f64)>)>,
}

impl Lu {
    /// Faktorkan kolom `cols` dari [A | I]. Bila singular, mengembalikan pasangan
    /// (posisi kolom bermasalah, baris tak terpivot) agar pemanggil menggantinya dengan slack.
    pub fn factor(a: &Csc, cols: &[usize]) -> Result<Lu, Vec<(usize, usize)>> {
        let m = a.m;
        let mut rows: Vec<Vec<(usize, f64)>> = vec![vec![]; m];
        let mut cpat: Vec<Vec<usize>> = vec![vec![]; m]; // baris (mungkin usang) di tiap posisi kolom
        let mut cc = vec![0usize; m];
        for (p, &j) in cols.iter().enumerate() {
            if j >= a.n { rows[j - a.n].push((p, 1.0)); cpat[p].push(j - a.n); cc[p] = 1; }
            else { for (r, v) in a.col(j) { if v != 0.0 { rows[r].push((p, v)); cpat[p].push(r); cc[p] += 1; } } }
        }
        let mut f = Lu { m, ..Default::default() };
        let (mut rdone, mut cdone) = (vec![false; m], vec![false; m]);
        let mut col1: Vec<usize> = (0..m).filter(|&p| cc[p] == 1).collect();
        let mut row1: Vec<usize> = (0..m).filter(|&r| rows[r].len() == 1).collect();
        // Baris menurut banyak entri (dihapus malas)
        let mut byr: Vec<Vec<usize>> = vec![vec![]; m + 1];
        for r in 0..m { byr[rows[r].len()].push(r); }
        let mut pos: Vec<usize> = vec![usize::MAX; m];
        let mut failed = false;
        while f.pr.len() < m {
            let mut pick: Option<(usize, usize)> = None;
            while let Some(p) = col1.pop() {
                if cdone[p] || cc[p] != 1 { continue; }
                if let Some(&r) = cpat[p].iter().find(|&&r| !rdone[r] && rows[r].iter().any(|e| e.0 == p)) {
                    let v = rows[r].iter().find(|e| e.0 == p).unwrap().1.abs();
                    if v > 1e-9 { pick = Some((r, p)); break; }
                }
            }
            if pick.is_none() { while let Some(r) = row1.pop() { if !rdone[r] && rows[r].len() == 1 && rows[r][0].1.abs() > 1e-9 { pick = Some((r, rows[r][0].0)); break; } } }
            if pick.is_none() {
                // Markowitz: telusuri beberapa baris terpendek
                let (mut best, mut seen) = (f64::INFINITY, 0);
                let mut bv = 0.0;
                'k: for k in 1..=m {
                    let mut q = 0;
                    while q < byr[k].len() {
                        let r = byr[k][q];
                        if rdone[r] || rows[r].len() != k { byr[k].swap_remove(q); continue; }
                        q += 1;
                        let mx = rows[r].iter().fold(0.0f64, |a, e| a.max(e.1.abs()));
                        if mx < 1e-9 { continue; }
                        for &(p, v) in &rows[r] {
                            if v.abs() < 0.1 * mx { continue; }
                            let c = (k - 1) as f64 * (cc[p] - 1) as f64;
                            if c < best || (c == best && v.abs() > bv) { best = c; bv = v.abs(); pick = Some((r, p)); }
                        }
                        seen += 1;
                        if seen >= 6 || best <= ((k - 1) * (k - 1)) as f64 { break 'k; }
                    }
                }
            }
            let Some((r, p)) = pick else { failed = true; break };
            let mut row = std::mem::take(&mut rows[r]);
            let k = row.iter().position(|e| e.0 == p).unwrap();
            let pv = row.swap_remove(k).1;
            rdone[r] = true; cdone[p] = true;
            for &(q, _) in &row { cc[q] -= 1; if cc[q] == 1 { col1.push(q); } }
            let mut l = vec![];
            for i in std::mem::take(&mut cpat[p]) {
                if rdone[i] { continue; }
                let Some(k) = rows[i].iter().position(|e| e.0 == p) else { continue };
                let v = rows[i].swap_remove(k).1;
                let g = v / pv;
                l.push((i, g));
                if !row.is_empty() {
                    for (k, e) in rows[i].iter().enumerate() { pos[e.0] = k; }
                    for &(q, u) in &row {
                        if pos[q] != usize::MAX { rows[i][pos[q]].1 -= g * u; }
                        else { rows[i].push((q, -g * u)); cpat[q].push(i); cc[q] += 1; }
                    }
                    for e in &rows[i] { pos[e.0] = usize::MAX; }
                    let ri = &mut rows[i];
                    let mut k = 0;
                    while k < ri.len() { if ri[k].1.abs() < 1e-14 { let q = ri.swap_remove(k).0; cc[q] -= 1; cpat[q].retain(|&t| t != i); if cc[q] == 1 { col1.push(q); } } else { k += 1; } }
                }
                byr[rows[i].len()].push(i);
                if rows[i].len() == 1 { row1.push(i); }
            }
            f.pr.push(r); f.pc.push(p); f.piv.push(pv); f.l.push(l); f.u.push(row);
        }
        if failed {
            let r: Vec<usize> = (0..m).filter(|&r| !rdone[r]).collect();
            return Err((0..m).filter(|&p| !cdone[p]).zip(r).collect());
        }
        Ok(f)
    }
    pub fn updates(&self) -> usize { self.eta.len() }

    /// B x = b. Masukan berindeks baris, keluaran berindeks posisi basis.
    pub fn ftran(&self, b: &mut [f64], x: &mut [f64]) {
        for k in 0..self.m { let v = b[self.pr[k]]; if v != 0.0 { for &(i, l) in &self.l[k] { b[i] -= l * v; } } }
        for k in (0..self.m).rev() {
            let mut v = b[self.pr[k]];
            for &(p, u) in &self.u[k] { v -= u * x[p]; }
            x[self.pc[k]] = v / self.piv[k];
        }
        for (r, ar, e) in &self.eta { let v = x[*r] / ar; if v != 0.0 { for &(i, a) in e { x[i] -= a * v; } } x[*r] = v; }
    }
    /// B' y = c. Masukan berindeks posisi basis (rusak), keluaran berindeks baris.
    pub fn btran(&self, c: &mut [f64], y: &mut [f64]) {
        for (r, ar, e) in self.eta.iter().rev() { let mut v = c[*r]; for &(i, a) in e { v -= a * c[i]; } c[*r] = v / ar; }
        for k in 0..self.m {
            let v = c[self.pc[k]] / self.piv[k];
            if v != 0.0 { for &(p, u) in &self.u[k] { c[p] -= u * v; } }
            y[self.pr[k]] = v;
        }
        for k in (0..self.m).rev() { let mut v = y[self.pr[k]]; for &(i, l) in &self.l[k] { v -= l * y[i]; } y[self.pr[k]] = v; }
    }
    /// Kolom di posisi r diganti; `alpha` = B^{-1} a_masuk.
    pub fn update(&mut self, r: usize, alpha: &[f64]) {
        let e = alpha.iter().enumerate().filter(|(i, a)| *i != r && a.abs() > 1e-14).map(|(i, a)| (i, *a)).collect();
        self.eta.push((r, alpha[r], e));
    }
}
