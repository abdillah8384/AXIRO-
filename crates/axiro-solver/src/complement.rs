//! Utilitas komplementaritas (bi-level KKT) dan amplop bilinear McCormick untuk mesin optimasi AXIRO.
//!
//! Seluruh rumus berasal dari literatur standar:
//! - Amplop konveks/konkaf McCormick (G. P. McCormick, 1976, *Math. Program.* 10, 147–175).
//! - Presolve batas interval untuk kendala pertidaksamaan pengikut dan aturan percabangan
//!   komplementaritas pelanggaran terbesar (Fortuny-Amat & McCarl, 1981; Bard, 1998).

/// Status cabang pasangan komplementaritas `p >= 0, q >= 0, p * q = 0`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PairStatus {
    /// Kedua sisi bebas (>= 0); belum dicabangkan.
    Active,
    /// Sisi primal dikunci `p = 0`.
    PrimalZero,
    /// Sisi dual dikunci `q = 0`.
    DualZero,
}

/// Satu potongan linear `sum(coef * z[idx]) <= rhs`.
#[derive(Clone, Debug)]
pub struct LinearCut {
    pub coeffs: Vec<(usize, f64)>,
    pub rhs: f64,
}

/// Empat potongan amplop McCormick untuk relasi bilinear `w = x * y` pada kotak `[xl, xh] x [yl, yh]`.
///
/// 1. `w >= xl*y + yl*x - xl*yl`  <=>  `yl*x + xl*y - w <= xl*yl`
/// 2. `w >= xh*y + yh*x - xh*yh`  <=>  `yh*x + xh*y - w <= xh*yh`
/// 3. `w <= xh*y + yl*x - xh*yl`  <=>  `-yl*x - xh*y + w <= -xh*yl`
/// 4. `w <= xl*y + yh*x - xl*yh`  <=>  `-yh*x - xl*y + w <= -xl*yh`
pub fn mccormick_cuts(x: usize, y: usize, w: usize, xl: f64, xh: f64, yl: f64, yh: f64) -> Vec<LinearCut> {
    if !(xl.is_finite() && xh.is_finite() && yl.is_finite() && yh.is_finite()) {
        return Vec::new();
    }
    vec![
        LinearCut { coeffs: vec![(x, yl), (y, xl), (w, -1.0)], rhs: xl * yl },
        LinearCut { coeffs: vec![(x, yh), (y, xh), (w, -1.0)], rhs: xh * yh },
        LinearCut { coeffs: vec![(x, -yl), (y, -xh), (w, 1.0)], rhs: -xh * yl },
        LinearCut { coeffs: vec![(x, -yh), (y, -xl), (w, 1.0)], rhs: -xl * yh },
    ]
}

/// Presolve komplementaritas berbasis aritmetika interval pada baris pertidaksamaan pengikut `a'z + c <= 0`.
///
/// Jika batas atas aktivitas `max(a'z + c) < -tol` di seluruh kotak `[lo, hi]`, maka kendala tersebut
/// selalu longgar secara ketat (`p = -(a'z + c) > 0`), sehingga menurut komplementaritas KKT pengali
/// dualnya pasti nol (`PairStatus::DualZero`).
pub fn presolve_complementarity(rows: &[(&[(usize, f64)], f64)], lo: &[f64], hi: &[f64], tol: f64) -> Vec<PairStatus> {
    rows.iter()
        .map(|&(terms, c)| {
            let mut hi_act = c;
            for &(i, a) in terms {
                let bound = if a >= 0.0 { hi[i] } else { lo[i] };
                if !bound.is_finite() {
                    hi_act = f64::INFINITY;
                    break;
                }
                hi_act += a * bound;
            }
            if hi_act < -tol {
                PairStatus::DualZero
            } else {
                PairStatus::Active
            }
        })
        .collect()
}

/// Pilih pasangan komplementaritas `Active` dengan pelanggaran `min(p_k, q_k)` terbesar di atas `tol`.
pub fn select_branch_pair(statuses: &[PairStatus], primal_slacks: &[f64], dual_lambdas: &[f64], tol: f64) -> Option<usize> {
    let mut best: Option<(usize, f64)> = None;
    for (k, &st) in statuses.iter().enumerate() {
        if st != PairStatus::Active {
            continue;
        }
        let p = primal_slacks.get(k).copied().unwrap_or(0.0).max(0.0);
        let q = dual_lambdas.get(k).copied().unwrap_or(0.0).max(0.0);
        let viol = p.min(q);
        if viol > tol && best.map_or(true, |(_, bv)| viol > bv) {
            best = Some((k, viol));
        }
    }
    best.map(|(k, _)| k)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mccormick_exact_at_corners() {
        let cuts = mccormick_cuts(0, 1, 2, -2.0, 3.0, 1.0, 4.0);
        assert_eq!(cuts.len(), 4);
        for &x in &[-2.0, 3.0] {
            for &y in &[1.0, 4.0] {
                let z = [x, y, x * y];
                for c in &cuts {
                    let lhs: f64 = c.coeffs.iter().map(|&(i, a)| a * z[i]).sum();
                    assert!(lhs <= c.rhs + 1e-12, "corner ({x},{y}) violated: {lhs} > {}", c.rhs);
                }
            }
        }
    }

    #[test]
    fn presolve_marks_strictly_slack_row_dual_zero() {
        let t0 = [(0usize, 1.0), (1, 1.0)];
        let t1 = [(0usize, 1.0)];
        let rows: Vec<(&[(usize, f64)], f64)> = vec![(&t0, -10.0), (&t1, -1.0)];
        let st = presolve_complementarity(&rows, &[0.0, 0.0], &[2.0, 2.0], 1e-7);
        assert_eq!(st, vec![PairStatus::DualZero, PairStatus::Active]);
    }

    #[test]
    fn branch_pair_picks_largest_violation() {
        let st = [PairStatus::PrimalZero, PairStatus::Active, PairStatus::Active];
        let p = [5.0, 0.2, 1.5];
        let q = [5.0, 0.8, 0.9];
        assert_eq!(select_branch_pair(&st, &p, &q, 1e-9), Some(2));
    }
}
