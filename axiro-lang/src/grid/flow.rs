//! Jaringan dan aliran daya: Newton-Raphson bentuk kutub, batas daya reaktif, dan aliran daya kontinuasi.
//!
//! Rujukan: Grainger & Stevenson, *Power System Analysis* (1994); Tinney & Hart (1967);
//! Ajjarapu & Christy, IEEE Trans. Power Syst. 7 (1992); Sauer & Pai, *Power System Dynamics and Stability* (1998).
use axiro_solver::lu::Lu;
use axiro_solver::sparse::Csc;

pub type R<T> = Result<T, String>;
pub type C = (f64, f64);
pub fn cm(a: C, b: C) -> C { (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0) }
pub fn ca(a: C, b: C) -> C { (a.0 + b.0, a.1 + b.1) }
pub fn cs(a: C, b: C) -> C { (a.0 - b.0, a.1 - b.1) }
pub fn cj(a: C) -> C { (a.0, -a.1) }
pub fn cd(a: C, b: C) -> C { let d = b.0 * b.0 + b.1 * b.1; ((a.0 * b.0 + a.1 * b.1) / d, (a.1 * b.0 - a.0 * b.1) / d) }
pub fn cabs(a: C) -> f64 { a.0.hypot(a.1) }

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind { Slack, Pv, Pq }
#[derive(Clone, Debug)]
pub struct Bus { pub id: i64, pub kind: Kind, pub v: f64, pub ang: f64, pub pg: f64, pub qg: f64, pub qmin: f64, pub qmax: f64, pub gs: f64, pub bs: f64 }
/// Beban pada titik kerja aliran daya (tegangan `v0`). Dalam simulasi: bagian impedansi dan arus konstan
/// untuk P (`kz`, `ki`) dan Q (`qz`, `qi`); sisanya daya konstan.
#[derive(Clone, Debug)]
pub struct Load { pub bus: usize, pub p: f64, pub q: f64, pub kz: f64, pub ki: f64, pub qz: f64, pub qi: f64, pub v0: f64 }
#[derive(Clone, Debug)]
pub struct Line { pub a: usize, pub b: usize, pub r: f64, pub x: f64, pub bc: f64, pub tap: f64, pub shift: f64, pub rate: f64, pub on: bool }
impl Line {
    /// (Yff, Yft, Ytf, Ytt)
    pub fn y(&self) -> [C; 4] {
        let y = cd((1.0, 0.0), (self.r, self.x));
        let t = (self.tap * self.shift.cos(), self.tap * self.shift.sin());
        let h = ca(y, (0.0, self.bc / 2.0));
        let m = |v: C| (-v.0, -v.1);
        [(h.0 / self.tap.powi(2), h.1 / self.tap.powi(2)), m(cd(y, cj(t))), m(cd(y, t)), h]
    }
}
#[derive(Clone, Debug, Default)]
pub struct Net { pub base: f64, pub freq: f64, pub bus: Vec<Bus>, pub load: Vec<Load>, pub line: Vec<Line> }

/// Matriks admitansi jarang: baris -> (kolom, nilai).
pub type Ybus = Vec<Vec<(usize, C)>>;
impl Net {
    pub fn at(&self, id: i64) -> R<usize> { self.bus.iter().position(|b| b.id == id).ok_or_else(|| format!("bus {} tidak ada", id)) }
    pub fn ybus(&self) -> Ybus {
        let mut y: Vec<std::collections::BTreeMap<usize, C>> = vec![Default::default(); self.bus.len()];
        let mut put = |i: usize, j: usize, v: C| { let e = y[i].entry(j).or_insert((0.0, 0.0)); *e = ca(*e, v); };
        for (i, b) in self.bus.iter().enumerate() { put(i, i, (b.gs, b.bs)); }
        for l in self.line.iter().filter(|l| l.on) { let y = l.y(); put(l.a, l.a, y[0]); put(l.a, l.b, y[1]); put(l.b, l.a, y[2]); put(l.b, l.b, y[3]); }
        y.into_iter().map(|r| r.into_iter().collect()).collect()
    }
    pub fn demand(&self, i: usize) -> C { self.load.iter().filter(|l| l.bus == i).fold((0.0, 0.0), |a, l| (a.0 + l.p, a.1 + l.q)) }
    /// Bus yang tersambung ke bus acuan.
    pub fn islands(&self) -> R<()> {
        let n = self.bus.len();
        let mut seen = vec![false; n];
        let mut q: Vec<usize> = (0..n).filter(|i| self.bus[*i].kind == Kind::Slack).collect();
        if q.is_empty() { return Err("belum ada bus acuan; tandai satu bus: bus 1, \"slack\", v=1.0".into()); }
        q.iter().for_each(|i| seen[*i] = true);
        while let Some(i) = q.pop() { for l in self.line.iter().filter(|l| l.on) { for (a, b) in [(l.a, l.b), (l.b, l.a)] { if a == i && !seen[b] { seen[b] = true; q.push(b); } } } }
        match (0..n).find(|i| !seen[*i]) { Some(i) => Err(format!("bus {} tidak tersambung ke bus acuan", self.bus[i].id)), None => Ok(()) }
    }
}

/// Selesaikan sistem jarang.
pub fn sparse_solve(n: usize, t: &[(usize, usize, f64)], b: &[f64]) -> Option<Vec<f64>> {
    let a = Csc::from_triplets(n, n, t);
    // Skala baris agar pivot sebanding
    let mut s = vec![0.0f64; n];
    for j in 0..n { for (i, v) in a.col(j) { s[i] = s[i].max(v.abs()); } }
    if s.iter().any(|v| !(*v > 0.0 && v.is_finite())) { return None; }
    let mut a = a;
    for k in 0..a.x.len() { a.x[k] /= s[a.i[k]]; }
    let lu = Lu::factor(&a, &(0..n).collect::<Vec<_>>()).ok()?;
    let go = |r: &[f64]| { let mut b: Vec<f64> = r.iter().zip(&s).map(|(b, s)| b / s).collect(); let mut x = vec![0.0; n]; lu.ftran(&mut b, &mut x); x };
    let mut x = go(b);
    // Satu penghalusan iteratif
    let mut r = b.to_vec();
    for j in 0..n { for (i, v) in a.col(j) { r[i] -= v * s[i] * x[j]; } }
    for (x, d) in x.iter_mut().zip(go(&r)) { *x += d; }
    x.iter().all(|v| v.is_finite()).then_some(x)
}

#[derive(Clone, Debug)]
pub struct Flow { pub v: Vec<f64>, pub th: Vec<f64>, pub pg: Vec<f64>, pub qg: Vec<f64>, pub iters: usize, pub err: f64, pub kind: Vec<Kind>, pub limited: Vec<i64> }
impl Flow { pub fn phasor(&self, i: usize) -> C { (self.v[i] * self.th[i].cos(), self.v[i] * self.th[i].sin()) } }

fn inject(y: &Ybus, v: &[f64], th: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let n = v.len();
    let (mut p, mut q) = (vec![0.0; n], vec![0.0; n]);
    for i in 0..n { for &(j, (g, b)) in &y[i] { let (s, c) = (th[i] - th[j]).sin_cos(); p[i] += v[i] * v[j] * (g * c + b * s); q[i] += v[i] * v[j] * (g * s - b * c); } }
    (p, q)
}

/// `scale`: (pengali tambahan beban dan pembangkit, arah beban per bus) untuk kontinuasi.
struct Run<'a> { net: &'a Net, y: Ybus, dl: Vec<C>, dg: Vec<f64> }
impl Run<'_> {
    /// Ketidakseimbangan dan Jacobian; urutan: sudut (bukan slack), lalu |V| (PQ).
    fn sys(&self, kind: &[Kind], v: &[f64], th: &[f64], lam: f64, qg: &[f64]) -> (Vec<usize>, Vec<usize>, Vec<f64>, Vec<(usize, usize, f64)>, Vec<f64>) {
        let n = v.len();
        let (p, q) = inject(&self.y, v, th);
        let (mut ia, mut iv) = (vec![usize::MAX; n], vec![usize::MAX; n]);
        let mut k = 0;
        for i in 0..n { if kind[i] != Kind::Slack { ia[i] = k; k += 1; } }
        for i in 0..n { if kind[i] == Kind::Pq { iv[i] = k; k += 1; } }
        let (mut f, mut dl, mut t) = (vec![0.0; k], vec![0.0; k], vec![]);
        for i in 0..n {
            let d = self.net.demand(i);
            if ia[i] != usize::MAX {
                f[ia[i]] = p[i] - self.net.bus[i].pg - lam * self.dg[i] + d.0 + lam * self.dl[i].0;
                dl[ia[i]] = self.dl[i].0 - self.dg[i];
            }
            if iv[i] != usize::MAX { f[iv[i]] = q[i] - qg[i] + d.1 + lam * self.dl[i].1; dl[iv[i]] = self.dl[i].1; }
            for &(j, (g, b)) in &self.y[i] {
                let (sn, c) = (th[i] - th[j]).sin_cos();
                let (dpa, dpv, dqa, dqv) = if i == j { (-q[i] - b * v[i] * v[i], p[i] / v[i] + g * v[i], p[i] - g * v[i] * v[i], q[i] / v[i] - b * v[i]) }
                    else { let (x, z) = (g * sn - b * c, g * c + b * sn); (v[i] * v[j] * x, v[i] * z, -v[i] * v[j] * z, v[i] * x) };
                if ia[i] != usize::MAX { if ia[j] != usize::MAX { t.push((ia[i], ia[j], dpa)); } if iv[j] != usize::MAX { t.push((ia[i], iv[j], dpv)); } }
                if iv[i] != usize::MAX { if ia[j] != usize::MAX { t.push((iv[i], ia[j], dqa)); } if iv[j] != usize::MAX { t.push((iv[i], iv[j], dqv)); } }
            }
        }
        (ia, iv, f, t, dl)
    }
    fn newton(&self, kind: &[Kind], v: &mut Vec<f64>, th: &mut Vec<f64>, lam: f64, qg: &[f64]) -> R<(usize, f64)> {
        for it in 0..40 {
            let (ia, iv, f, t, _) = self.sys(kind, v, th, lam, qg);
            let e = f.iter().fold(0.0f64, |a, b| a.max(b.abs()));
            if !e.is_finite() { break; }
            if e < 1e-10 { return Ok((it, e)); }
            let Some(d) = sparse_solve(f.len(), &t, &f) else { return Err("aliran daya: Jacobian singular (jaringan terlalu lemah atau di ujung kestabilan tegangan)".into()) };
            // Batasi langkah agar tidak melompat ke solusi tegangan rendah
            let big = (0..v.len()).filter(|i| iv[*i] != usize::MAX).map(|i| (d[iv[i]] / v[i]).abs()).fold(0.0, f64::max).max((0..v.len()).filter(|i| ia[*i] != usize::MAX).map(|i| d[ia[i]].abs() / 1.5).fold(0.0, f64::max));
            let a = if big > 0.4 { 0.4 / big } else { 1.0 };
            for i in 0..v.len() { if ia[i] != usize::MAX { th[i] -= a * d[ia[i]]; } if iv[i] != usize::MAX { v[i] -= a * d[iv[i]]; } }
        }
        Err("aliran daya tidak konvergen dalam 40 iterasi; periksa data beban, reaktansi, dan bus acuan".into())
    }
}

pub fn solve(net: &Net) -> R<Flow> {
    net.islands()?;
    let n = net.bus.len();
    let run = Run { net, y: net.ybus(), dl: vec![(0.0, 0.0); n], dg: vec![0.0; n] };
    let mut kind: Vec<Kind> = net.bus.iter().map(|b| b.kind).collect();
    let mut v: Vec<f64> = net.bus.iter().map(|b| if b.kind == Kind::Pq { 1.0 } else { b.v }).collect();
    let sl = net.bus.iter().find(|b| b.kind == Kind::Slack).unwrap().ang;
    let mut th: Vec<f64> = net.bus.iter().map(|b| if b.kind == Kind::Slack { b.ang } else { sl }).collect();
    let mut qg: Vec<f64> = net.bus.iter().map(|b| b.qg).collect();
    let mut total = 0;
    let mut hit = vec![0i8; n];
    for _ in 0..30 {
        let (it, err) = run.newton(&kind, &mut v, &mut th, 0.0, &qg)?;
        total += it;
        let (p, q) = inject(&run.y, &v, &th);
        let g: Vec<C> = (0..n).map(|i| { let d = net.demand(i); (p[i] + d.0, q[i] + d.1) }).collect();
        // Batas daya reaktif: PV <-> PQ
        let mut chg = false;
        for i in 0..n {
            let b = &net.bus[i];
            if b.kind != Kind::Pv { continue; }
            let g = g[i].1;
            if kind[i] == Kind::Pv && (g > b.qmax + 1e-7 || g < b.qmin - 1e-7) { kind[i] = Kind::Pq; hit[i] = if g > b.qmax { 1 } else { -1 }; qg[i] = if g > b.qmax { b.qmax } else { b.qmin }; chg = true; }
            else if kind[i] == Kind::Pq && ((hit[i] > 0 && v[i] > b.v + 1e-6) || (hit[i] < 0 && v[i] < b.v - 1e-6)) { kind[i] = Kind::Pv; v[i] = b.v; hit[i] = 0; chg = true; }
        }
        if chg { continue; }
        return Ok(Flow { pg: g.iter().map(|g| g.0).collect(), qg: g.iter().map(|g| g.1).collect(), v, th, iters: total, err, limited: (0..n).filter(|i| hit[*i] != 0).map(|i| net.bus[i].id).collect(), kind });
    }
    Err("aliran daya: penukaran batas daya reaktif tidak berhenti".into())
}

/// Aliran per saluran: (P dari, Q dari, P ke, Q ke).
pub fn branch(net: &Net, l: &Line, v: &dyn Fn(usize) -> C) -> [f64; 4] {
    let _ = net;
    if !l.on { return [0.0; 4]; }
    let y = l.y();
    let (a, b) = (v(l.a), v(l.b));
    let (i, j) = (ca(cm(y[0], a), cm(y[1], b)), ca(cm(y[2], a), cm(y[3], b)));
    let (s, t) = (cm(a, cj(i)), cm(b, cj(j)));
    [s.0, s.1, t.0, t.1]
}

/// Kurva P-V: (lambda, tegangan semua bus) sampai melewati titik maksimum. Beban naik menjadi (1 + lambda) kali.
pub fn continuation(net: &Net, only: Option<&[usize]>, share: bool) -> R<Vec<(f64, Vec<f64>)>> {
    let f0 = solve(net)?;
    let n = net.bus.len();
    let on = |i: usize| only.is_none_or(|o| o.contains(&i));
    let dl: Vec<C> = (0..n).map(|i| if on(i) { net.load.iter().filter(|l| l.bus == i).fold((0.0, 0.0), |a, l| (a.0 + l.p, a.1 + l.q)) } else { (0.0, 0.0) }).collect();
    let extra: f64 = dl.iter().map(|d| d.0).sum();
    if !(extra > 0.0) { return Err("tidak ada beban yang dinaikkan".into()); }
    let pg: f64 = net.bus.iter().filter(|b| b.pg > 0.0).map(|b| b.pg).sum::<f64>() + f0.pg.iter().zip(&net.bus).filter(|b| b.1.kind == Kind::Slack).map(|b| b.0.max(0.0)).sum::<f64>();
    let dg = net.bus.iter().map(|b| if share && b.kind == Kind::Pv && pg > 0.0 { b.pg.max(0.0) / pg * extra } else { 0.0 }).collect();
    let run = Run { net, y: net.ybus(), dl, dg };
    let kind = f0.kind.clone();
    let qg = f0.qg.clone();
    let (mut v, mut th, mut lam) = (f0.v, f0.th, 0.0);
    let mut out = vec![(0.0, v.clone())];
    let mut dir = 1.0;
    let mut h = 0.1;
    let mut top = 0.0f64;
    let mut past = false;
    let mut prev: Option<Vec<f64>> = None;
    for _ in 0..4000 {
        // Garis singgung dengan parameter panjang busur
        let (ia, iv, f, t, dl) = run.sys(&kind, &v, &th, lam, &qg);
        let m = f.len();
        let mut tt = t.clone();
        for (i, d) in dl.iter().enumerate() { if *d != 0.0 { tt.push((i, m, *d)); } }
        match &prev { None => tt.push((m, m, 1.0)), Some(p) => for (i, p) in p.iter().enumerate() { if *p != 0.0 { tt.push((m, i, *p)); } } }
        let mut b = vec![0.0; m + 1];
        b[m] = 1.0;
        let Some(mut z) = sparse_solve(m + 1, &tt, &b) else { break };
        let s = z.iter().map(|v| v * v).sum::<f64>().sqrt();
        z.iter_mut().for_each(|v| *v *= dir / s);
        dir = 1.0;
        let mut ok = false;
        while h > 1e-6 {
            let (mut v1, mut t1, mut l1) = (v.clone(), th.clone(), lam + h * z[m]);
            for i in 0..n { if ia[i] != usize::MAX { t1[i] += h * z[ia[i]]; } if iv[i] != usize::MAX { v1[i] += h * z[iv[i]]; } }
            // Koreksi tegak lurus garis singgung
            let mut good = false;
            for it in 0..12 {
                let (_, _, f, t, dl) = run.sys(&kind, &v1, &t1, l1, &qg);
                let mut r = f.clone();
                let mut g = z[m] * (l1 - lam) - h;
                for i in 0..n { if ia[i] != usize::MAX { g += z[ia[i]] * (t1[i] - th[i]); } if iv[i] != usize::MAX { g += z[iv[i]] * (v1[i] - v[i]); } }
                r.push(g);
                let e = r.iter().fold(0.0f64, |a, b| a.max(b.abs()));
                if e < 1e-9 { good = it < 11; break; }
                if !e.is_finite() || e > 1e3 { break; }
                let mut tt = t;
                for (i, d) in dl.iter().enumerate() { if *d != 0.0 { tt.push((i, m, *d)); } }
                for (i, p) in z.iter().enumerate() { if *p != 0.0 { tt.push((m, i, *p)); } }
                let Some(d) = sparse_solve(m + 1, &tt, &r) else { break };
                for i in 0..n { if ia[i] != usize::MAX { t1[i] -= d[ia[i]]; } if iv[i] != usize::MAX { v1[i] -= d[iv[i]]; } }
                l1 -= d[m];
            }
            // Puncak kurva didekati dengan langkah yang terus diperkecil
            if good && !past && l1 < lam { if h > 5e-4 { h *= 0.5; continue; } past = true; }
            if good && v1.iter().all(|v| *v > 0.0) { v = v1; th = t1; lam = l1; ok = true; break; }
            h *= 0.5;
        }
        if !ok { break; }
        prev = Some(z);
        out.push((lam, v.clone()));
        top = top.max(lam);
        h = (h * 1.3).min(0.1);
        if lam < 0.7 * top || lam < 0.0 { break; }
    }
    Ok(out)
}
