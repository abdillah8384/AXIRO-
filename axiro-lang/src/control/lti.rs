//! Sistem linear x' = A x + B u, y = C x + D u (kontinu) atau x+ = A x + B u (diskret); SISO sampai MIMO.
//!
//! Rujukan: Kailath, *Linear Systems* (1980); Zhou, Doyle & Glover, *Robust and Optimal Control* (1996);
//! Emami-Naeini & Van Dooren, Automatica 18 (1982); Boyd & Balakrishnan, Syst. Control Lett. 15 (1990);
//! Chu, Fan & Lin, Int. J. Control 77 (2004) untuk algoritme penggandaan Riccati diskret.
use crate::linalg::{self as la, axpby, eye, inv, mm, solve, C};
use crate::tensor::Tensor as M;

pub type R<T> = Result<T, String>;
#[derive(Clone, Debug)]
pub struct Ss { pub a: M, pub b: M, pub c: M, pub d: M, /** 0 = kontinu */ pub ts: f64 }

pub fn t(a: &M) -> M { a.transpose() }
pub fn add(a: &M, b: &M) -> M { axpby(a, 1.0, b, 1.0) }
pub fn sub(a: &M, b: &M) -> M { axpby(a, 1.0, b, -1.0) }
pub fn sc(a: &M, k: f64) -> M { axpby(a, k, a, 0.0) }
pub fn sym(a: &M) -> M { axpby(a, 0.5, &t(a), 0.5) }
/// Potongan baris r0..r1, kolom c0..c1.
pub fn cut(a: &M, r0: usize, r1: usize, c0: usize, c1: usize) -> M { let mut o = M::zeros(r1 - r0, c1 - c0); for i in r0..r1 { for j in c0..c1 { o.data[(i - r0) * (c1 - c0) + j - c0] = a.data[i * a.cols + j]; } } o }
/// Matriks balok.
pub fn blk(rows: &[&[&M]]) -> M {
    let h: usize = rows.iter().map(|r| r.iter().map(|m| m.rows).max().unwrap_or(0)).sum();
    let w: usize = rows.iter().map(|r| r.iter().map(|m| m.cols).sum::<usize>()).max().unwrap_or(0);
    let mut o = M::zeros(h, w);
    let mut y = 0;
    for r in rows { let mut x = 0; for m in *r { for i in 0..m.rows { for j in 0..m.cols { o.data[(y + i) * w + x + j] = m.data[i * m.cols + j]; } } x += m.cols; } y += r.iter().map(|m| m.rows).max().unwrap_or(0); }
    o
}
pub fn z(r: usize, c: usize) -> M { M::zeros(r, c) }
pub fn maxabs(a: &M) -> f64 { a.data.iter().fold(0.0, |m, v| m.max(v.abs())) }
pub fn psd(a: &M) -> bool { la::eigh(&sym(a)).map(|e| e.0.iter().all(|v| *v >= -1e-9 * (1.0 + maxabs(a)))).unwrap_or(false) }

impl Ss {
    pub fn new(a: M, b: M, c: M, d: Option<M>, ts: f64) -> R<Ss> {
        let n = a.rows;
        if a.cols != n { return Err(format!("A harus persegi, bukan {}x{}", a.rows, a.cols)); }
        // vektor yang ditulis sebagai daftar boleh berupa baris atau kolom
        let fix = |m: M, r: Option<usize>, c: Option<usize>| if (r.is_some_and(|r| m.rows != r) || c.is_some_and(|c| m.cols != c)) && (m.rows == 1 || m.cols == 1) { t(&m) } else { m };
        let (b, c) = (fix(b, Some(n), None), fix(c, None, Some(n)));
        if b.rows != n { return Err(format!("B punya {} baris, seharusnya {}", b.rows, n)); }
        if c.cols != n { return Err(format!("C punya {} kolom, seharusnya {}", c.cols, n)); }
        let d = match d { None => z(c.rows, b.cols), Some(d) if d.data.len() == 1 && d.data[0] == 0.0 => z(c.rows, b.cols), Some(d) => fix(d, Some(c.rows), Some(b.cols)) };
        if (d.rows, d.cols) != (c.rows, b.cols) { return Err(format!("D berukuran {}x{}, seharusnya {}x{}", d.rows, d.cols, c.rows, b.cols)); }
        if !(ts >= 0.0) { return Err("Ts harus >= 0".into()); }
        Ok(Ss { a, b, c, d, ts })
    }
    pub fn n(&self) -> usize { self.a.rows }
    pub fn m(&self) -> usize { self.b.cols }
    pub fn p(&self) -> usize { self.c.rows }
    pub fn gain(d: M, ts: f64) -> Ss { Ss { a: z(0, 0), b: z(0, d.cols), c: z(d.rows, 0), d, ts } }
    pub fn poles(&self) -> R<Vec<C>> { if self.n() == 0 { Ok(vec![]) } else { Ok(la::eig(&self.a)?.0) } }
    pub fn stable(&self) -> R<bool> { Ok(self.poles()?.iter().all(|p| if self.ts > 0.0 { p.0.hypot(p.1) < 1.0 - 1e-12 } else { p.0 < -1e-12 })) }
    pub fn dual(&self) -> Ss { Ss { a: t(&self.a), b: t(&self.c), c: t(&self.b), d: t(&self.d), ts: self.ts } }
    fn same(&self, o: &Ss) -> R<f64> { if self.ts == o.ts { Ok(self.ts) } else if self.n() == 0 { Ok(o.ts) } else if o.n() == 0 { Ok(self.ts) } else { Err(format!("waktu cuplik berbeda: {} dan {}", self.ts, o.ts)) } }
    /// Keluaran `self` masuk ke `g`: hasilnya g * self.
    pub fn then(&self, g: &Ss) -> R<Ss> {
        let ts = self.same(g)?;
        if g.n() == 0 && g.d.data.len() == 1 && self.p() != 1 { return Ok(Ss { c: sc(&self.c, g.d.data[0]), d: sc(&self.d, g.d.data[0]), ts, ..self.clone() }); }
        if g.m() != self.p() { return Err(format!("hubungan seri: {} keluaran masuk ke {} masukan", self.p(), g.m())); }
        Ok(Ss { a: blk(&[&[&self.a, &z(self.n(), g.n())], &[&mm(&g.b, &self.c), &g.a]]), b: blk(&[&[&self.b], &[&mm(&g.b, &self.d)]]), c: blk(&[&[&mm(&g.d, &self.c), &g.c]]), d: mm(&g.d, &self.d), ts })
    }
    pub fn plus(&self, g: &Ss, s: f64) -> R<Ss> {
        let ts = self.same(g)?;
        if (g.m(), g.p()) != (self.m(), self.p()) { return Err("hubungan paralel butuh jumlah masukan dan keluaran yang sama".into()); }
        Ok(Ss { a: blk(&[&[&self.a, &z(self.n(), g.n())], &[&z(g.n(), self.n()), &g.a]]), b: blk(&[&[&self.b], &[&g.b]]), c: blk(&[&[&self.c, &sc(&g.c, s)]]), d: axpby(&self.d, 1.0, &g.d, s), ts })
    }
    /// Umpan balik negatif: y = G (r - K y).
    pub fn feedback(&self, k: &Ss, sg: f64) -> R<Ss> {
        let ts = self.same(k)?;
        if (k.m(), k.p()) != (self.p(), self.m()) { return Err(format!("umpan balik: G {}x{} butuh K {}x{}, bukan {}x{}", self.p(), self.m(), self.m(), self.p(), k.p(), k.m())); }
        // u = r + sg*(Ck xk + Dk y), y = C x + D u
        let e = inv(&axpby(&eye(self.m()), 1.0, &mm(&k.d, &self.d), -sg)).map_err(|_| "umpan balik tidak terdefinisi (loop aljabar singular)".to_string())?;
        let (ux, uk) = (sc(&mm(&e, &mm(&k.d, &self.c)), sg), sc(&mm(&e, &k.c), sg));
        let (yx, yk, yr) = (add(&self.c, &mm(&self.d, &ux)), mm(&self.d, &uk), mm(&self.d, &e));
        Ok(Ss { a: blk(&[&[&add(&self.a, &mm(&self.b, &ux)), &mm(&self.b, &uk)], &[&mm(&k.b, &yx), &add(&k.a, &mm(&k.b, &yk))]]), b: blk(&[&[&mm(&self.b, &e)], &[&mm(&k.b, &yr)]]), c: blk(&[&[&yx, &yk]]), d: yr, ts })
    }
    /// H(jw) atau H(e^{jw Ts}): bagian riil dan imajiner.
    pub fn at(&self, w: f64) -> R<(M, M)> { let (r, i) = if self.ts > 0.0 { let a = w * self.ts; (a.cos(), a.sin()) } else { (0.0, w) }; self.eval(r, i) }
    pub fn eval(&self, re: f64, im: f64) -> R<(M, M)> {
        let (n, m, p) = (self.n(), self.m(), self.p());
        if n == 0 { return Ok((self.d.clone(), z(p, m))); }
        // [reI-A, -imI; imI, reI-A] [Xr; Xi] = [B; 0]
        let e = axpby(&eye(n), re, &self.a, -1.0);
        let k = blk(&[&[&e, &sc(&eye(n), -im)], &[&sc(&eye(n), im), &e]]);
        let x = solve(&k, &blk(&[&[&self.b], &[&z(n, m)]])).map_err(|_| format!("tanggapan frekuensi tak hingga: ada pole di {} + {}j", re, im))?;
        Ok((add(&mm(&self.c, &cut(&x, 0, n, 0, m)), &self.d), mm(&self.c, &cut(&x, n, 2 * n, 0, m))))
    }
    pub fn dc(&self) -> R<M> { let (r, _) = if self.ts > 0.0 { self.eval(1.0, 0.0) } else { self.eval(0.0, 0.0) }.map_err(|_| "penguatan DC tak hingga (ada integrator)".to_string())?; Ok(r) }
    /// Nol transmisi lewat penyusutan pensil sistem.
    pub fn zeros(&self) -> R<Vec<C>> {
        let s = squash(self)?;
        let s = squash(&s.dual())?.dual();
        if s.n() == 0 { return Ok(vec![]); }
        if s.d.rows != s.d.cols { return Ok(vec![]); }
        Ok(if s.d.rows == 0 { la::eig(&s.a)?.0 } else { la::eig(&sub(&s.a, &mm(&s.b, &solve(&s.d, &s.c)?)))?.0 })
    }
    pub fn ctrb(&self) -> M { let mut v = self.b.clone(); let mut o = v.clone(); for _ in 1..self.n() { v = mm(&self.a, &v); o = blk(&[&[&o, &v]]); } o }
    pub fn obsv(&self) -> M { t(&self.dual().ctrb()) }
    /// Basis ortonormal ruang bagian terkendali.
    fn reach(&self) -> R<M> {
        let tol = 1e-9;
        let sa = maxabs(&self.a).max(1.0);
        let mut v = orth(&self.b, tol * maxabs(&self.b).max(1e-300))?;
        loop { let k = v.cols; if k == 0 || k == self.n() { return Ok(v); } let w = blk(&[&[&v, &sc(&mm(&self.a, &v), 1.0 / sa)]]); v = orth(&w, tol)?; if v.cols <= k { return Ok(v); } }
    }
    pub fn minreal(&self) -> R<Ss> {
        let half = |s: &Ss| -> R<Ss> { if s.n() == 0 { return Ok(s.clone()); } let v = s.reach()?; if v.cols == s.n() { return Ok(s.clone()); } Ok(Ss { a: mm(&t(&v), &mm(&s.a, &v)), b: mm(&t(&v), &s.b), c: mm(&s.c, &v), d: s.d.clone(), ts: s.ts }) };
        Ok(half(&half(self)?.dual())?.dual())
    }
    pub fn controllable(&self) -> R<bool> { Ok(self.reach()?.cols == self.n()) }
    pub fn observable(&self) -> R<bool> { self.dual().controllable() }
    /// Gramian keterkendalian; keteramatan lewat sistem dual.
    pub fn gram(&self) -> R<M> {
        if !self.stable()? { return Err("gramian butuh sistem stabil".into()); }
        let q = mm(&self.b, &t(&self.b));
        Ok(sym(&if self.ts > 0.0 { dlyap(&self.a, &q)? } else { la::lyap(&self.a, &q)? }))
    }
    pub fn hsv(&self) -> R<Vec<f64>> { let e = la::eig(&mm(&self.gram()?, &self.dual().gram()?))?.0; let mut v: Vec<f64> = e.iter().map(|c| c.0.max(0.0).sqrt()).collect(); v.sort_by(|a, b| b.total_cmp(a)); Ok(v) }
    /// Reduksi orde dengan pemangkasan seimbang.
    pub fn balred(&self, k: usize) -> R<Ss> {
        let (p, q) = (self.gram()?, self.dual().gram()?);
        let half = |m: &M| -> R<M> { let (w, v) = la::eigh(m)?; let mut o = v.clone(); for j in 0..w.len() { for i in 0..m.rows { o.data[i * m.rows + j] *= w[j].max(0.0).sqrt(); } } Ok(o) };
        let (lp, lq) = (half(&p)?, half(&q)?);
        let (u, s, v) = la::svd(&mm(&t(&lq), &lp))?;
        let k = k.min(s.iter().filter(|x| **x > 1e-12 * s[0]).count());
        let mut d = z(k, k);
        for i in 0..k { d.data[i * k + i] = 1.0 / s[i].sqrt(); }
        let n = self.n();
        let (tr, tl) = (mm(&lp, &mm(&cut(&v, 0, n, 0, k), &d)), mm(&mm(&d, &t(&cut(&u, 0, n, 0, k))), &t(&lq)));
        Ok(Ss { a: mm(&tl, &mm(&self.a, &tr)), b: mm(&tl, &self.b), c: mm(&self.c, &tr), d: self.d.clone(), ts: self.ts })
    }
    pub fn h2(&self) -> R<f64> {
        if !self.stable()? { return Ok(f64::INFINITY); }
        if self.ts == 0.0 && maxabs(&self.d) > 0.0 { return Ok(f64::INFINITY); }
        if self.n() == 0 { return Ok(la::fro(&self.d)); }
        let w = add(&mm(&self.c, &mm(&self.gram()?, &t(&self.c))), &mm(&self.d, &t(&self.d)));
        Ok((0..w.rows).map(|i| w.data[i * w.rows + i]).sum::<f64>().max(0.0).sqrt())
    }
    /// Norm H-tak-hingga dan frekuensi puncaknya, lewat pembagian dua pada matriks Hamilton.
    pub fn hinf(&self) -> R<(f64, f64)> {
        if self.ts > 0.0 { let (v, w) = self.d2c_bilinear()?.hinf()?; return Ok((v, 2.0 * w.atan() / self.ts)); }
        if !self.stable()? { return Ok((f64::INFINITY, f64::NAN)); }
        let sig = |w: f64| -> R<f64> { sigma_max(&self.at(w)?) };
        let sd = la::svd(&self.d).map(|s| s.1.first().copied().unwrap_or(0.0)).unwrap_or(0.0);
        let (mut lo, mut wp) = (sd, f64::INFINITY);
        if self.n() == 0 { return Ok((sd, 0.0)); }
        let pol = self.poles()?;
        for w in pol.iter().map(|p| p.0.hypot(p.1)).chain(pol.iter().map(|p| p.1.abs())).chain([0.0]) { let v = sig(w)?; if v > lo { lo = v; wp = w; } }
        if lo == 0.0 { return Ok((0.0, 0.0)); }
        for _ in 0..60 {
            let g = lo * (1.0 + 1e-8);
            // Frekuensi tempat nilai singular memotong g
            let r = axpby(&sc(&eye(self.m()), g * g), 1.0, &mm(&t(&self.d), &self.d), -1.0);
            let ri = inv(&r)?;
            let a = add(&self.a, &mm(&self.b, &mm(&ri, &mm(&t(&self.d), &self.c))));
            let q = mm(&t(&self.c), &mm(&add(&eye(self.p()), &mm(&self.d, &mm(&ri, &t(&self.d)))), &self.c));
            let h = blk(&[&[&a, &mm(&self.b, &mm(&ri, &t(&self.b)))], &[&sc(&q, -1.0), &sc(&t(&a), -1.0)]]);
            let e = la::eig(&h)?.0;
            let big = e.iter().map(|c| c.0.hypot(c.1)).fold(0.0, f64::max);
            let mut w: Vec<f64> = e.iter().filter(|c| c.0.abs() < 1e-7 * big.max(1e-12) && c.1 >= 0.0).map(|c| c.1).collect();
            w.sort_by(f64::total_cmp);
            let mut best = lo;
            for k in 0..w.len() { for q in [w[k], if k + 1 < w.len() { 0.5 * (w[k] + w[k + 1]) } else { w[k] * 0.5 }] { let v = sig(q)?; if v > best { best = v; wp = q; } } }
            if best <= lo * (1.0 + 1e-9) { break; }
            lo = best;
        }
        Ok((lo, wp))
    }
    fn d2c_bilinear(&self) -> R<Ss> {
        // s = (z - 1)/(z + 1)
        let n = self.n();
        if n == 0 { return Ok(Ss { ts: 0.0, ..self.clone() }); }
        let q = inv(&add(&self.a, &eye(n)))?;
        let a = mm(&q, &sub(&self.a, &eye(n)));
        let r = 2f64.sqrt();
        Ok(Ss { b: sc(&mm(&q, &self.b), r), c: sc(&mm(&self.c, &q), r), d: sub(&self.d, &mm(&self.c, &mm(&q, &self.b))), a, ts: 0.0 })
    }
    pub fn c2d(&self, h: f64, how: &str) -> R<Ss> {
        if self.ts > 0.0 { return Err("sistem sudah diskret".into()); }
        if !(h > 0.0) { return Err("Ts harus > 0".into()); }
        let (n, m) = (self.n(), self.m());
        if how == "tustin" {
            let q = inv(&axpby(&eye(n), 1.0, &self.a, -0.5 * h))?;
            let b = sc(&mm(&q, &self.b), h.sqrt());
            return Ok(Ss { a: mm(&q, &axpby(&eye(n), 1.0, &self.a, 0.5 * h)), d: add(&self.d, &sc(&mm(&self.c, &mm(&q, &self.b)), 0.5 * h)), c: sc(&mm(&self.c, &q), h.sqrt()), b, ts: h });
        }
        let e = la::expm(&sc(&blk(&[&[&self.a, &self.b], &[&z(m, n), &z(m, m)]]), h))?;
        Ok(Ss { a: cut(&e, 0, n, 0, n), b: cut(&e, 0, n, n, n + m), c: self.c.clone(), d: self.d.clone(), ts: h })
    }
    /// Simulasi terhadap masukan `u` (baris = waktu); kontinu memakai ZOH antar titik yang berjarak sama.
    pub fn lsim(&self, u: &M, dt: f64, x0: &[f64]) -> R<(M, M)> {
        let g = if self.ts > 0.0 || self.n() == 0 { self.clone() } else { self.c2d(dt, "zoh")? };
        if u.cols != g.m() { return Err(format!("u punya {} kolom, seharusnya {} masukan", u.cols, g.m())); }
        if x0.len() != g.n() { return Err(format!("x0 punya {} nilai, seharusnya {}", x0.len(), g.n())); }
        let mut x = M::from_vec(g.n(), 1, x0.to_vec());
        let (mut ys, mut xs) = (vec![], vec![]);
        for k in 0..u.rows { let v = M::from_vec(u.cols, 1, u.data[k * u.cols..(k + 1) * u.cols].to_vec()); xs.extend(&x.data); ys.extend(add(&mm(&g.c, &x), &mm(&g.d, &v)).data); x = add(&mm(&g.a, &x), &mm(&g.b, &v)); }
        Ok((M::from_vec(u.rows, g.p(), ys), M::from_vec(u.rows, g.n(), xs)))
    }
    /// Waktu simulasi yang wajar dari pole paling lambat.
    pub fn horizon(&self) -> R<f64> {
        let p = self.poles()?;
        let rate = p.iter().map(|c| if self.ts > 0.0 { -c.0.hypot(c.1).max(1e-12).ln() / self.ts } else { -c.0 }).map(f64::abs).filter(|r| *r > 1e-6).fold(f64::INFINITY, f64::min);
        Ok(if rate.is_finite() { 8.0 / rate } else if self.ts > 0.0 { 100.0 * self.ts } else { 10.0 })
    }
}

fn orth(a: &M, tol: f64) -> R<M> { if a.rows == 0 || a.cols == 0 || maxabs(a) == 0.0 { return Ok(z(a.rows, 0)); } let (u, s, _) = la::svd(a)?; let k = s.iter().filter(|x| **x > tol.max(1e-13 * s[0])).count(); Ok(cut(&u, 0, a.rows, 0, k)) }
/// Basis ortonormal penuh yang kolom awalnya merentang kolom `v`.
fn complete(v: &M) -> R<M> { let n = v.rows; let k = v.cols; if k == 0 { return Ok(eye(n)); } let p = sub(&eye(n), &mm(v, &t(v))); let w = orth(&p, 1e-8)?; Ok(blk(&[&[v, &cut(&w, 0, n, 0, n - k)]])) }

/// Satu arah penyusutan: hasilnya D berpangkat baris penuh.
fn squash(s: &Ss) -> R<Ss> {
    let mut s = s.clone();
    let big = maxabs(&s.a).max(maxabs(&s.b)).max(maxabs(&s.c)).max(maxabs(&s.d)).max(1e-300);
    let tol = 1e-10 * big;
    loop {
        if s.p() == 0 { return Ok(s); }
        let u = complete(&orth(&s.d, tol)?)?;
        let r = orth(&s.d, tol)?.cols;
        let (c, d) = (mm(&t(&u), &s.c), mm(&t(&u), &s.d));
        let (p, n, m) = (s.p(), s.n(), s.m());
        let (c1, c2, d1) = (cut(&c, 0, r, 0, n), cut(&c, r, p, 0, n), cut(&d, 0, r, 0, m));
        let v2 = orth(&t(&c2), tol)?;
        let k = v2.cols;
        if k == 0 || n == 0 { return Ok(Ss { c: c1, d: d1, ..s }); }
        // kolom awal V merentang baris C2; sisanya ruang nol C2
        let v = complete(&v2)?;
        let w = blk(&[&[&cut(&v, 0, n, k, n), &v2]]);
        let (a, b, c1) = (mm(&t(&w), &mm(&s.a, &w)), mm(&t(&w), &s.b), mm(&c1, &w));
        let q = n - k;
        s = Ss { a: cut(&a, 0, q, 0, q), b: cut(&b, 0, q, 0, m), c: blk(&[&[&cut(&c1, 0, r, 0, q)], &[&cut(&a, q, n, 0, q)]]), d: blk(&[&[&d1], &[&cut(&b, q, n, 0, m)]]), ts: s.ts };
    }
}

pub fn sigma_all(h: &(M, M)) -> R<Vec<f64>> { let e = blk(&[&[&h.0, &sc(&h.1, -1.0)], &[&h.1, &h.0]]); Ok(la::svd(&e)?.1.into_iter().step_by(2).collect()) }
pub fn sigma_max(h: &(M, M)) -> R<f64> { Ok(sigma_all(h)?.first().copied().unwrap_or(0.0)) }

// ---- fungsi alih
pub fn poly(r: &[C]) -> Vec<f64> { let mut p = vec![(1.0, 0.0)]; for z in r { let mut q = vec![(0.0, 0.0); p.len() + 1]; for (i, c) in p.iter().enumerate() { q[i].0 += c.0; q[i].1 += c.1; q[i + 1].0 -= c.0 * z.0 - c.1 * z.1; q[i + 1].1 -= c.0 * z.1 + c.1 * z.0; } p = q; } p.into_iter().map(|c| c.0).collect() }
pub fn tf2ss(num: &[f64], den: &[f64], ts: f64) -> R<Ss> {
    let den: Vec<f64> = den.iter().copied().skip_while(|v| *v == 0.0).collect();
    let num: Vec<f64> = num.iter().copied().skip_while(|v| *v == 0.0).collect();
    if den.is_empty() { return Err("penyebut fungsi alih nol".into()); }
    if num.len() > den.len() { return Err("fungsi alih tidak proper: derajat pembilang melebihi penyebut".into()); }
    let n = den.len() - 1;
    let a: Vec<f64> = den.iter().map(|v| v / den[0]).collect();
    let mut b = vec![0.0; n + 1 - num.len()];
    b.extend(num.iter().map(|v| v / den[0]));
    let d = b[0];
    let (mut am, mut bm, mut cm) = (z(n, n), z(n, 1), z(1, n));
    for j in 0..n { am.data[j] = -a[j + 1]; cm.data[j] = b[j + 1] - d * a[j + 1]; }
    for i in 1..n { am.data[i * n + i - 1] = 1.0; }
    if n > 0 { bm.data[0] = 1.0; }
    Ok(Ss { a: am, b: bm, c: cm, d: M::from_vec(1, 1, vec![d]), ts })
}
/// Pembilang dan penyebut dari masukan j ke keluaran i.
pub fn ss2tf(s: &Ss, i: usize, j: usize) -> R<(Vec<f64>, Vec<f64>)> {
    let n = s.n();
    let d = s.d.data[i * s.m() + j];
    if n == 0 { return Ok((vec![d], vec![1.0])); }
    let (b, c) = (cut(&s.b, 0, n, j, j + 1), cut(&s.c, i, i + 1, 0, n));
    let den = poly(&la::eig(&s.a)?.0);
    let q = poly(&la::eig(&sub(&s.a, &mm(&b, &c)))?.0);
    let mut num: Vec<f64> = q.iter().zip(&den).map(|(q, a)| q - a + d * a).collect();
    let big = num.iter().chain(&den).fold(0.0f64, |m, v| m.max(v.abs()));
    for v in &mut num { if v.abs() < 1e-11 * big { *v = 0.0; } }
    let k = num.iter().take_while(|v| **v == 0.0).count().min(num.len() - 1);
    Ok((num[k..].to_vec(), den))
}

// ---- persamaan matriks
/// X = A X A' + Q
pub fn dlyap(a: &M, q: &M) -> R<M> {
    let n = a.rows;
    if la::eig(a)?.0.iter().all(|c| c.0.hypot(c.1) < 0.9999) {
        let (mut x, mut p) = (q.clone(), a.clone());
        for _ in 0..60 { let d = mm(&p, &mm(&x, &t(&p))); x = add(&x, &d); if maxabs(&d) <= 1e-17 * maxabs(&x) { break; } p = mm(&p, &p); }
        return Ok(x);
    }
    let k = sub(&eye(n * n), &la::kron(a, a));
    Ok(M::from_vec(n, n, solve(&k, &M::from_vec(n * n, 1, q.data.clone().into())).map_err(|_| "dlyap: persamaan singular".to_string())?.data.into()))
}
/// A X + X B = C
pub fn sylvester(a: &M, b: &M, c: &M) -> R<M> { let (n, m) = (a.rows, b.rows); let k = add(&la::kron(a, &eye(m)), &la::kron(&eye(n), &t(b))); Ok(M::from_vec(n, m, solve(&k, &M::from_vec(n * m, 1, c.data.clone().into()))?.data.into())) }
/// A'X + X A - X G X + Q = 0 dengan A - G X stabil; G boleh tak tentu tanda.
pub fn are(a: &M, g: &M, q: &M) -> Option<M> {
    let n = a.rows;
    let mut s = blk(&[&[a, &sc(g, -1.0)], &[&sc(q, -1.0), &sc(&t(a), -1.0)]]);
    let e = la::eig(&s).ok()?.0;
    let big = e.iter().map(|c| c.0.hypot(c.1)).fold(0.0, f64::max);
    if e.iter().any(|c| c.0.abs() < 1e-10 * big) { return None; }
    for _ in 0..100 { let i = inv(&s).ok()?; let c = (la::fro(&i) / la::fro(&s)).sqrt(); let y = axpby(&s, 0.5 * c, &i, 0.5 / c); let d = la::fro(&sub(&y, &s)) / la::fro(&y); s = y; if d < 1e-13 { break; } }
    let l = blk(&[&[&cut(&s, 0, n, n, 2 * n)], &[&add(&cut(&s, n, 2 * n, n, 2 * n), &eye(n))]]);
    let r = blk(&[&[&add(&cut(&s, 0, n, 0, n), &eye(n))], &[&cut(&s, n, 2 * n, 0, n)]]);
    let x = sym(&mm(&la::pinv(&l).ok()?, &sc(&r, -1.0)));
    let res = add(&sub(&add(&mm(&t(a), &x), &mm(&x, a)), &mm(&x, &mm(g, &x))), q);
    let ok = la::eig(&sub(a, &mm(g, &x))).ok()?.0.iter().all(|c| c.0 < 0.0) && maxabs(&res) < 1e-5 * (1.0 + maxabs(q) + maxabs(a) * maxabs(&x));
    ok.then_some(x)
}
/// (K, P) untuk u = -K x pada x+ = A x + B u.
pub fn dlqr(a: &M, b: &M, q: &M, r: &M) -> R<(M, M)> {
    let n = a.rows;
    if b.rows != n || q.rows != n || q.cols != n || r.rows != b.cols || r.cols != b.cols { return Err("dlqr(A, B, Q, R): ukuran tidak cocok".into()); }
    la::chol(r).map_err(|_| "dlqr: R harus simetris definit positif")?;
    let (mut ak, mut g, mut h) = (a.clone(), mm(b, &solve(r, &t(b))?), sym(q));
    let bad = || "dlqr: tidak ada solusi penstabil (periksa keterkendalian dan Q)".to_string();
    for _ in 0..80 {
        let w = inv(&add(&eye(n), &mm(&g, &h))).map_err(|_| bad())?;
        let (wa, wg) = (mm(&w, &ak), mm(&w, &g));
        let g2 = add(&g, &mm(&ak, &mm(&wg, &t(&ak))));
        let dh = mm(&t(&ak), &mm(&h, &wa));
        ak = mm(&ak, &wa);
        g = sym(&g2);
        h = sym(&add(&h, &dh));
        if !maxabs(&h).is_finite() { return Err(bad()); }
        if maxabs(&dh) <= 1e-15 * maxabs(&h) { break; }
    }
    let k = solve(&add(r, &mm(&t(b), &mm(&h, b))), &mm(&t(b), &mm(&h, a)))?;
    if la::eig(&sub(a, &mm(b, &k)))?.0.iter().any(|c| c.0.hypot(c.1) >= 1.0) { return Err(bad()); }
    Ok((k, h))
}
/// K sehingga pole A - B K sama dengan `p` (SISO atau MIMO).
pub fn place(a: &M, b: &M, p: &[C]) -> R<M> {
    let (n, m) = (a.rows, b.cols);
    if p.len() != n { return Err(format!("place: butuh {} pole, diberikan {}", n, p.len())); }
    let s = Ss { a: a.clone(), b: b.clone(), c: eye(n), d: z(n, m), ts: 0.0 };
    if !s.controllable()? { return Err("place: (A, B) tidak terkendali, jadi sebagian pole tidak dapat dipindahkan".into()); }
    // Matriks sasaran: blok riil 1x1 / 2x2; pole kembar dihubungkan (Jordan)
    let mut l = z(n, n);
    let mut q: Vec<C> = p.to_vec();
    q.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.abs().total_cmp(&b.1.abs())).then(a.1.total_cmp(&b.1)));
    let mut i = 0;
    let mut last: Option<(f64, f64)> = None;
    while i < n {
        let c = q[i];
        if c.1.abs() < 1e-12 { l.data[i * n + i] = c.0; if last == Some((c.0, 0.0)) { l.data[(i - 1) * n + i] = 1.0; } last = Some((c.0, 0.0)); i += 1; }
        else {
            if i + 1 >= n || (q[i + 1].0 - c.0).abs() > 1e-9 || (q[i + 1].1 + c.1).abs() > 1e-9 { return Err("place: pole kompleks harus berpasangan sekawan".into()); }
            let w = c.1.abs();
            for (r, k, v) in [(0, 0, c.0), (0, 1, w), (1, 0, -w), (1, 1, c.0)] { l.data[(i + r) * n + i + k] = v; }
            if last == Some((c.0, w)) { l.data[(i - 2) * n + i] = 1.0; l.data[(i - 1) * n + i + 1] = 1.0; }
            last = Some((c.0, w));
            i += 2;
        }
    }
    let mut seed = 0x1234_5678_9abc_def1u64;
    let mut rnd = || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; (seed % 2_000_001) as f64 / 1e6 - 1.0 };
    let mut best: Option<(f64, M)> = None;
    for k in 0..12 {
        let k0 = if k % 2 == 0 { z(m, n) } else { let s = 0.3 * (1.0 + maxabs(a)) / (1e-9 + maxabs(b)); M::from_vec(m, n, (0..m * n).map(|_| s * rnd()).collect()) };
        let g = M::from_vec(m, n, (0..m * n).map(|_| rnd()).collect());
        let a0 = sub(a, &mm(b, &k0));
        let Ok(x) = sylvester(&a0, &sc(&l, -1.0), &mm(b, &g)) else { continue };
        let Ok(kt) = solve(&t(&x), &t(&g)) else { continue };
        let kk = add(&k0, &t(&kt));
        let Ok(e) = la::eig(&sub(a, &mm(b, &kk))) else { continue };
        // Selisih polinom karakteristik, tahan terhadap urutan pole
        let (u, v) = (poly(&e.0), poly(p));
        let er = u.iter().zip(&v).map(|(x, y)| (x - y).abs() / (1.0 + y.abs())).fold(0.0, f64::max) + 1e-13 * maxabs(&kk);
        if best.as_ref().is_none_or(|b| er < b.0) { best = Some((er, kk)); }
    }
    match best { Some((e, k)) if e < 1e-4 => Ok(k), _ => Err("place: gagal menempatkan pole dengan teliti; untuk pole kembar lebih banyak dari jumlah masukan, geser sedikit salah satunya".into()) }
}
