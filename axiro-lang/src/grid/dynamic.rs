//! Dinamika elektromekanik: mesin sinkron, eksitasi, governor, PSS, dan pembangkit berbasis konverter;
//! simulasi gangguan dengan trapesium implisit serempak, dan analisis eigen sinyal kecil.
//!
//! Seluruh persamaan ditulis dari buku teks: Sauer & Pai, *Power System Dynamics and Stability* (1998), bab 3-8;
//! Kundur, *Power System Stability and Control* (1994), bab 5, 8, 9, 12. Tidak ada kode simulator lain yang
//! dibaca atau disalin.
use super::flow::*;
use crate::linalg::{self as la, C as Z};
use crate::tensor::Tensor as M;

/// Bilangan dual: nilai dan turunan terhadap variabel lokal satu unit.
const NV: usize = 22;
#[derive(Clone, Copy, Debug)]
pub struct D { v: f64, d: [f64; NV] }
impl D {
    fn k(v: f64) -> D { D { v, d: [0.0; NV] } }
    fn var(v: f64, i: usize) -> D { let mut d = [0.0; NV]; d[i] = 1.0; D { v, d } }
    fn f(self, v: f64, s: f64) -> D { let mut d = self.d; d.iter_mut().for_each(|x| *x *= s); D { v, d } }
    fn sin(self) -> D { self.f(self.v.sin(), self.v.cos()) }
    fn cos(self) -> D { self.f(self.v.cos(), -self.v.sin()) }
    fn exp(self) -> D { let e = self.v.exp(); self.f(e, e) }
    fn sqrt(self) -> D { let r = self.v.max(1e-16).sqrt(); self.f(r, 0.5 / r) }
    fn clamp(self, lo: f64, hi: f64) -> D { if self.v > hi { D::k(hi) } else if self.v < lo { D::k(lo) } else { self } }
}
impl std::ops::Add for D { type Output = D; fn add(self, o: D) -> D { let mut d = self.d; for i in 0..NV { d[i] += o.d[i]; } D { v: self.v + o.v, d } } }
impl std::ops::Sub for D { type Output = D; fn sub(self, o: D) -> D { let mut d = self.d; for i in 0..NV { d[i] -= o.d[i]; } D { v: self.v - o.v, d } } }
impl std::ops::Mul for D { type Output = D; fn mul(self, o: D) -> D { let mut d = [0.0; NV]; for i in 0..NV { d[i] = self.d[i] * o.v + self.v * o.d[i]; } D { v: self.v * o.v, d } } }
impl std::ops::Div for D { type Output = D; fn div(self, o: D) -> D { let mut d = [0.0; NV]; let q = self.v / o.v; for i in 0..NV { d[i] = (self.d[i] - q * o.d[i]) / o.v; } D { v: q, d } } }
impl std::ops::Add<f64> for D { type Output = D; fn add(self, o: f64) -> D { D { v: self.v + o, ..self } } }
impl std::ops::Sub<f64> for D { type Output = D; fn sub(self, o: f64) -> D { D { v: self.v - o, ..self } } }
impl std::ops::Mul<f64> for D { type Output = D; fn mul(self, o: f64) -> D { self.f(self.v * o, o) } }
impl std::ops::Div<f64> for D { type Output = D; fn div(self, o: f64) -> D { self.f(self.v / o, 1.0 / o) } }
impl std::ops::Neg for D { type Output = D; fn neg(self) -> D { self.f(-self.v, -1.0) } }

#[derive(Clone, Debug, PartialEq)]
pub enum Mach {
    /// Tegangan tetap di belakang x'd
    Classical { xdp: f64 },
    /// Dua sumbu: E'q, E'd
    TwoAxis { xd: f64, xdp: f64, xq: f64, xqp: f64, td0: f64, tq0: f64 },
    /// Subtransien: E'q, psi1d, E'd, psi2q
    Sub { xd: f64, xdp: f64, xdpp: f64, xq: f64, xqp: f64, xqpp: f64, xl: f64, td0: f64, tq0: f64, td0pp: f64, tq0pp: f64 },
}
#[derive(Clone, Debug)]
pub enum Exc {
    /// Eksitasi DC berputar dengan umpan balik laju (Sauer & Pai pers. 4.42-4.47)
    Dc { ka: f64, ta: f64, ke: f64, te: f64, kf: f64, tf: f64, a: f64, b: f64, lo: f64, hi: f64 },
    /// Eksitasi statik: ukur (tr), penyusut (tc, tb), penguat ka, ta (Kundur bab 8 dan 12)
    Static { ka: f64, ta: f64, tb: f64, tc: f64, tr: f64, lo: f64, hi: f64 },
}
#[derive(Clone, Debug)]
pub enum Gov {
    /// Turbin uap: katup (t1), ruang uap (tch), pemanas ulang (trh, fhp)
    Steam { r: f64, t1: f64, tch: f64, trh: f64, fhp: f64, lo: f64, hi: f64 },
    /// Turbin air: servo (tg), penurunan sementara (rt, tr), waktu air (tw)
    Hydro { r: f64, rt: f64, tr: f64, tg: f64, tw: f64, lo: f64, hi: f64 },
}
#[derive(Clone, Debug)]
pub struct Pss { pub k: f64, pub tw: f64, pub t1: f64, pub t2: f64, pub t3: f64, pub t4: f64, pub lim: f64 }
#[derive(Clone, Debug)]
pub struct Unit { pub bus: usize, pub name: String, pub h: f64, pub d: f64, pub ra: f64, pub mach: Mach, pub exc: Option<Exc>, pub gov: Option<Gov>, pub pss: Option<Pss>, /** bagian daya bus yang dipikul unit ini */ pub share: f64, pub on: bool,
    vref: f64, pref: f64, efd0: f64, e0: f64 }
impl Unit {
    pub fn new(bus: usize, name: String, h: f64, d: f64, ra: f64, mach: Mach) -> Unit { Unit { bus, name, h, d, ra, mach, exc: None, gov: None, pss: None, share: 1.0, on: true, vref: 0.0, pref: 0.0, efd0: 0.0, e0: 0.0 } }
    fn nm(&self) -> usize { match self.mach { Mach::Classical { .. } => 2, Mach::TwoAxis { .. } => 4, Mach::Sub { .. } => 6 } }
    fn ne(&self) -> usize { match self.exc { None => 0, Some(Exc::Dc { .. }) => 3, Some(Exc::Static { .. }) => 3 } }
    fn ng(&self) -> usize { match self.gov { None => 0, Some(_) => 3 } }
    pub fn n(&self) -> usize { self.nm() + self.ne() + self.ng() + if self.pss.is_some() { 3 } else { 0 } }
    pub fn states(&self) -> Vec<String> {
        let mut v = vec!["delta", "omega"];
        v.extend(match self.mach { Mach::Classical { .. } => &[][..], Mach::TwoAxis { .. } => &["Eq'", "Ed'"], Mach::Sub { .. } => &["Eq'", "psi1d", "Ed'", "psi2q"] });
        v.extend(match self.exc { None => &[][..], Some(Exc::Dc { .. }) => &["Efd", "Rf", "VR"], Some(Exc::Static { .. }) => &["Vm", "Vll", "Efd"] });
        if self.gov.is_some() { v.extend(match self.gov { Some(Gov::Steam { .. }) => ["valve", "Pch", "Prh"], _ => ["gate", "droop", "flow"] }); }
        if self.pss.is_some() { v.extend(["pss1", "pss2", "pss3"]); }
        v.into_iter().map(|s| format!("{} {}", self.name, s)).collect()
    }
    /// (turunan keadaan, arus ke jaringan, daya listrik, Efd)
    fn eval(&self, s: &[D], vr: D, vi: D, ws: f64, vsup: f64) -> (Vec<D>, D, D, D, D) {
        let nm = self.nm();
        let (sn, cs) = (s[0].sin(), s[0].cos());
        let (vd, vq) = (vr * sn - vi * cs, vr * cs + vi * sn);
        let vt = (vr * vr + vi * vi).sqrt();
        let w = s[1];
        let mut f = vec![D::k(0.0); self.n()];
        // PSS dari kecepatan
        let ke = nm + self.ne() + self.ng();
        let vs = match &self.pss {
            None => D::k(0.0),
            Some(p) => {
                // k s tw/(1 + s tw) lalu dua kali (1 + s t1)/(1 + s t2)
                let (a, b, c) = (s[ke], s[ke + 1], s[ke + 2]);
                let u = w * p.k;
                f[ke] = (u - a) / p.tw;
                let y1 = u - a;
                f[ke + 1] = (y1 - b) / p.t2;
                let y2 = b + (y1 - b) * (p.t1 / p.t2);
                f[ke + 2] = (y2 - c) / p.t4;
                (c + (y2 - c) * (p.t3 / p.t4)).clamp(-p.lim, p.lim)
            }
        };
        let efd = match &self.exc {
            None => D::k(self.efd0),
            Some(Exc::Dc { ka, ta, ke, te, kf, tf, a, b, lo, hi }) => {
                let (e, rf, v) = (s[nm], s[nm + 1], s[nm + 2]);
                let se = (e * *b).exp() * *a;
                f[nm] = (v - (se + *ke) * e) / *te;
                f[nm + 1] = (e * (*kf / *tf) - rf) / *tf;
                let tgt = ((rf - e * (*kf / *tf)) + (vs - vt) + (self.vref + vsup)) * *ka;
                f[nm + 2] = (tgt.clamp(*lo, *hi) - v) / *ta;
                e
            }
            Some(Exc::Static { ka, ta, tb, tc, tr, lo, hi }) => {
                let (m, x, e) = (s[nm], s[nm + 1], s[nm + 2]);
                f[nm] = (vt - m) / *tr;
                let er = vs - m + (self.vref + vsup);
                f[nm + 1] = (er - x) / *tb;
                let y = x + (er - x) * (*tc / *tb);
                f[nm + 2] = ((y * *ka).clamp(*lo, *hi) - e) / *ta;
                e
            }
        };
        let kg = nm + self.ne();
        let pm = match &self.gov {
            None => D::k(self.pref),
            Some(Gov::Steam { r, t1, tch, trh, fhp, lo, hi }) => {
                let (g, c, h) = (s[kg], s[kg + 1], s[kg + 2]);
                f[kg] = ((-(w / *r) + self.pref).clamp(*lo, *hi) - g) / *t1;
                f[kg + 1] = (g - c) / *tch;
                f[kg + 2] = (c - h) / *trh;
                c * *fhp + h * (1.0 - *fhp)
            }
            Some(Gov::Hydro { r, rt, tr, tg, tw, lo, hi }) => {
                // g: bukaan, x: penurunan sementara, q: (1 - s tw)/(1 + s tw/2)
                let (g, x, q) = (s[kg], s[kg + 1], s[kg + 2]);
                let tmp = (g - x) * *rt;
                f[kg] = ((-(w + tmp) / *r + self.pref).clamp(*lo, *hi) - g) / *tg;
                f[kg + 1] = (g - x) / *tr;
                f[kg + 2] = (g - q) / (0.5 * *tw);
                q * 3.0 - g * 2.0
            }
        };
        let (id, iq, te);
        match &self.mach {
            Mach::Classical { xdp } => {
                // E di sumbu q
                let den = self.ra * self.ra + xdp * xdp;
                let (ed, eq) = (-vd, -vq + self.e0);
                id = (ed * self.ra + eq * *xdp) / den;
                iq = (eq * self.ra - ed * *xdp) / den;
                te = (vd + id * self.ra) * id + (vq + iq * self.ra) * iq;
            }
            Mach::TwoAxis { xd, xdp, xq, xqp, td0, tq0 } => {
                let (eq, ed) = (s[2], s[3]);
                let den = self.ra * self.ra + xdp * xqp;
                let (a, b) = (ed - vd, eq - vq);
                id = (a * self.ra + b * *xqp) / den;
                iq = (b * self.ra - a * *xdp) / den;
                te = ed * id + eq * iq + id * iq * (*xqp - *xdp);
                f[2] = (efd - eq - id * (*xd - *xdp)) / *td0;
                f[3] = (iq * (*xq - *xqp) - ed) / *tq0;
            }
            Mach::Sub { xd, xdp, xdpp, xq, xqp, xqpp, xl, td0, tq0, td0pp, tq0pp } => {
                let (eq, p1, ed, p2) = (s[2], s[3], s[4], s[5]);
                let (gd1, gq1) = ((xdpp - xl) / (xdp - xl), (xqpp - xl) / (xqp - xl));
                let ed2 = ed * gq1 - p2 * (1.0 - gq1);
                let eq2 = eq * gd1 + p1 * (1.0 - gd1);
                let den = self.ra * self.ra + xdpp * xqpp;
                let (a, b) = (ed2 - vd, eq2 - vq);
                id = (a * self.ra + b * *xqpp) / den;
                iq = (b * self.ra - a * *xdpp) / den;
                te = ed2 * id + eq2 * iq + id * iq * (*xqpp - *xdpp);
                let (kd, kq) = ((xdp - xdpp) / (xdp - xl).powi(2), (xqp - xqpp) / (xqp - xl).powi(2));
                f[2] = (efd - eq - (id - (p1 + id * (*xdp - *xl) - eq) * kd) * (*xd - *xdp)) / *td0;
                f[3] = (eq - p1 - id * (*xdp - *xl)) / *td0pp;
                f[4] = ((iq - (p2 + iq * (*xqp - *xl) + ed) * kq) * (*xq - *xqp) - ed) / *tq0;
                f[5] = (-p2 - ed - iq * (*xqp - *xl)) / *tq0pp;
            }
        }
        f[0] = w * ws;
        f[1] = (pm - te - w * self.d) / (2.0 * self.h);
        // Kembali ke acuan jaringan: (id + j iq) e^{j(delta - pi/2)}
        (f, id * sn + iq * cs, iq * sn - id * cs, te, efd)
    }
    /// Keadaan awal dari titik aliran daya; daya dalam basis sistem.
    fn init(&mut self, v: C, s: C) -> R<Vec<f64>> {
        let i = cj(cd(s, v));
        let xq = match &self.mach { Mach::Classical { xdp } => *xdp, Mach::TwoAxis { xq, .. } | Mach::Sub { xq, .. } => *xq };
        let e = ca(v, cm(i, (self.ra, xq)));
        let del = e.1.atan2(e.0);
        let (sn, cs) = del.sin_cos();
        let dq = |a: C| (a.0 * sn - a.1 * cs, a.0 * cs + a.1 * sn);
        let ((vd, vq), (id, iq)) = (dq(v), dq(i));
        let pe = (vd + self.ra * id) * id + (vq + self.ra * iq) * iq;
        let mut x = vec![del, 0.0];
        let efd;
        match &self.mach {
            Mach::Classical { .. } => { self.e0 = cabs(e); efd = self.e0; }
            Mach::TwoAxis { xd, xdp, xqp, .. } => { let (eq, ed) = (vq + self.ra * iq + xdp * id, vd + self.ra * id - xqp * iq); x.extend([eq, ed]); efd = eq + (xd - xdp) * id; }
            Mach::Sub { xd, xdp, xq, xqp, xl, .. } => { let eq = vq + self.ra * iq + xdp * id; let ed = (xq - xqp) * iq; x.extend([eq, eq - (xdp - xl) * id, ed, -ed - (xqp - xl) * iq]); efd = eq + (xd - xdp) * id; }
        }
        self.efd0 = efd;
        let vt = cabs(v);
        match &self.exc {
            None => {}
            Some(Exc::Dc { ka, ke, kf, tf, a, b, lo, hi, .. }) => { let vr = (ke + a * (b * efd).exp()) * efd; if vr < *lo || vr > *hi { return Err(format!("{}: VR awal {:.3} di luar batas eksitasi {}..{}", self.name, vr, lo, hi)); } x.extend([efd, kf / tf * efd, vr]); self.vref = vt + vr / ka; }
            Some(Exc::Static { ka, lo, hi, .. }) => { if efd < *lo || efd > *hi { return Err(format!("{}: Efd awal {:.3} di luar batas eksitasi {}..{}", self.name, efd, lo, hi)); } x.extend([vt, efd / ka, efd]); self.vref = vt + efd / ka; }
        }
        match &self.gov {
            None => self.pref = pe,
            Some(Gov::Steam { lo, hi, .. }) => { if pe < *lo - 1e-9 || pe > *hi + 1e-9 { return Err(format!("{}: daya awal {:.3} di luar batas governor {}..{}", self.name, pe, lo, hi)); } self.pref = pe; x.extend([pe, pe, pe]); }
            Some(Gov::Hydro { lo, hi, .. }) => { if pe < *lo - 1e-9 || pe > *hi + 1e-9 { return Err(format!("{}: daya awal {:.3} di luar batas governor {}..{}", self.name, pe, lo, hi)); } self.pref = pe; x.extend([pe, pe, pe]); }
        }
        if self.pss.is_some() { x.extend([0.0; 3]); }
        Ok(x)
    }
}

/// Pembangkit atau penyimpan berbasis konverter: arus aktif/reaktif orde satu, tegangan dan frekuensi bantu.
#[derive(Clone, Debug)]
pub struct Conv { pub bus: usize, pub name: String, pub p: f64, pub q: f64, pub tp: f64, pub tq: f64, pub kv: f64, pub imax: f64, v0: f64, pub on: bool }
impl Conv {
    pub fn new(bus: usize, name: String, p: f64, q: f64, tp: f64, tq: f64, kv: f64, imax: f64) -> Conv { Conv { bus, name, p, q, tp, tq, kv, imax, v0: 1.0, on: true } }
    fn eval(&self, s: &[D], vr: D, vi: D, mult: f64) -> (Vec<D>, D, D) {
        let v = (vr * vr + vi * vi).sqrt();
        // Di bawah 0.5 pu perintah arus tidak lagi dinaikkan
        let vv = v.clamp(0.5, 2.0);
        let ip = (D::k(self.p * mult) / vv).clamp(-self.imax, self.imax);
        let room = (self.imax * self.imax - ip.v * ip.v).max(0.0).sqrt();
        let iq = (D::k(self.q) / vv + (-v + self.v0) * self.kv).clamp(-room, room);
        let (c, d) = (vr / v, vi / v);
        // I = (ip - j iq) e^{j theta}
        (vec![(ip - s[0]) / self.tp, (iq - s[1]) / self.tq], s[0] * c + s[1] * d, s[0] * d - s[1] * c)
    }
}

#[derive(Clone, Debug)]
pub enum Act { Fault(usize, C), Clear(usize), Trip(usize), Close(usize), Load(usize, f64, f64), Unit(usize), ConvOff(usize), Conv(usize, f64), Pref(usize, f64), Vref(usize, f64) }
#[derive(Clone, Debug, Default)]
pub struct Case { pub net: Net, pub units: Vec<Unit>, pub convs: Vec<Conv>, pub events: Vec<(f64, Act)> }

/// Sistem aljabar-diferensial yang siap dijalankan.
#[derive(Clone)]
pub struct Dae { pub c: Case, y: Ybus, pub x: Vec<f64>, pub v: Vec<f64>, off: Vec<usize>, coff: Vec<usize>, nx: usize, fault: Vec<Option<C>>, mult: Vec<f64>, fixed: Vec<Option<C>>, dv: Vec<f64>, vmin: f64, pub flow: Flow }
type Trip = Vec<(usize, usize, f64)>;
impl Dae {
    pub fn new(c: &Case) -> R<Dae> {
        let mut c = c.clone();
        let fl = solve(&c.net)?;
        let n = c.net.bus.len();
        let mut x = vec![];
        let (mut off, mut coff) = (vec![], vec![]);
        for i in 0..c.convs.len() { let v = fl.phasor(c.convs[i].bus); let q = &mut c.convs[i]; q.v0 = cabs(v); let _ = q; }
        for k in 0..n { let s: f64 = c.units.iter().filter(|u| u.bus == k).map(|u| u.share).sum(); if s > 0.0 { c.units.iter_mut().filter(|u| u.bus == k).for_each(|u| u.share /= s); } }
        let conv = |k: usize, c: &Case| c.convs.iter().filter(|q| q.bus == k).fold((0.0, 0.0), |a, q| (a.0 + q.p, a.1 + q.q));
        for i in 0..c.units.len() {
            let k = c.units[i].bus;
            let cv = conv(k, &c);
            let s = ((fl.pg[k] - cv.0) * c.units[i].share, (fl.qg[k] - cv.1) * c.units[i].share);
            off.push(x.len());
            let v = fl.phasor(k);
            x.extend(c.units[i].init(v, s)?);
        }
        for q in &c.convs { coff.push(x.len()); let v = cabs(fl.phasor(q.bus)); x.extend([q.p / v, q.q / v]); }
        // Bus acuan tanpa mesin menjadi bus tak hingga; pembangkit lain tanpa mesin menjadi beban negatif
        let mut fixed = vec![None; n];
        for k in 0..n {
            if c.units.iter().any(|u| u.bus == k) { continue; }
            let cv = conv(k, &c);
            if c.net.bus[k].kind == Kind::Slack { fixed[k] = Some(fl.phasor(k)); }
            else if (fl.pg[k] - cv.0).abs() > 1e-9 || (fl.qg[k] - cv.1).abs() > 1e-9 { c.net.load.push(Load { bus: k, p: cv.0 - fl.pg[k], q: cv.1 - fl.qg[k], kz: 0.0, ki: 0.0, qz: 0.0, qi: 0.0, v0: 1.0 }); }
        }
        for l in c.net.load.iter_mut() { l.v0 = fl.v[l.bus]; }
        let v = (0..n).flat_map(|i| { let p = fl.phasor(i); [p.0, p.1] }).collect();
        let nx = x.len();
        let (nu, nc) = (c.units.len(), c.convs.len());
        let d = Dae { y: c.net.ybus(), x, v, off, coff, nx, fault: vec![None; n], mult: vec![1.0; nc], fixed, dv: vec![0.0; nu], vmin: 0.7, flow: fl, c };
        let (f, g, _) = d.eval(&d.x, &d.v);
        let e = f.iter().chain(&g).fold(0.0f64, |a, b| a.max(b.abs()));
        if e > 1e-6 { return Err(format!("titik awal dinamika tidak setimbang (sisa {:.2e}); periksa parameter mesin", e)); }
        Ok(d)
    }
    pub fn n(&self) -> usize { self.nx }
    pub fn names(&self) -> Vec<String> { self.c.units.iter().flat_map(|u| u.states()).chain(self.c.convs.iter().flat_map(|c| [format!("{} Ip", c.name), format!("{} Iq", c.name)])).collect() }
    /// f, g, dan Jacobian gabungan (baris 0..nx = f, sisanya g).
    fn eval(&self, x: &[f64], v: &[f64]) -> (Vec<f64>, Vec<f64>, Trip) {
        let (nx, n) = (self.nx, self.c.net.bus.len());
        let ws = 2.0 * std::f64::consts::PI * self.c.net.freq;
        let (mut f, mut g, mut t) = (vec![0.0; nx], vec![0.0; 2 * n], vec![]);
        let mut add = |k0: usize, ns: usize, bus: usize, df: Vec<D>, ir: D, ii: D, f: &mut Vec<f64>, g: &mut Vec<f64>| {
            let col = |i: usize| if i < ns { k0 + i } else { nx + 2 * bus + i - ns };
            for (r, d) in df.iter().enumerate() { f[k0 + r] = d.v; for i in 0..ns + 2 { if d.d[i] != 0.0 { t.push((k0 + r, col(i), d.d[i])); } } }
            for (r, d) in [ir, ii].iter().enumerate() { g[2 * bus + r] += d.v; for i in 0..ns + 2 { if d.d[i] != 0.0 { t.push((nx + 2 * bus + r, col(i), d.d[i])); } } }
        };
        for (k, u) in self.c.units.iter().enumerate() {
            let ns = u.n();
            let k0 = self.off[k];
            if !u.on { let z = (0..ns).map(|i| D::var(x[k0 + i], i) * -1e-6).collect(); add(k0, ns, u.bus, z, D::k(0.0), D::k(0.0), &mut f, &mut g); for i in 0..ns { f[k0 + i] = 0.0; } continue; }
            let s: Vec<D> = (0..ns).map(|i| D::var(x[k0 + i], i)).collect();
            let r = u.eval(&s, D::var(v[2 * u.bus], ns), D::var(v[2 * u.bus + 1], ns + 1), ws, self.dv[k]);
            add(k0, ns, u.bus, r.0, r.1, r.2, &mut f, &mut g);
        }
        for (k, u) in self.c.convs.iter().enumerate() {
            let k0 = self.coff[k];
            if !u.on { let z = (0..2).map(|i| D::var(x[k0 + i], i) * -1e-6).collect(); add(k0, 2, u.bus, z, D::k(0.0), D::k(0.0), &mut f, &mut g); continue; }
            let s = [D::var(x[k0], 0), D::var(x[k0 + 1], 1)];
            let r = u.eval(&s, D::var(v[2 * u.bus], 2), D::var(v[2 * u.bus + 1], 3), self.mult[k]);
            add(k0, 2, u.bus, r.0, r.1, r.2, &mut f, &mut g);
        }
        for l in &self.c.net.load {
            let (vr, vi) = (D::var(v[2 * l.bus], 0), D::var(v[2 * l.bus + 1], 1));
            let v2 = vr * vr + vi * vi;
            let vm = v2.sqrt();
            // Di bawah vmin beban berubah menjadi admitansi tetap agar solusi tetap ada
            // k(V) = P/V^2 dibagi P0
            let k = |z: f64, i: f64| { let c = 1.0 - z - i; let z = z / (l.v0 * l.v0); let i = i / l.v0; if vm.v >= self.vmin { D::k(z) + D::k(i) / vm + D::k(c) / v2 } else { D::k(z + i / self.vmin + c / self.vmin.powi(2)) } };
            let (gg, bb) = (k(l.kz, l.ki) * l.p, -(k(l.qz, l.qi) * l.q));
            add(0, 0, l.bus, vec![], -(gg * vr - bb * vi), -(gg * vi + bb * vr), &mut f, &mut g);
        }
        for i in 0..n {
            let mut row: Vec<(usize, C)> = self.y[i].clone();
            if let Some(y) = self.fault[i] { row.push((i, y)); }
            for (j, (a, b)) in row { let (r, m) = (v[2 * j], v[2 * j + 1]); g[2 * i] -= a * r - b * m; g[2 * i + 1] -= a * m + b * r; t.push((nx + 2 * i, nx + 2 * j, -a)); t.push((nx + 2 * i, nx + 2 * j + 1, b)); t.push((nx + 2 * i + 1, nx + 2 * j, -b)); t.push((nx + 2 * i + 1, nx + 2 * j + 1, -a)); }
        }
        if self.fixed.iter().any(|f| f.is_some()) {
            let hold = |r: usize| r >= nx && self.fixed[(r - nx) / 2].is_some();
            t.retain(|e| !hold(e.0));
            for i in 0..n { if let Some(c) = self.fixed[i] { g[2 * i] = c.0 - v[2 * i]; g[2 * i + 1] = c.1 - v[2 * i + 1]; for r in 0..2 { t.push((nx + 2 * i + r, nx + 2 * i + r, -1.0)); } } }
        }
        (f, g, t)
    }
    /// Tegangan sesudah perubahan jaringan, keadaan tetap.
    fn algebra(&mut self) -> R<()> {
        let nx = self.nx;
        let m = self.v.len();
        let try0 = |me: &Dae, v0: Vec<f64>| -> Option<Vec<f64>> {
            let mut v = v0;
            for _ in 0..60 {
                let (_, g, t) = me.eval(&me.x, &v);
                let e = g.iter().fold(0.0f64, |a, b| a.max(b.abs()));
                if e < 1e-10 { return Some(v); }
                if !e.is_finite() { return None; }
                let tt: Trip = t.into_iter().filter(|e| e.0 >= nx && e.1 >= nx).map(|(r, c, a)| (r - nx, c - nx, a)).collect();
                let d = sparse_solve(m, &tt, &g)?;
                let s = d.iter().fold(0.0f64, |a, b| a.max(b.abs()));
                let a = if s > 0.5 { 0.5 / s } else { 1.0 };
                for (x, d) in v.iter_mut().zip(&d) { *x -= a * d; }
            }
            None
        };
        let r = try0(self, self.v.clone()).or_else(|| try0(self, self.v.iter().map(|x| 0.4 * x).collect())).or_else(|| try0(self, (0..m).map(|i| if i % 2 == 0 { 0.1 } else { 0.0 }).collect()));
        self.v = r.ok_or("tegangan jaringan tidak ditemukan sesudah kejadian ini (runtuh tegangan atau bagian jaringan terpisah)")?;
        Ok(())
    }
    fn act(&mut self, a: &Act) -> R<()> {
        match a {
            Act::Fault(b, y) => self.fault[*b] = Some(*y),
            Act::Clear(b) => self.fault[*b] = None,
            Act::Trip(l) => { self.c.net.line[*l].on = false; self.y = self.c.net.ybus(); }
            Act::Close(l) => { self.c.net.line[*l].on = true; self.y = self.c.net.ybus(); }
            Act::Load(b, p, q) => self.c.net.load.push(Load { bus: *b, p: *p, q: *q, kz: 0.0, ki: 0.0, qz: 0.0, qi: 0.0, v0: 1.0 }),
            Act::Unit(u) => self.c.units[*u].on = false,
            Act::ConvOff(u) => self.c.convs[*u].on = false,
            Act::Conv(k, m) => self.mult[*k] = *m,
            Act::Pref(u, d) => self.c.units[*u].pref += d,
            Act::Vref(u, d) => self.dv[*u] += d,
        }
        // Bus yang kehilangan semua sambungan diberi admitansi kecil supaya persamaannya tetap terdefinisi
        self.algebra()
    }
    /// Satu langkah trapesium implisit; `h` dipecah bila Newton gagal.
    fn step(&mut self, h: f64, depth: usize) -> R<()> {
        let nx = self.nx;
        let nn = nx + self.v.len();
        let (f0, _, _) = self.eval(&self.x, &self.v);
        let (mut x, mut v) = (self.x.clone(), self.v.clone());
        for (a, f) in x.iter_mut().zip(&f0) { *a += h * f; }
        for it in 0..25 {
            let (f, g, t) = self.eval(&x, &v);
            let mut r: Vec<f64> = (0..nx).map(|i| x[i] - self.x[i] - 0.5 * h * (f[i] + f0[i])).collect();
            r.extend(&g);
            let e = r.iter().fold(0.0f64, |a, b| a.max(b.abs()));
            if e < 1e-9 && it > 0 { self.x = x; self.v = v; return Ok(()); }
            if !e.is_finite() || e > 1e8 { break; }
            let mut tt: Trip = t.into_iter().map(|(r, c, a)| (r, c, if r < nx { -0.5 * h * a } else { a })).collect();
            for i in 0..nx { tt.push((i, i, 1.0)); }
            let Some(d) = sparse_solve(nn, &tt, &r) else { break };
            for i in 0..nx { x[i] -= d[i]; }
            for i in 0..v.len() { v[i] -= d[nx + i].clamp(-0.5, 0.5); }
        }
        if depth == 0 { return Err("langkah simulasi tidak konvergen (kemungkinan runtuh tegangan)".into()); }
        self.step(0.5 * h, depth - 1)?;
        self.step(0.5 * h, depth - 1)
    }
    pub fn vm(&self, i: usize) -> f64 { self.v[2 * i].hypot(self.v[2 * i + 1]) }
    /// (delta, omega pu, Pe, Efd) tiap unit.
    pub fn unit(&self, k: usize) -> [f64; 4] {
        let u = &self.c.units[k];
        let k0 = self.off[k];
        if !u.on { return [f64::NAN, f64::NAN, 0.0, 0.0]; }
        let s: Vec<D> = (0..u.n()).map(|i| D::k(self.x[k0 + i])).collect();
        let r = u.eval(&s, D::k(self.v[2 * u.bus]), D::k(self.v[2 * u.bus + 1]), 1.0, self.dv[k]);
        [self.x[k0], 1.0 + self.x[k0 + 1], r.3.v, r.4.v]
    }
    /// Sudut pusat inersia.
    pub fn coi(&self) -> f64 { let (mut a, mut b) = (0.0, 0.0); for (k, u) in self.c.units.iter().enumerate() { if u.on { a += u.h * self.x[self.off[k]]; b += u.h; } } if self.fixed.iter().any(|f| f.is_some()) || b == 0.0 { 0.0 } else { a / b } }
    /// Jalankan sampai `tend`; `see` dipanggil di tiap titik waktu, `false` untuk berhenti.
    pub fn run(&mut self, tend: f64, dt: f64, see: &mut dyn FnMut(f64, &Dae) -> bool) -> R<()> {
        let mut ev = self.c.events.clone();
        ev.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut e = 0;
        let mut t = 0.0;
        if !see(0.0, self) { return Ok(()); }
        while t < tend - 1e-9 {
            let mut hit = false;
            while e < ev.len() && ev[e].0 <= t + 1e-9 { let a = ev[e].1.clone(); self.act(&a).map_err(|m| format!("t = {:.4}: {}", t, m))?; e += 1; hit = true; }
            if hit && t > 0.0 && !see(t, self) { return Ok(()); }
            let next = if e < ev.len() { ev[e].0.min(tend) } else { tend };
            let h = dt.min(next - t);
            // Sisa yang sangat pendek digabung dengan langkah ini
            let h = if next - t - h < 1e-6 { next - t } else { h };
            self.step(h, 6).map_err(|m| format!("t = {:.4}: {}", t, m))?;
            t += h;
            if !see(t, self) { return Ok(()); }
        }
        Ok(())
    }
    /// Matriks keadaan tereduksi A = fx - fy gy^-1 gx.
    pub fn matrix(&self) -> R<M> {
        let nx = self.nx;
        let m = self.v.len();
        let (_, _, t) = self.eval(&self.x, &self.v);
        let (mut a, mut fy, mut gx, mut gy) = (M::zeros(nx, nx), M::zeros(nx, m), M::zeros(m, nx), M::zeros(m, m));
        for (r, c, v) in t { let (q, r, c) = match (r < nx, c < nx) { (true, true) => (&mut a, r, c), (true, false) => (&mut fy, r, c - nx), (false, true) => (&mut gx, r - nx, c), _ => (&mut gy, r - nx, c - nx) }; let w = q.cols; q.data[r * w + c] += v; }
        Ok(a.sub(&la::mm(&fy, &la::solve(&gy, &gx)?)))
    }
}

pub struct Mode { pub re: f64, pub im: f64, pub who: Vec<(String, f64)> }
/// Mode osilasi dan peran tiap keadaan.
pub fn modes(d: &Dae) -> R<Vec<Mode>> {
    let a = d.matrix()?;
    let n = a.rows;
    let (w, v) = la::eig(&a)?;
    // Vektor eigen kiri = baris V^-1
    let cinv = |v: &[Z]| -> Option<Vec<Z>> {
        let mut a: Vec<Z> = v.to_vec();
        let mut b: Vec<Z> = (0..n * n).map(|k| Z((k / n == k % n) as u8 as f64, 0.0)).collect();
        for c in 0..n {
            let p = (c..n).max_by(|i, j| a[i * n + c].0.hypot(a[i * n + c].1).total_cmp(&a[j * n + c].0.hypot(a[j * n + c].1)))?;
            let q = a[p * n + c];
            if q.0.hypot(q.1) < 1e-14 { return None; }
            for j in 0..n { a.swap(p * n + j, c * n + j); b.swap(p * n + j, c * n + j); }
            let iq = cd((1.0, 0.0), (q.0, q.1));
            for m in [&mut a, &mut b] { for j in 0..n { let x = m[c * n + j]; let y = cm((x.0, x.1), iq); m[c * n + j] = Z(y.0, y.1); } }
            for i in 0..n { if i == c { continue; } let f = a[i * n + c]; if f.0 == 0.0 && f.1 == 0.0 { continue; } for m in [&mut a, &mut b] { for j in 0..n { let x = m[c * n + j]; let y = cm((x.0, x.1), (f.0, f.1)); let z = m[i * n + j]; m[i * n + j] = Z(z.0 - y.0, z.1 - y.1); } } }
        }
        Some(b)
    };
    let l = cinv(&v);
    let names = d.names();
    let mut o: Vec<Mode> = (0..n).map(|k| {
        let mut who: Vec<(String, f64)> = match &l { Some(l) => (0..n).map(|i| { let p = cm((v[i * n + k].0, v[i * n + k].1), (l[k * n + i].0, l[k * n + i].1)); (names[i].clone(), cabs(p)) }).collect(), None => vec![] };
        let s = who.iter().map(|w| w.1).fold(0.0, f64::max).max(1e-300);
        who.iter_mut().for_each(|w| w.1 /= s);
        who.sort_by(|a, b| b.1.total_cmp(&a.1));
        who.truncate(4);
        Mode { re: w[k].0, im: w[k].1, who }
    }).collect();
    o.sort_by(|a, b| b.im.abs().total_cmp(&a.im.abs()).then(a.re.total_cmp(&b.re)));
    Ok(o)
}
