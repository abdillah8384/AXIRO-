//! Sistem tenaga listrik AXIRO: blok `grid ... end`, aliran daya, simulasi gangguan, dan analisis eigen.
//!
//! Ditulis dari nol berdasarkan persamaan buku teks (lihat kepala [`flow`] dan [`dynamic`]).
pub mod dynamic;
pub mod flow;

use crate::bytecode::Value as V;
use crate::control::{colv, field, num, rec, ten, tv, Opt};
use crate::plugin::{AxiroLibrary, LibraryRegistry};
use crate::tensor::Tensor as M;
use dynamic::*;
use flow::*;

pub const WORDS: &[&str] = &["base", "bus", "load", "line", "transformer", "shunt", "machine", "exciter", "governor", "stabilizer", "converter", "fault", "trip", "close", "loadstep", "unit_trip", "converter_trip", "converter_step", "pref_step", "vref_step"];

/// Satu perintah blok grid: (kata, data berurutan, pilihan).
pub type Item = (String, Vec<V>, Vec<(String, V)>);
pub fn pack(items: Vec<Item>) -> V { let l = V::List(items.into_iter().map(|(k, a, o)| V::List(vec![V::Str(k), V::List(a.into()), V::List(o.into_iter().flat_map(|(n, v)| [V::Str(n), v]).collect())].into())).collect()); rec(vec![("kind", V::Str("grid".into())), ("items", l)]) }

struct O<'a> { w: &'a str, a: &'a [V], o: Vec<(&'a str, &'a V)> }
impl O<'_> {
    fn num(&self, i: usize, what: &str) -> R<f64> { self.a.get(i).and_then(num).ok_or_else(|| format!("{}: {} harus angka", self.w, what)) }
    fn get(&self, k: &str, d: f64) -> R<f64> { match self.o.iter().find(|o| o.0 == k) { None => Ok(d), Some((_, v)) => num(v).ok_or_else(|| format!("{}: {} harus angka", self.w, k)) } }
    fn need(&self, k: &str) -> R<f64> { let v = self.get(k, f64::NAN)?; if v.is_nan() { Err(format!("{}: '{}' belum diisi", self.w, k)) } else { Ok(v) } }
    fn pos(&self, k: &str) -> R<f64> { let v = self.need(k)?; if v > 0.0 { Ok(v) } else { Err(format!("{}: '{}' harus positif", self.w, k)) } }
    fn text(&self, k: &str, d: &str) -> R<String> { match self.o.iter().find(|o| o.0 == k) { None => Ok(d.into()), Some((_, V::Str(s))) => Ok(s.clone()), _ => Err(format!("{}: {} harus teks", self.w, k)) } }
    fn only(&self, k: &[&str]) -> R<()> { match self.o.iter().find(|o| !k.contains(&o.0)) { Some(o) => Err(format!("{}: '{}' tidak dikenal; tersedia: {}", self.w, o.0, k.join(", "))), None => Ok(()) } }
}

pub fn case(v: &V) -> R<Case> {
    let V::Record(r) = v else { return Err("argumen pertama harus blok grid".into()) };
    let Some(V::List(items)) = field(r, "items") else { return Err("argumen pertama harus blok grid".into()) };
    let mut c = Case { net: Net { base: 100.0, freq: 60.0, ..Default::default() }, ..Default::default() };
    let parts: Vec<(&str, &[V], Vec<(&str, &V)>)> = items.iter().filter_map(|i| match i { V::List(l) => match &l[..] { [V::Str(k), V::List(a), V::List(o)] => Some((k.as_str(), &a[..], o.chunks(2).filter_map(|c| match c { [V::Str(n), v] => Some((n.as_str(), v)), _ => None }).collect())), _ => None }, _ => None }).collect();
    // Bus dulu, lalu yang menempel padanya, lalu pengendali, lalu kejadian
    let rank = |w: &str| match w { "base" => 0, "bus" => 1, "load" | "line" | "transformer" | "shunt" | "machine" | "converter" => 2, "exciter" | "governor" | "stabilizer" => 3, _ => 4 };
    for pass in 0..5 { for (w, a, o) in parts.iter().filter(|p| rank(p.0) == pass) {
        let o = O { w, a, o: o.clone() };
        let bus = |c: &Case, i: usize| -> R<usize> { let b = o.num(i, "nomor bus")?; c.net.at(b as i64).map_err(|e| format!("{}: {}", w, e)) };
        let unit = |c: &Case| -> R<usize> { match a.first() { Some(V::Str(s)) => c.units.iter().position(|u| u.name == *s).ok_or_else(|| format!("{}: mesin \"{}\" tidak ada", w, s)), _ => { let b = bus(c, 0)?; c.units.iter().position(|u| u.bus == b).ok_or_else(|| format!("{}: belum ada mesin di bus {}", w, c.net.bus[b].id)) } } };
        let line = |c: &Case| -> R<usize> { let (p, q) = (bus(c, 0)?, bus(c, 1)?); let k = o.get("circuit", 1.0)? as usize; c.net.line.iter().enumerate().filter(|(_, l)| (l.a, l.b) == (p, q) || (l.b, l.a) == (p, q)).nth(k.max(1) - 1).map(|l| l.0).ok_or_else(|| format!("{}: saluran {}-{} tidak ada", w, c.net.bus[p].id, c.net.bus[q].id)) };
        let conv = |c: &Case| -> R<usize> { let b = bus(c, 0)?; c.convs.iter().position(|u| u.bus == b).ok_or_else(|| format!("{}: belum ada konverter di bus {}", w, c.net.bus[b].id)) };
        match *w {
            "base" => { c.net.base = o.num(0, "daya dasar (MVA)")?; if a.len() > 1 { c.net.freq = o.num(1, "frekuensi (Hz)")?; } if !(c.net.base > 0.0 && c.net.freq > 0.0) { return Err("base: daya dasar dan frekuensi harus positif".into()); } }
            "bus" => {
                o.only(&["v", "angle", "p", "q", "qmin", "qmax", "g", "b"])?;
                let kind = match a.get(1) { None => Kind::Pq, Some(V::Str(s)) => match s.as_str() { "slack" => Kind::Slack, "pv" => Kind::Pv, "pq" => Kind::Pq, _ => return Err(format!("bus: jenis '{}' tidak dikenal (slack, pv, pq)", s)) }, _ => return Err("bus: jenis ditulis \"slack\", \"pv\", atau \"pq\"".into()) };
                let id = o.num(0, "nomor")? as i64;
                if c.net.at(id).is_ok() { return Err(format!("bus {} dideklarasikan dua kali", id)); }
                c.net.bus.push(Bus { id, kind, v: o.get("v", 1.0)?, ang: o.get("angle", 0.0)?.to_radians(), pg: o.get("p", 0.0)?, qg: o.get("q", 0.0)?, qmin: o.get("qmin", f64::NEG_INFINITY)?, qmax: o.get("qmax", f64::INFINITY)?, gs: o.get("g", 0.0)?, bs: o.get("b", 0.0)? });
            }
            "load" => { o.only(&["p", "q", "z", "i", "zq", "iq"])?; let (z, i) = (o.get("z", 0.0)?, o.get("i", 0.0)?); let own = o.o.iter().any(|x| x.0 == "zq" || x.0 == "iq"); let (zq, iq) = if own { (o.get("zq", 0.0)?, o.get("iq", 0.0)?) } else { (z, i) }; if [z, i, zq, iq, 1.0 - z - i, 1.0 - zq - iq].iter().any(|v| *v < -1e-12) { return Err("load: bagian z dan i harus 0..1 dan jumlahnya paling banyak 1".into()); } let b = bus(&c, 0)?; c.net.load.push(Load { bus: b, p: o.get("p", 0.0)?, q: o.get("q", 0.0)?, kz: z, ki: i, qz: zq, qi: iq, v0: 1.0 }); }
            "line" | "transformer" => { o.only(&["r", "x", "b", "tap", "shift", "rate"])?; let (p, q) = (bus(&c, 0)?, bus(&c, 1)?); let (r, x) = (o.get("r", 0.0)?, o.need("x")?); if r == 0.0 && x == 0.0 || p == q { return Err(format!("{} {}-{}: impedansi nol atau ujungnya sama", w, c.net.bus[p].id, c.net.bus[q].id)); } let tap = o.get("tap", 1.0)?; c.net.line.push(Line { a: p, b: q, r, x, bc: o.get("b", 0.0)?, tap: if tap == 0.0 { 1.0 } else { tap }, shift: o.get("shift", 0.0)?.to_radians(), rate: o.get("rate", 0.0)?, on: true }); }
            "shunt" => { let b = bus(&c, 0)?; c.net.bus[b].gs += o.get("g", 0.0)?; c.net.bus[b].bs += o.get("b", 0.0)?; }
            "machine" => {
                let b = bus(&c, 0)?;
                let model = o.text("model", if o.o.iter().any(|x| x.0 == "xdpp") { "subtransient" } else if o.o.iter().any(|x| x.0 == "td0") { "two_axis" } else { "classical" })?;
                // Impedansi dan inersia pada basis mesin sn (MVA), bila diberikan
                let k = c.net.base / o.get("sn", c.net.base)?;
                let z = |n: &str| o.pos(n).map(|v| v * k);
                let base = ["model", "h", "d", "ra", "sn", "name", "share", "xdp"];
                let m = match model.as_str() {
                    "classical" => { o.only(&base)?; Mach::Classical { xdp: z("xdp")? } }
                    "two_axis" => { o.only(&[&base[..], &["xd", "xq", "xqp", "td0", "tq0"]].concat())?; Mach::TwoAxis { xd: z("xd")?, xdp: z("xdp")?, xq: z("xq")?, xqp: z("xqp")?, td0: o.pos("td0")?, tq0: o.pos("tq0")? } }
                    "subtransient" => { o.only(&[&base[..], &["xd", "xq", "xqp", "td0", "tq0", "xdpp", "xqpp", "xl", "td0pp", "tq0pp"]].concat())?; let g = z("xdpp")?; let m = Mach::Sub { xd: z("xd")?, xdp: z("xdp")?, xdpp: g, xq: z("xq")?, xqp: z("xqp")?, xqpp: o.get("xqpp", g / k)? * k, xl: z("xl")?, td0: o.pos("td0")?, tq0: o.pos("tq0")?, td0pp: o.pos("td0pp")?, tq0pp: o.pos("tq0pp")? }; if let Mach::Sub { xd, xdp, xdpp, xl, xq, xqp, xqpp, .. } = &m { if !(xd > xdp && xdp > xdpp && xdpp > xl && xq > xqp && xqp > xqpp && xqpp > xl) { return Err(format!("machine {}: reaktansi harus xd > xdp > xdpp > xl dan xq > xqp > xqpp > xl", c.net.bus[b].id)); } } m }
                    s => return Err(format!("machine: model \"{}\" tidak dikenal (classical, two_axis, subtransient)", s)),
                };
                let name = o.text("name", &format!("G{}", c.net.bus[b].id))?;
                let mut u = Unit::new(b, name, o.pos("h")? / k, o.get("d", 0.0)? / k, o.get("ra", 0.0)? * k, m);
                u.share = o.get("share", 1.0)?;
                c.units.push(u);
            }
            "exciter" => {
                let u = unit(&c)?;
                if matches!(c.units[u].mach, Mach::Classical { .. }) { return Err(format!("exciter: {} bermodel classical (tegangannya tetap); pakai two_axis atau subtransient", c.units[u].name)); }
                let (lo, hi) = (o.get("min", f64::NEG_INFINITY)?, o.get("max", f64::INFINITY)?);
                c.units[u].exc = Some(match o.text("model", "static")?.as_str() {
                    "dc" => { o.only(&["model", "ka", "ta", "ke", "te", "kf", "tf", "a", "b", "min", "max"])?; Exc::Dc { ka: o.pos("ka")?, ta: o.pos("ta")?, ke: o.get("ke", 1.0)?, te: o.pos("te")?, kf: o.get("kf", 0.0)?, tf: o.get("tf", 1.0)?, a: o.get("a", 0.0)?, b: o.get("b", 0.0)?, lo, hi } }
                    "static" => { o.only(&["model", "ka", "ta", "tb", "tc", "tr", "min", "max"])?; Exc::Static { ka: o.pos("ka")?, ta: o.get("ta", 0.01)?.max(1e-3), tb: o.get("tb", 1.0)?, tc: o.get("tc", o.get("tb", 1.0)?)?, tr: o.get("tr", 0.01)?.max(1e-3), lo, hi } }
                    s => return Err(format!("exciter: model \"{}\" tidak dikenal (static, dc)", s)),
                });
            }
            "governor" => {
                let u = unit(&c)?;
                let (lo, hi) = (o.get("min", 0.0)?, o.get("max", 1e3)?);
                c.units[u].gov = Some(match o.text("model", "steam")?.as_str() {
                    "steam" => { o.only(&["model", "r", "t1", "tch", "trh", "fhp", "min", "max"])?; Gov::Steam { r: o.pos("r")?, t1: o.get("t1", 0.2)?, tch: o.get("tch", 0.3)?, trh: o.get("trh", 7.0)?, fhp: o.get("fhp", 1.0)?, lo, hi } }
                    "hydro" => { o.only(&["model", "r", "rt", "tr", "tg", "tw", "min", "max"])?; let (r, tw) = (o.pos("r")?, o.get("tw", 1.0)?); Gov::Hydro { r, rt: o.get("rt", 0.4)?, tr: o.get("tr", 5.0)?, tg: o.get("tg", 0.2)?, tw, lo, hi } }
                    s => return Err(format!("governor: model \"{}\" tidak dikenal (steam, hydro)", s)),
                });
            }
            "stabilizer" => { let u = unit(&c)?; if c.units[u].exc.is_none() { return Err(format!("stabilizer: {} belum punya exciter", c.units[u].name)); } o.only(&["k", "tw", "t1", "t2", "t3", "t4", "max"])?; c.units[u].pss = Some(Pss { k: o.pos("k")?, tw: o.get("tw", 10.0)?, t1: o.get("t1", 0.05)?, t2: o.get("t2", 0.02)?, t3: o.get("t3", 3.0)?, t4: o.get("t4", 5.4)?, lim: o.get("max", 0.1)? }); }
            "converter" => { o.only(&["p", "q", "tp", "tq", "kv", "imax", "name"])?; let b = bus(&c, 0)?; let (p, q) = (o.need("p")?, o.get("q", 0.0)?); if c.net.bus[b].kind == Kind::Slack { return Err("converter: jangan dipasang di bus slack".into()); } c.net.bus[b].pg += p; c.net.bus[b].qg += q; let n = o.text("name", &format!("C{}", c.net.bus[b].id))?; c.convs.push(Conv::new(b, n, p, q, o.get("tp", 0.02)?, o.get("tq", 0.02)?, o.get("kv", 0.0)?, o.get("imax", 1.2 * p.hypot(q).max(0.1))?)); }
            "fault" => { o.only(&["at", "clear", "r", "x"])?; let b = bus(&c, 0)?; let (r, x) = (o.get("r", 0.0)?, o.get("x", 0.0)?); let y = if r == 0.0 && x == 0.0 { (0.0, -1e5) } else { cd((1.0, 0.0), (r, x)) }; let t = o.need("at")?; c.events.push((t, Act::Fault(b, y))); let e = o.get("clear", f64::INFINITY)?; if e.is_finite() { if e <= t { return Err("fault: clear harus sesudah at".into()); } c.events.push((e, Act::Clear(b))); } }
            "trip" => { let l = line(&c)?; c.events.push((o.need("at")?, Act::Trip(l))); }
            "close" => { let l = line(&c)?; c.events.push((o.need("at")?, Act::Close(l))); }
            "loadstep" => { let b = bus(&c, 0)?; c.events.push((o.need("at")?, Act::Load(b, o.get("p", 0.0)?, o.get("q", 0.0)?))); }
            "unit_trip" => { let u = unit(&c)?; c.events.push((o.need("at")?, Act::Unit(u))); }
            "converter_trip" => { let u = conv(&c)?; c.events.push((o.need("at")?, Act::ConvOff(u))); }
            "converter_step" => { let u = conv(&c)?; c.events.push((o.need("at")?, Act::Conv(u, o.need("scale")?))); }
            "pref_step" => { let u = unit(&c)?; c.events.push((o.need("at")?, Act::Pref(u, o.need("dp")?))); }
            "vref_step" => { let u = unit(&c)?; c.events.push((o.need("at")?, Act::Vref(u, o.need("dv")?))); }
            _ => return Err(format!("perintah '{}' tidak dikenal di blok grid", w)),
        }
    } }
    if c.net.bus.is_empty() { return Err("blok grid belum punya bus".into()); }
    Ok(c)
}

fn table(rows: Vec<Vec<f64>>) -> V { let k = rows.first().map(|r| r.len()).unwrap_or(0); tv(M::from_vec(rows.len(), k, rows.concat())) }
fn flow_rec(net: &Net, f: &Flow) -> V {
    let n = net.bus.len();
    let rows: Vec<Vec<f64>> = net.line.iter().map(|l| { let s = branch(net, l, &|i| f.phasor(i)); let big = s[0].hypot(s[1]).max(s[2].hypot(s[3])); vec![net.bus[l.a].id as f64, net.bus[l.b].id as f64, s[0], s[1], s[2], s[3], if l.rate > 0.0 { 100.0 * big / l.rate } else { 0.0 }] }).collect();
    let loss: f64 = rows.iter().map(|r| r[2] + r[4]).sum();
    let d: Vec<C> = (0..n).map(|i| net.demand(i)).collect();
    rec(vec![("bus", colv(net.bus.iter().map(|b| b.id as f64).collect())), ("v", colv(f.v.clone())), ("angle", colv(f.th.iter().map(|t| t.to_degrees()).collect())), ("p", colv((0..n).map(|i| f.pg[i] - d[i].0).collect())), ("q", colv((0..n).map(|i| f.qg[i] - d[i].1).collect())), ("pg", colv(f.pg.clone())), ("qg", colv(f.qg.clone())), ("flow", table(rows)), ("loss", V::Scalar(loss)), ("iters", V::Scalar(f.iters as f64)), ("mismatch", V::Scalar(f.err)), ("q_limited", V::List(f.limited.iter().map(|b| V::Scalar(*b as f64)).collect()))])
}

fn simulate(a: &[V], u: &str) -> R<V> {
    let c = case(a.first().ok_or("argumen 1 belum diberikan")?)?;
    let tend = a.get(1).and_then(num).filter(|t| *t > 0.0).ok_or_else(|| format!("waktu akhir harus angka positif. Pemakaian: {}", u))?;
    let dt = a.get(2).and_then(num).unwrap_or(0.005);
    if !(dt > 0.0) || tend / dt > 5e6 { return Err("dt tidak wajar".into()); }
    let mut d = Dae::new(&c)?;
    if d.n() == 0 { return Err("belum ada mesin atau konverter; tambahkan 'machine'".into()); }
    let (nu, nb) = (c.units.len(), c.net.bus.len());
    let (mut t, mut del, mut om, mut pe, mut ef, mut vm) = (vec![], vec![], vec![], vec![], vec![], vec![]);
    let mut worst = (0.0f64, f64::NAN);
    d.run(tend, dt, &mut |tt, d| {
        t.push(tt);
        let co = d.coi();
        let mut span = (f64::INFINITY, f64::NEG_INFINITY);
        for k in 0..nu { let s = d.unit(k); let a = (s[0] - co).to_degrees(); if a.is_finite() { span = (span.0.min(a), span.1.max(a)); } del.push(a); om.push(s[1]); pe.push(s[2]); ef.push(s[3]); }
        let w = if nu > 1 { span.1 - span.0 } else { span.1.abs() };
        if w > worst.0 { worst = (w, tt); }
        for i in 0..nb { vm.push(d.vm(i)); }
        true
    })?;
    let n = t.len();
    let m = |v: Vec<f64>, k: usize| tv(M::from_vec(n, k, v));
    let om2: Vec<f64> = om.iter().map(|w| w * c.net.freq).collect();
    let mut f = vec![("t", colv(t))];
    if nu > 0 { f.extend([("delta", m(del, nu)), ("omega", m(om, nu)), ("freq", m(om2, nu)), ("pe", m(pe, nu)), ("efd", m(ef, nu))]); }
    f.extend([("v", m(vm, nb)), ("units", V::List(c.units.iter().map(|u| V::Str(u.name.clone())).collect())), ("bus", colv(c.net.bus.iter().map(|b| b.id as f64).collect())), ("max_angle", V::Scalar(worst.0)), ("stable", V::Scalar((worst.0 < 180.0) as u8 as f64))]);
    Ok(rec(f))
}

/// Apakah sistem tetap serempak bila gangguan dibersihkan setelah `tc`.
fn holds(c: &Case, bus: usize, trip: Option<usize>, tc: f64) -> R<bool> {
    let mut c = c.clone();
    c.events = vec![(0.1, Act::Fault(bus, (0.0, -1e5))), (0.1 + tc, Act::Clear(bus))];
    if let Some(l) = trip { c.events.push((0.1 + tc, Act::Trip(l))); }
    let mut d = Dae::new(&c)?;
    let nu = c.units.len();
    let mut ok = true;
    let r = d.run(5.0 + tc, 0.005, &mut |_, d| { let co = d.coi(); let a: Vec<f64> = (0..nu).map(|k| (d.unit(k)[0] - co).to_degrees()).collect(); let (lo, hi) = a.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |s, v| (s.0.min(*v), s.1.max(*v))); ok = if nu > 1 { hi - lo < 180.0 } else { hi.abs() < 180.0 }; ok });
    Ok(ok && r.is_ok())
}

macro_rules! lib { ($r:ident, $($n:literal $u:literal => |$a:ident| $b:expr;)*) => {
    $( $r.register_fn($n, |$a: &[V]| -> R<V> { #[allow(unused)] const U: &str = $u; (|| -> R<V> { $b })().map_err(|e: String| format!("{}: {}", $n, e)) }); )*
    let _ = DOCS.set(&[$(($n, $u)),*]);
} }
static DOCS: std::sync::OnceLock<&'static [(&'static str, &'static str)]> = std::sync::OnceLock::new();
pub fn docs() -> &'static [(&'static str, &'static str)] { DOCS.get().copied().unwrap_or(&[]) }

pub struct GridLib;
impl AxiroLibrary for GridLib {
    fn name(&self) -> &'static str { "grid" }
    fn register(&self, r: &mut LibraryRegistry) { lib! { r,
    "power_flow" "power_flow(G)  aliran daya Newton-Raphson; .v .angle .pg .qg .flow [dari, ke, P, Q, P, Q, beban %] .loss" => |a| { let c = case(a.first().ok_or(U)?)?; Ok(flow_rec(&c.net, &solve(&c.net)?)) };
    "simulate_grid" "simulate_grid(G, waktu_akhir [, dt])  simulasi gangguan; .t .delta (derajat) .omega .freq .pe .efd .v .stable" => |a| simulate(a, U);
    "small_signal" "small_signal(G)  analisis eigen; .modes [riil, imajiner, frekuensi Hz, redaman %] .states .A .stable" => |a| {
        let c = case(a.first().ok_or(U)?)?;
        let d = Dae::new(&c)?;
        if d.n() == 0 { return Err("belum ada mesin; tambahkan 'machine'".into()); }
        let m = modes(&d)?;
        let rows = m.iter().map(|m| { let z = m.re.hypot(m.im); vec![m.re, m.im, m.im.abs() / (2.0 * std::f64::consts::PI), if z > 0.0 { -100.0 * m.re / z } else { 100.0 }] }).collect();
        let who = V::List(m.iter().map(|m| V::Str(m.who.iter().filter(|w| w.1 > 0.2).map(|w| format!("{} ({:.2})", w.0, w.1)).collect::<Vec<_>>().join(", "))).collect());
        // Nilai eigen nol milik acuan sudut diabaikan
        let ok = m.iter().all(|m| m.re < 1e-6 || m.re.hypot(m.im) < 1e-3);
        Ok(rec(vec![("modes", table(rows)), ("who", who), ("states", V::List(d.names().into_iter().map(V::Str).collect())), ("A", tv(d.matrix()?)), ("stable", V::Scalar(ok as u8 as f64))]))
    };
    "critical_time" "critical_time(G, bus [, [dari, ke]] [, maksimum])  waktu pembersihan kritis gangguan tiga fase (detik)" => |a| {
        let c = case(a.first().ok_or(U)?)?;
        if c.units.is_empty() { return Err("belum ada mesin".into()); }
        let b = c.net.at(a.get(1).and_then(num).ok_or(U)? as i64)?;
        let trip = match a.get(2) { Some(v @ (V::List(_) | V::Tensor(_))) => { let p = ten(v)?.data; if p.len() != 2 { return Err("saluran ditulis [dari, ke]".into()); } let (i, j) = (c.net.at(p[0] as i64)?, c.net.at(p[1] as i64)?); Some(c.net.line.iter().position(|l| (l.a, l.b) == (i, j) || (l.b, l.a) == (i, j)).ok_or("saluran tidak ada")?) } _ => None };
        let top = a.last().and_then(num).filter(|_| a.len() > 2 && matches!(a.last(), Some(V::Scalar(_)))).unwrap_or(1.0);
        let (mut lo, mut hi) = (0.0, top);
        if holds(&c, b, trip, top)? { return Ok(V::Scalar(f64::INFINITY)); }
        if !holds(&c, b, trip, 0.001)? { return Ok(V::Scalar(0.0)); }
        while hi - lo > 5e-4 { let m = 0.5 * (lo + hi); if holds(&c, b, trip, m)? { lo = m; } else { hi = m; } }
        Ok(V::Scalar(lo))
    };
    "voltage_curve" "voltage_curve(G [, [\"bus\", [5, 6], \"share\", 1]])  kurva P-V kontinuasi; .lambda .v .max" => |a| {
        let c = case(a.first().ok_or(U)?)?;
        let o = Opt::new(a.get(1), &["bus", "share"])?;
        let only: Option<Vec<usize>> = match o.get("bus") { Some(v) => Some(ten(v)?.data.iter().map(|b| c.net.at(*b as i64)).collect::<R<_>>()?), None => None };
        let p = continuation(&c.net, only.as_deref(), o.num("share", 1.0)? != 0.0)?;
        let top = p.iter().map(|q| q.0).fold(0.0, f64::max);
        Ok(rec(vec![("lambda", colv(p.iter().map(|q| q.0).collect())), ("v", table(p.into_iter().map(|q| q.1).collect())), ("max", V::Scalar(top)), ("bus", colv(c.net.bus.iter().map(|b| b.id as f64).collect()))]))
    };
    "ybus" "ybus(G)  matriks admitansi; .G .B" => |a| { let c = case(a.first().ok_or(U)?)?; let n = c.net.bus.len(); let (mut g, mut b) = (M::zeros(n, n), M::zeros(n, n)); for (i, r) in c.net.ybus().iter().enumerate() { for (j, v) in r { g.data[i * n + j] = v.0; b.data[i * n + j] = v.1; } } Ok(rec(vec![("G", tv(g)), ("B", tv(b))])) };
    } }
}
