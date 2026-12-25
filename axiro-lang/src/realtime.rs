//! Kendali berperiode, PID, dan Modbus TCP.
//! Real-time di sini bersifat lunak: Windows dan Linux biasa tidak menjamin batas waktu.
use std::cell::RefCell;
use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::sync::Arc;
use std::time::{Duration, Instant};
use crate::bytecode::Value;
use crate::aml::Record;
use crate::mathlib::A;
use crate::plugin::{AxiroLibrary, LibraryRegistry};
use crate::tensor::Tensor;

struct Rt { t0: Instant, p: Duration, k: u32, n: u64, miss: u64, sum: f64, max: f64 }
thread_local! { static RT: RefCell<Option<Rt>> = const { RefCell::new(None) }; }
fn rec(f: Vec<(&str, f64)>) -> Result<Value, String> { Ok(Value::Record(Arc::new(Record { fields: f.into_iter().map(|(k, v)| (k.into(), Value::Scalar(v))).collect(), world: None }))) }

fn modbus(a: &A, unit: u8, pdu: &[u8]) -> Result<Vec<u8>, String> {
    let port = a.int(1, 1, 65535)?;
    let bad = |e: std::io::Error| format!("{}: {}", a.n, e);
    let to = Duration::from_secs(2);
    let ad = (a.str(0)?, port as u16).to_socket_addrs().map_err(bad)?.next().ok_or("alamat tidak ditemukan")?;
    let mut s = TcpStream::connect_timeout(&ad, to).map_err(bad)?;
    s.set_read_timeout(Some(to)).map_err(bad)?; s.set_write_timeout(Some(to)).map_err(bad)?;
    let _ = s.set_nodelay(true);
    let mut q = vec![0, 1, 0, 0, 0, pdu.len() as u8 + 1, unit];
    q.extend(pdu);
    s.write_all(&q).map_err(bad)?;
    let mut h = [0u8; 7];
    s.read_exact(&mut h).map_err(bad)?;
    let n = u16::from_be_bytes([h[4], h[5]]) as usize;
    if h[..4] != [0, 1, 0, 0] || !(3..=254).contains(&n) { return Err(format!("{}: balasan bukan Modbus TCP", a.n)); }
    let mut r = vec![0u8; n - 1];
    s.read_exact(&mut r).map_err(bad)?;
    if r[0] == pdu[0] | 0x80 { return Err(format!("{}: perangkat menolak, kode {} ({})", a.n, r[1], match r[1] { 1 => "fungsi tidak didukung", 2 => "alamat tidak sah", 3 => "nilai tidak sah", 4 => "kegagalan perangkat", _ => "lihat manual perangkat" })); }
    if r[0] != pdu[0] { return Err(format!("{}: kode fungsi balasan salah", a.n)); }
    Ok(r)
}

pub struct RealtimeLib;
impl AxiroLibrary for RealtimeLib {
    fn name(&self) -> &'static str { "realtime" }
    fn register(&self, r: &mut LibraryRegistry) {
        r.register_fn("rt_start", |v| {
            let a = A { n: "rt_start", a: v, u: "rt_start(periode_ms)" };
            let p = a.num(0)?;
            if !(p >= 0.1 && p <= 3.6e6) { return Err("rt_start: periode harus 0.1 sampai 3600000 ms".into()); }
            RT.with(|c| *c.borrow_mut() = Some(Rt { t0: Instant::now(), p: Duration::from_secs_f64(p / 1e3), k: 0, n: 0, miss: 0, sum: 0.0, max: 0.0 }));
            Ok(Value::Scalar(0.0))
        });
        // Menunggu periode berikutnya; mengembalikan keterlambatan bangun (ms).
        r.register_fn("rt_wait", |_| RT.with(|c| {
            let mut c = c.borrow_mut();
            let r = c.as_mut().ok_or("rt_wait: panggil rt_start(periode_ms) dahulu")?;
            r.k += 1;
            let mut due = r.t0 + r.p * r.k;
            let now = Instant::now();
            if now > due { // periode terlewat: hitung, lalu kembali ke kisi waktu tanpa mengejar
                r.miss += 1;
                r.k = ((now - r.t0).as_secs_f64() / r.p.as_secs_f64()).ceil() as u32;
                due = r.t0 + r.p * r.k;
            }
            loop { // tidur kasar lalu putar halus
                let now = Instant::now();
                if now >= due { break; }
                let d = due - now;
                if d > Duration::from_millis(3) { std::thread::sleep(d - Duration::from_millis(2)); } else { std::hint::spin_loop(); }
            }
            let late = (Instant::now() - due).as_secs_f64() * 1e3;
            r.n += 1; r.sum += late; r.max = r.max.max(late);
            Ok(Value::Scalar(late))
        }));
        r.register_fn("rt_stats", |_| RT.with(|c| { let c = c.borrow(); let r = c.as_ref().ok_or("rt_stats: panggil rt_start dahulu")?; rec(vec![("cycles", r.n as f64), ("missed", r.miss as f64), ("late_mean_ms", if r.n > 0 { r.sum / r.n as f64 } else { 0.0 }), ("late_max_ms", r.max)]) }));
        // PID diskret, turunan pada pengukuran, anti-windup dengan penjepitan.
        r.register_fn("pid_step", |v| {
            let a = A { n: "pid_step", a: v, u: "pid_step(setpoint, ukur, ukur_lama, integral, Kp, Ki, Kd, dt, umin, umax)" };
            let mut x = [0.0; 10];
            for (i, x) in x.iter_mut().enumerate() { *x = a.num(i)?; }
            let [sp, y, y0, i0, kp, ki, kd, dt, lo, hi] = x;
            if !(dt > 0.0) || !(lo < hi) { return Err("pid_step: dt harus > 0 dan umin < umax".into()); }
            let e = sp - y;
            let i = i0 + ki * e * dt;
            let raw = kp * e + i - kd * (y - y0) / dt;
            let u = raw.clamp(lo, hi);
            let i = if (raw > hi && ki * e > 0.0) || (raw < lo && ki * e < 0.0) { i0 } else { i };
            rec(vec![("u", u), ("integral", i), ("error", e)])
        });
        r.register_fn("modbus_read", |v| {
            let a = A { n: "modbus_read", a: v, u: "modbus_read(host, port, unit, alamat, jumlah)" };
            let (u, ad, n) = (a.int(2, 0, 255)? as u8, a.int(3, 0, 65535)? as u16, a.int(4, 1, 125)? as u16);
            let [p, q] = ad.to_be_bytes();
            let r = modbus(&a, u, &[3, p, q, 0, n as u8])?;
            if r.len() != 2 + 2 * n as usize || r[1] as usize != 2 * n as usize { return Err("modbus_read: panjang balasan salah".into()); }
            Ok(Value::Tensor(Tensor::from_vec(n as usize, 1, r[2..].chunks(2).map(|b| u16::from_be_bytes([b[0], b[1]]) as f64).collect())))
        });
        r.register_fn("modbus_write", |v| {
            let a = A { n: "modbus_write", a: v, u: "modbus_write(host, port, unit, alamat, nilai 0..65535)" };
            let (u, ad, x) = (a.int(2, 0, 255)? as u8, a.int(3, 0, 65535)? as u16, a.int(4, 0, 65535)? as u16);
            let ([p, q], [h, l]) = (ad.to_be_bytes(), x.to_be_bytes());
            let pdu = [6, p, q, h, l];
            if modbus(&a, u, &pdu)? != pdu { return Err("modbus_write: gema balasan tidak cocok".into()); }
            Ok(Value::Scalar(x as f64))
        });
    }
}
