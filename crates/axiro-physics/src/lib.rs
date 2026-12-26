//! MuJoCo dimuat saat pertama dipakai; pustakanya tidak ikut dibagikan bersama AXIRO.
//! Letak field struct dipatok untuk satu versi (`offsets.rs`), dan versi pustaka diperiksa sebelum dipakai.
mod offsets;
use libloading::Library;
use offsets::*;
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

type P = *mut c_void;
macro_rules! api { ($($n:ident: fn($($a:ty),*) $(-> $r:ty)?;)*) => {
    #[allow(non_snake_case)] struct Api { $($n: unsafe extern "C" fn($($a),*) $(-> $r)?,)* _lib: Library }
    impl Api { unsafe fn load(l: Library) -> Result<Api, String> { Ok(Api { $($n: *l.get(concat!(stringify!($n), "\0").as_bytes()).map_err(|e| format!("MuJoCo: {e}"))?,)* _lib: l }) } }
} }
api! {
    mj_version: fn() -> c_int;
    mj_loadXML: fn(*const c_char, P, *mut c_char, c_int) -> P;
    mj_parseXMLString: fn(*const c_char, P, *mut c_char, c_int) -> P;
    mj_compile: fn(P, P) -> P;
    mjs_getError: fn(P) -> *const c_char;
    mj_deleteSpec: fn(P);
    mj_deleteModel: fn(P);
    mj_makeData: fn(P) -> P;
    mj_deleteData: fn(P);
    mj_resetData: fn(P, P);
    mj_resetDataKeyframe: fn(P, P, c_int);
    mj_forward: fn(P, P);
    mj_inverse: fn(P, P);
    mj_step: fn(P, P);
    mjd_transitionFD: fn(P, P, f64, u8, *mut f64, *mut f64, *mut f64, *mut f64);
    mj_differentiatePos: fn(P, *mut f64, f64, *const f64, *const f64);
    mj_integratePos: fn(P, *mut f64, *const f64, f64);
    mj_jacSubtreeCom: fn(P, P, *mut f64, c_int);
    mj_jacBodyCom: fn(P, P, *mut f64, *mut f64, c_int);
    mj_name2id: fn(P, c_int, *const c_char) -> c_int;
    mj_id2name: fn(P, c_int, c_int) -> *const c_char;
}
/// mjtObj
pub const BODY: c_int = 1;
pub const JOINT: c_int = 3;
pub const ACTUATOR: c_int = 19;

static API: OnceLock<Api> = OnceLock::new();
static WARN: Mutex<Option<String>> = Mutex::new(None);
unsafe extern "C" fn warned(s: *const c_char) { *WARN.lock().unwrap_or_else(|e| e.into_inner()) = Some(CStr::from_ptr(s).to_string_lossy().into_owned()); }
/// Peringatan terakhir dari MuJoCo, misalnya simulasi menyimpang.
pub fn warning() -> Option<String> { WARN.lock().unwrap_or_else(|e| e.into_inner()).take() }

pub const ID: &str = "mujoco";
const VER: &str = "3.3.7";
fn candidates() -> Vec<PathBuf> {
    if let Some(p) = std::env::var_os("AXIRO_MUJOCO") { return vec![p.into()]; }
    let Some(h) = axiro_bridge::install::home(ID) else { return vec![] };
    if cfg!(windows) { vec![h.join("Library").join("bin").join("mujoco.dll")] } else { vec![h.join("lib").join(format!("libmujoco.so.{VER}")), h.join("lib").join("libmujoco.so")] }
}
fn open(p: &Path) -> Result<Library, libloading::Error> {
    // DLL pendamping dicari di folder yang sama, bukan di PATH
    #[cfg(windows)] unsafe { libloading::os::windows::Library::load_with_flags(p, libloading::os::windows::LOAD_WITH_ALTERED_SEARCH_PATH).map(Into::into) }
    #[cfg(not(windows))] unsafe { Library::new(p) }
}
fn api() -> Result<&'static Api, String> {
    if let Some(a) = API.get() { return Ok(a); }
    let f = candidates().into_iter().find(|p| p.is_file()).ok_or("mesin fisika MuJoCo belum terpasang; jalankan sekali: install_solver(\"mujoco\")")?;
    unsafe {
        let l = open(&f).map_err(|e| format!("MuJoCo tidak dapat dimuat: {e}"))?;
        if let Ok(w) = l.get::<*mut Option<unsafe extern "C" fn(*const c_char)>>(b"mju_user_warning\0") { **w = Some(warned); }
        let a = Api::load(l)?;
        let v = (a.mj_version)();
        if v != VERSION { return Err(format!("AXIRO memakai MuJoCo {VER}, tetapi yang ditemukan versi {}.{}.{}; jalankan install_solver(\"mujoco\")", v / 100, v / 10 % 10, v % 10)); }
        let _ = API.set(a);
    }
    Ok(API.get().unwrap())
}
pub fn installed() -> bool { api().is_ok() }
/// Pasang dari conda-forge bila belum ada.
pub fn install() -> Result<String, String> { if installed() { return Ok("sudah terpasang".into()); } axiro_bridge::install::install_tool(ID, || api().map(|_| format!("MuJoCo {VER} siap"))) }

/// Satu robot: model dan keadaannya.
pub struct Robot { m: P, d: P, a: &'static Api, pub nq: usize, pub nv: usize, pub nu: usize, pub na: usize, pub nbody: usize, pub ngeom: usize, pub nkey: usize, pub dt: f64 }
unsafe impl Send for Robot {}
impl Drop for Robot { fn drop(&mut self) { unsafe { (self.a.mj_deleteData)(self.d); (self.a.mj_deleteModel)(self.m); } } }

/// Bentuk satu geom untuk digambar.
pub struct Geom { pub kind: i32, pub size: [f64; 3], pub rgba: [f32; 4], pub group: i32 }

impl Robot {
    /// `src` = berkas MJCF/URDF, atau teks XML langsung bila diawali '<'.
    pub fn load(src: &str) -> Result<Robot, String> {
        let a = api()?; let mut e = vec![0u8; 1024]; let c = CString::new(src).map_err(|_| "nama atau teks model memuat karakter nol")?;
        let msg = |e: &[u8]| CStr::from_bytes_until_nul(e).map(|s| s.to_string_lossy().trim().to_string()).unwrap_or_default();
        unsafe {
            let ep = e.as_mut_ptr() as *mut c_char; let nil = std::ptr::null_mut();
            let m = if src.trim_start().starts_with('<') {
                let s = (a.mj_parseXMLString)(c.as_ptr(), nil, ep, 1024);
                if s.is_null() { return Err(format!("model robot: {}", msg(&e))); }
                let m = (a.mj_compile)(s, nil);
                let why = if m.is_null() { CStr::from_ptr((a.mjs_getError)(s)).to_string_lossy().into_owned() } else { String::new() };
                (a.mj_deleteSpec)(s);
                if m.is_null() { return Err(format!("model robot: {why}")); } m
            } else {
                if !Path::new(src).is_file() { return Err(format!("berkas robot '{src}' tidak ditemukan")); }
                let m = (a.mj_loadXML)(c.as_ptr(), nil, ep, 1024); if m.is_null() { return Err(format!("{src}: {}", msg(&e))); } m
            };
            let d = (a.mj_makeData)(m); if d.is_null() { (a.mj_deleteModel)(m); return Err("memori tidak cukup untuk robot ini".into()); }
            let n = |o| *(m.byte_add(o) as *const c_int) as usize;
            let r = Robot { m, d, a, nq: n(M_nq), nv: n(M_nv), nu: n(M_nu), na: n(M_na), nbody: n(M_nbody), ngeom: n(M_ngeom), nkey: n(M_nkey), dt: *(m.byte_add(M_timestep) as *const f64) };
            (a.mj_forward)(m, d); Ok(r)
        }
    }
    unsafe fn arr<T>(&self, b: P, o: usize, n: usize) -> &[T] { if n == 0 { return &[]; } std::slice::from_raw_parts(*(b.byte_add(o) as *const *const T), n) }
    #[allow(clippy::mut_from_ref)]
    unsafe fn dat(&mut self, o: usize, n: usize) -> &mut [f64] { if n == 0 { return &mut []; } std::slice::from_raw_parts_mut(*(self.d.byte_add(o) as *const *mut f64), n) }
    fn fit(v: &[f64], n: usize, w: &str) -> Result<(), String> { if v.len() != n { return Err(format!("{w} harus berisi {n} angka, bukan {}", v.len())); } if v.iter().any(|x| !x.is_finite()) { return Err(format!("{w} memuat angka tak hingga atau NaN")); } Ok(()) }

    pub fn time(&self) -> f64 { unsafe { *(self.d.byte_add(D_time) as *const f64) } }
    pub fn contacts(&self) -> usize { unsafe { *(self.d.byte_add(D_ncon) as *const c_int) as usize } }
    pub fn q(&self) -> &[f64] { unsafe { self.arr(self.d, D_qpos, self.nq) } }
    pub fn v(&self) -> &[f64] { unsafe { self.arr(self.d, D_qvel, self.nv) } }
    pub fn u(&self) -> &[f64] { unsafe { self.arr(self.d, D_ctrl, self.nu) } }
    pub fn force(&self) -> &[f64] { unsafe { self.arr(self.d, D_actuator_force, self.nu) } }
    pub fn qfrc_actuator(&self) -> &[f64] { unsafe { self.arr(self.d, D_qfrc_actuator, self.nv) } }
    pub fn mass(&self) -> f64 { unsafe { self.arr::<f64>(self.m, M_body_subtreemass, self.nbody)[0] } }
    pub fn limits(&self) -> Vec<[f64; 2]> { unsafe { let (l, r) = (self.arr::<u8>(self.m, M_actuator_ctrllimited, self.nu), self.arr::<f64>(self.m, M_actuator_ctrlrange, 2 * self.nu)); (0..self.nu).map(|i| if l[i] != 0 { [r[2 * i], r[2 * i + 1]] } else { [f64::NEG_INFINITY, f64::INFINITY] }).collect() } }
    pub fn id(&self, kind: c_int, name: &str) -> Result<usize, String> {
        let c = CString::new(name).map_err(|_| "nama tidak sah")?; let i = unsafe { (self.a.mj_name2id)(self.m, kind, c.as_ptr()) };
        if i < 0 { Err(format!("'{name}' tidak ada; yang ada: {}", self.names(kind).join(", "))) } else { Ok(i as usize) }
    }
    pub fn names(&self, kind: c_int) -> Vec<String> {
        let n = match kind { BODY => self.nbody, ACTUATOR => self.nu, _ => unsafe { *(self.m.byte_add(M_njnt) as *const c_int) as usize } };
        (0..n).map(|i| unsafe { let p = (self.a.mj_id2name)(self.m, kind, i as c_int); if p.is_null() { format!("#{i}") } else { CStr::from_ptr(p).to_string_lossy().into_owned() } }).collect()
    }
    /// Nama sendi untuk tiap derajat kebebasan.
    pub fn dofs(&self) -> Vec<String> { let j = self.names(JOINT); unsafe { self.arr::<c_int>(self.m, M_dof_jntid, self.nv) }.iter().map(|i| j[*i as usize].clone()).collect() }

    pub fn reset(&mut self, key: Option<usize>) -> Result<(), String> {
        match key { Some(k) if k >= self.nkey => return Err(format!("pose {k} tidak ada; model ini punya {} pose (mulai dari 0)", self.nkey)), Some(k) => unsafe { (self.a.mj_resetDataKeyframe)(self.m, self.d, k as c_int) }, None => unsafe { (self.a.mj_resetData)(self.m, self.d) } }
        unsafe { (self.a.mj_forward)(self.m, self.d) }; Ok(())
    }
    pub fn set(&mut self, q: &[f64], v: Option<&[f64]>) -> Result<(), String> {
        Self::fit(q, self.nq, "q")?; if let Some(v) = v { Self::fit(v, self.nv, "v")?; }
        unsafe { self.dat(D_qpos, q.len()).copy_from_slice(q); if let Some(v) = v { self.dat(D_qvel, v.len()).copy_from_slice(v); } (self.a.mj_forward)(self.m, self.d) }; Ok(())
    }
    pub fn control(&mut self, u: &[f64]) -> Result<(), String> { Self::fit(u, self.nu, "u")?; unsafe { self.dat(D_ctrl, u.len()).copy_from_slice(u) }; Ok(()) }
    pub fn forward(&mut self) { unsafe { (self.a.mj_forward)(self.m, self.d) } }
    pub fn step(&mut self, n: usize) -> Result<(), String> {
        let t = self.time(); let _ = warning();
        unsafe { for _ in 0..n { (self.a.mj_step)(self.m, self.d); } }
        // MuJoCo mengembalikan keadaan ke awal bila menyimpang; jangan biarkan itu lewat diam-diam
        if self.time() < t + self.dt * n as f64 * 0.5 { return Err(format!("simulasi menyimpang pada t = {t:.3} s ({}); perkecil timestep atau kendalinya", warning().unwrap_or_default())); }
        Ok(())
    }
    /// Gaya dan torsi luar (sumbu dunia) pada satu badan; berlaku sampai diubah.
    pub fn push(&mut self, body: &str, f: &[f64]) -> Result<(), String> {
        let b = self.id(BODY, body)?; if f.len() != 3 && f.len() != 6 { return Err("gaya harus [fx, fy, fz] atau [fx, fy, fz, tx, ty, tz]".into()); } Self::fit(f, f.len(), "gaya")?;
        let n = 6 * self.nbody; let x = unsafe { self.dat(D_xfrc_applied, n) }; x[6 * b..6 * b + 6].fill(0.0); x[6 * b..6 * b + f.len()].copy_from_slice(f); Ok(())
    }
    /// Gaya umum yang diperlukan untuk menahan pose q tanpa bergerak.
    pub fn hold(&mut self, q: &[f64]) -> Result<Vec<f64>, String> {
        let v = vec![0.0; self.nv]; self.set(q, Some(&v))?; let n = self.nv;
        unsafe { self.dat(D_qacc, n).fill(0.0); (self.a.mj_inverse)(self.m, self.d); Ok(self.arr(self.d, D_qfrc_inverse, n).to_vec()) }
    }
    /// Matriks nu x nv: torsi sendi = moment' * gaya aktuator.
    pub fn moment(&self) -> Vec<f64> {
        let mut o = vec![0.0; self.nu * self.nv];
        unsafe { let (n, a) = (self.arr::<c_int>(self.d, D_moment_rownnz, self.nu), self.arr::<c_int>(self.d, D_moment_rowadr, self.nu)); let z = (0..self.nu).map(|i| (n[i] + a[i]) as usize).max().unwrap_or(0);
            let (c, x) = (self.arr::<c_int>(self.d, D_moment_colind, z), self.arr::<f64>(self.d, D_actuator_moment, z));
            for i in 0..self.nu { for k in a[i] as usize..(a[i] + n[i]) as usize { o[i * self.nv + c[k] as usize] = x[k]; } } }
        o
    }
    /// Linearisasi diskret satu langkah di sekitar keadaan sekarang: dx+ = A dx + B du, dx = [dq; dv; da].
    pub fn linear(&mut self) -> (usize, Vec<f64>, Vec<f64>) {
        let n = 2 * self.nv + self.na; let (mut a, mut b) = (vec![0.0; n * n], vec![0.0; n * self.nu]); let nil = std::ptr::null_mut();
        unsafe { (self.a.mjd_transitionFD)(self.m, self.d, 1e-6, 1, a.as_mut_ptr(), if self.nu > 0 { b.as_mut_ptr() } else { nil }, nil, nil); } (n, a, b)
    }
    /// Selisih pose dari q1 ke q2 dalam ruang kecepatan (benar untuk quaternion).
    pub fn diff(&self, q1: &[f64], q2: &[f64]) -> Result<Vec<f64>, String> { Self::fit(q1, self.nq, "q1")?; Self::fit(q2, self.nq, "q2")?; let mut o = vec![0.0; self.nv]; unsafe { (self.a.mj_differentiatePos)(self.m, o.as_mut_ptr(), 1.0, q1.as_ptr(), q2.as_ptr()) }; Ok(o) }
    pub fn add(&self, q: &[f64], dq: &[f64]) -> Result<Vec<f64>, String> { Self::fit(q, self.nq, "q")?; Self::fit(dq, self.nv, "dq")?; let mut o = q.to_vec(); unsafe { (self.a.mj_integratePos)(self.m, o.as_mut_ptr(), dq.as_ptr(), 1.0) }; Ok(o) }
    /// Jacobian (3 x nv): letak pusat massa satu badan, letak pusat massa badan beserta cabangnya (`com`), atau putaran badan (`turn`).
    pub fn jac(&mut self, body: &str, what: &str) -> Result<Vec<f64>, String> { let b = self.id(BODY, body)? as c_int; let mut o = vec![0.0; 3 * self.nv]; unsafe { match what { "com" => (self.a.mj_jacSubtreeCom)(self.m, self.d, o.as_mut_ptr(), b), "turn" => (self.a.mj_jacBodyCom)(self.m, self.d, std::ptr::null_mut(), o.as_mut_ptr(), b), "" => (self.a.mj_jacBodyCom)(self.m, self.d, o.as_mut_ptr(), std::ptr::null_mut(), b), w => return Err(format!("pilihan '{w}' tidak dikenal; pakai \"com\" atau \"turn\"")) } } Ok(o) }
    pub fn body(&self, body: &str) -> Result<[f64; 3], String> { let b = self.id(BODY, body)?; let x = unsafe { self.arr::<f64>(self.d, D_xpos, 3 * self.nbody) }; Ok([x[3 * b], x[3 * b + 1], x[3 * b + 2]]) }
    pub fn com(&self, body: &str) -> Result<[f64; 3], String> { let b = self.id(BODY, body)?; let x = unsafe { self.arr::<f64>(self.d, D_subtree_com, 3 * self.nbody) }; Ok([x[3 * b], x[3 * b + 1], x[3 * b + 2]]) }
    pub fn geoms(&self) -> Vec<Geom> {
        let n = self.ngeom;
        unsafe { let (k, g, t, s, c) = (self.arr::<c_int>(self.m, M_geom_type, n), self.arr::<c_int>(self.m, M_geom_group, n), self.arr::<c_int>(self.m, M_geom_matid, n), self.arr::<f64>(self.m, M_geom_size, 3 * n), self.arr::<f32>(self.m, M_geom_rgba, 4 * n));
            let nm = t.iter().map(|x| (x + 1) as usize).max().unwrap_or(0); let mc = self.arr::<f32>(self.m, M_mat_rgba, 4 * nm);
            (0..n).map(|i| { let mut q = [c[4 * i], c[4 * i + 1], c[4 * i + 2], c[4 * i + 3]]; if q == [0.5, 0.5, 0.5, 1.0] && t[i] >= 0 { q.copy_from_slice(&mc[4 * t[i] as usize..4 * t[i] as usize + 4]); } Geom { kind: k[i], size: [s[3 * i], s[3 * i + 1], s[3 * i + 2]], rgba: q, group: g[i] } }).collect() }
    }
    /// Letak dan putaran satu badan.
    pub fn frame(&self, b: usize) -> (&[f64], &[f64]) { unsafe { (&self.arr::<f64>(self.d, D_xpos, 3 * self.nbody)[3 * b..3 * b + 3], &self.arr::<f64>(self.d, D_xmat, 9 * self.nbody)[9 * b..9 * b + 9]) } }
    /// Letak dan putaran (baris demi baris) semua geom di dunia.
    pub fn poses(&self) -> (&[f64], &[f64]) { unsafe { (self.arr(self.d, D_geom_xpos, 3 * self.ngeom), self.arr(self.d, D_geom_xmat, 9 * self.ngeom)) } }
}

#[cfg(test)]
mod tests {
    use super::*;
    const BALL: &str = "<mujoco><option timestep='0.001'/><worldbody><body name='b' pos='0 0 5'><freejoint/><geom type='sphere' size='.1' mass='2'/><site name='s'/></body></worldbody><actuator><motor site='s' gear='0 0 1 0 0 0' ctrllimited='true' ctrlrange='0 100'/></actuator></mujoco>";
    /// Dilewati bila MuJoCo tidak terpasang di komputer ini.
    fn ball() -> Option<Robot> { if !installed() { eprintln!("dilewati: MuJoCo belum terpasang"); return None; } Some(Robot::load(BALL).unwrap()) }
    #[test] fn free_fall_and_hover() {
        let Some(mut r) = ball() else { return }; assert_eq!((r.nq, r.nv, r.nu, r.nbody), (7, 6, 1, 2)); assert!((r.mass() - 2.0).abs() < 1e-12); assert_eq!(r.limits(), vec![[0.0, 100.0]]);
        r.step(1000).unwrap(); assert!((r.q()[2] - (5.0 - 4.905)).abs() < 0.01, "{:?}", r.q());
        r.reset(None).unwrap(); r.control(&[2.0 * 9.81]).unwrap(); r.step(500).unwrap(); assert!((r.q()[2] - 5.0).abs() < 1e-9);
        let f = r.hold(&[0.0, 0.0, 5.0, 1.0, 0.0, 0.0, 0.0]).unwrap(); assert!((f[2] - 19.62).abs() < 1e-9); assert_eq!(r.moment()[2], 1.0);
    }
    #[test] fn push_linear_and_pose_difference() {
        let Some(mut r) = ball() else { return }; r.push("b", &[4.0, 0.0, 0.0]).unwrap(); r.step(1000).unwrap(); assert!((r.v()[0] - 2.0).abs() < 1e-9);
        let (n, _, b) = r.linear(); assert_eq!(n, 12); assert!((b[8] - 0.001 / 2.0).abs() < 1e-9);
        let q = r.q().to_vec(); let p = r.add(&q, &[0.1, 0.0, 0.0, 0.2, 0.0, 0.0]).unwrap(); let d = r.diff(&q, &p).unwrap(); assert!((d[3] - 0.2).abs() < 1e-9 && (d[0] - 0.1).abs() < 1e-9);
    }
    #[test] fn mistakes_are_explained() {
        if !installed() { return; }
        assert!(Robot::load("tidak_ada.xml").err().unwrap().contains("tidak ditemukan")); assert!(Robot::load("<mujoco><salah/></mujoco>").err().unwrap().contains("salah"));
        let mut r = ball().unwrap(); assert!(r.push("x", &[0.0; 3]).unwrap_err().contains("yang ada")); assert!(r.control(&[1.0, 2.0]).is_err()); assert!(r.reset(Some(3)).is_err()); assert!(r.set(&[f64::NAN; 7], None).is_err());
    }
}
