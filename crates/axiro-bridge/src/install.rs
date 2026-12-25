//! On-demand installation of open-source optimization solvers and packages requested by the user.
//!
//! Legal notice: AXIRO does NOT distribute or bundle any third-party solver.
//! When the user clicks Install:
//! - Native open-source solvers are downloaded directly from conda-forge via `micromamba` (BSD-3-Clause),
//!   whose version and SHA-256 checksum are pinned here.
//! - Open-source Python solver packages (from the FelooPy Engines catalog) are downloaded directly from PyPI
//!   into an isolated AXIRO-managed Python environment (`solvers/py-env`), never modifying system Python.
//! - Commercial / non-free solvers are NEVER auto-installed: users must accept the vendor's license and
//!   download from the official vendor website.
use crate::{catalog::{self, How, Kind}, command, config_file, run};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// (solver id, conda-forge packages, estimated Windows download size in MB)
const PKG: &[(&str, &[&str], u32)] = &[
    ("highs", &["highs"], 6), ("glpk", &["glpk"], 5), ("lpsolve", &["lp_solve"], 2),
    ("cbc", &["coin-or-cbc", BLAS], 152), ("clp", &["coin-or-clp", BLAS], 148),
    ("ipopt", &["ipopt", BLAS], 15), ("scip", &["scip", BLAS], 35),
    ("osqp", &["python", "osqp", "scipy", BLAS], 66), ("scs", &["python", "scs", "scipy", BLAS], 66),
    #[cfg(not(windows))] ("bonmin", &["coin-or-bonmin", BLAS], 55),
];
/// Mesin selain solver optimasi, dipasang dengan cara yang sama tetapi dimuat oleh crate lain. Versinya dipatok.
const TOOLS: &[(&str, &[&str])] = &[("mujoco", &["libmujoco=3.3.7"])];
/// Folder mesin tambahan yang dipasang AXIRO.
pub fn home(id: &str) -> Option<PathBuf> { root().map(|r| r.join(id)).filter(|p| p.join(DONE).is_file()) }
/// Pasang mesin tambahan dari conda-forge, lalu periksa dengan `test`.
pub fn install_tool(id: &str, test: impl FnOnce() -> Result<String, String>) -> Result<String, String> {
    let (id, pkgs) = TOOLS.iter().find(|p| p.0 == id).ok_or_else(|| format!("unknown engine '{id}'"))?;
    if cfg!(not(target_arch = "x86_64")) || cfg!(target_os = "macos") { return Err(format!("{id}: automatic installation is available on 64-bit Windows and Linux only")); }
    let _one = LOCK.lock().unwrap_or_else(|p| p.into_inner());
    conda(&root().ok_or("configuration directory not found")?, id, pkgs, test)
}
const BLAS: &str = "libblas=*=*openblas";
#[cfg(windows)]
const TOOL: (&str, &str, &str) = ("win-64/micromamba-2.10.0-1.tar.bz2", "5f16d17c6f363188752199f35792427e5cd3fb273490858213468969091064c9", "Library/bin/micromamba.exe");
#[cfg(not(windows))]
const TOOL: (&str, &str, &str) = ("linux-64/micromamba-2.10.0-1.tar.bz2", "ac4e93e4e20c41525042e7c789efc6a3a615a954dfed52afebe83ddafe4199ad", "bin/micromamba");
const HOST: &str = "https://conda.anaconda.org/conda-forge/";
const DONE: &str = ".axiro-selesai";
const PY_ENV: &str = "py-env";
static LOCK: Mutex<()> = Mutex::new(());

/// Estimated download size (MB), or None if this solver cannot be auto-installed.
pub fn size(id: &str) -> Option<u32> {
    if cfg!(not(target_arch = "x86_64")) || cfg!(target_os = "macos") { return None; }
    if let Some(p) = PKG.iter().find(|p| p.0 == id) { return Some(p.2); }
    let e = catalog::find(id)?;
    if e.kind == Kind::Open && !e.pypi.is_empty() && e.exe.first().is_some_and(|x| x.1 == How::PyPkg) {
        return Some(if py_env_python().is_some() { 15 } else { 65 });
    }
    None
}

/// How this package can be installed: "conda", "pypi", or "manual".
pub fn install_kind(id: &str) -> &'static str {
    if PKG.iter().any(|p| p.0 == id) { return "conda"; }
    if let Some(e) = catalog::find(id) {
        if e.kind == Kind::Open && !e.pypi.is_empty() && e.exe.first().is_some_and(|x| x.1 == How::PyPkg) {
            return "pypi";
        }
    }
    "manual"
}

fn root() -> Option<PathBuf> {
    if std::env::var_os("AXIRO_CONFIG_DIR").is_none() {
        if let Some(p) = std::env::var_os("LOCALAPPDATA") { return Some(crate::own(PathBuf::from(p)).join("solvers")); }
    }
    Some(config_file()?.parent()?.join("solvers"))
}

fn py_env_dir() -> Option<PathBuf> { Some(root()?.join(PY_ENV)) }
fn py_marker(id: &str) -> Option<PathBuf> { Some(py_env_dir()?.join(format!(".axiro-pkg-{}", id.to_lowercase()))) }

/// Path to the isolated AXIRO-managed Python interpreter if bootstrapped.
pub(crate) fn py_env_python() -> Option<PathBuf> {
    let d = py_env_dir()?;
    if !d.join(DONE).is_file() { return None; }
    let p = if cfg!(windows) { d.join("python.exe") } else { d.join("bin/python") };
    p.is_file().then_some(p)
}

/// Returns the isolated Python interpreter if PyPI package `id` was installed by AXIRO.
pub(crate) fn py_pkg_python(id: &str) -> Option<PathBuf> {
    let m = py_marker(id)?;
    if !m.is_file() { return None; }
    py_env_python()
}

/// Executable directories of a solver installed by AXIRO, if installation completed.
pub(crate) fn bins(id: &str) -> Vec<PathBuf> {
    let Some(p) = root().map(|r| r.join(id)).filter(|p| p.join(DONE).is_file() || p.join(".axion-selesai").is_file()) else { return vec![] };
    if cfg!(windows) { ["Library\\bin", "", "Library\\mingw-w64\\bin", "Library\\usr\\bin", "Scripts"].iter().map(|s| p.join(s)).collect() } else { vec![p.join("bin")] }
}

pub fn managed(id: &str) -> bool { !bins(id).is_empty() || py_pkg_python(id).is_some() }

fn tail(t: &str) -> String { let l: Vec<&str> = t.lines().map(str::trim).filter(|l| !l.is_empty()).collect(); l[l.len().saturating_sub(4)..].join(" | ") }
fn step(what: &str, c: std::process::Command, dir: &Path, limit: f64) -> Result<(), String> {
    let (t, ok) = run(c, dir, limit).and_then(|(t, killed)| if killed { Err(format!("{what}: timed out and stopped")) } else { Ok((t.clone(), !t.contains("critical libmamba"))) })?;
    if ok { Ok(()) } else { Err(format!("{what}: {}", tail(&t))) }
}

fn tool(r: &Path) -> Result<PathBuf, String> {
    let exe = r.join("tool").join(TOOL.2);
    if exe.is_file() { return Ok(exe); }
    let d = r.join("tool");
    std::fs::create_dir_all(&d).map_err(|e| format!("cannot create {}: {e}", d.display()))?;
    let f = d.join("micromamba.tar.bz2");
    let _ = std::fs::remove_file(&f);
    let mut c = command(Path::new("curl"));
    c.args(["-sSfL", "--proto", "=https", "--retry", "3", "-o"]).arg(&f).arg(format!("{HOST}{}", TOOL.0));
    step("installer tool download", c, &d, 600.0)?;
    let b = std::fs::read(&f).map_err(|_| format!("installer download failed: {}. Check your internet connection.", tail(&std::fs::read_to_string(d.join("log.txt")).unwrap_or_default())))?;
    let h: String = Sha256::digest(&b).iter().map(|v| format!("{v:02x}")).collect();
    if h != TOOL.1 { let _ = std::fs::remove_file(&f); return Err("installer checksum mismatch; download aborted for security".into()); }
    let mut c = command(Path::new("tar"));
    c.arg("-xf").arg(&f).arg(TOOL.2);
    step("extracting installer tool", c, &d, 120.0)?;
    let _ = std::fs::remove_file(&f);
    if exe.is_file() { Ok(exe) } else { Err(format!("could not extract installer tool: {}", tail(&std::fs::read_to_string(d.join("log.txt")).unwrap_or_default()))) }
}

fn ensure_py_env(r: &Path) -> Result<PathBuf, String> {
    if let Some(py) = py_env_python() { return Ok(py); }
    let exe = tool(r)?;
    let to = r.join(PY_ENV);
    let _ = std::fs::remove_dir_all(&to);
    let cache = r.join("cache");
    std::fs::create_dir_all(&cache).map_err(|e| e.to_string())?;
    let mut c = command(&exe);
    c.args(["create", "-y", "--no-rc", "--no-env", "--override-channels", "-c", "conda-forge", "-r"]).arg(&cache).arg("-p").arg(&to).args(["python=3.11", "pip"]);
    let out = step("bootstrapping isolated Python environment", c, &cache, 3600.0);
    let log = tail(&std::fs::read_to_string(cache.join("log.txt")).unwrap_or_default());
    let _ = std::fs::remove_dir_all(&cache);
    out?;
    if !to.join("conda-meta").is_dir() {
        let _ = std::fs::remove_dir_all(&to);
        return Err(format!("Python environment setup failed: {log}"));
    }
    std::fs::write(to.join(DONE), "python=3.11 pip").map_err(|e| e.to_string())?;
    py_env_python().ok_or_else(|| "Python executable not found after environment setup".into())
}

/// Download and install an open-source solver or Python optimization package, then verify it.
fn conda(r: &Path, id: &str, pkgs: &[&str], test: impl FnOnce() -> Result<String, String>) -> Result<String, String> {
    let exe = tool(r)?;
    let to = r.join(id);
    let _ = std::fs::remove_dir_all(&to);
    let cache = r.join("cache");
    std::fs::create_dir_all(&cache).map_err(|e| e.to_string())?;
    let mut c = command(&exe);
    c.args(["create", "-y", "--no-rc", "--no-env", "--override-channels", "-c", "conda-forge", "-r"]).arg(&cache).arg("-p").arg(&to).args(pkgs);
    let out = step("installation", c, &cache, 3600.0);
    let log = tail(&std::fs::read_to_string(cache.join("log.txt")).unwrap_or_default());
    let _ = std::fs::remove_dir_all(&cache);
    let ok = out.and_then(|_| if to.join("conda-meta").is_dir() { std::fs::write(to.join(DONE), pkgs.join(" ")).map_err(|e| e.to_string()) } else { Err(format!("installation failed: {log}")) }).and_then(|_| test());
    if ok.is_err() { let _ = std::fs::remove_dir_all(&to); }
    ok
}

pub fn install(id: &str) -> Result<String, String> {
    let e = catalog::find(id).ok_or_else(|| format!("unknown solver '{id}'"))?;
    if e.kind == Kind::Commercial {
        return Err(format!("{} has a commercial license: download and accept its license at {}. Once installed, AXIRO will detect it automatically.", e.name, e.url));
    }
    if size(e.id).is_none() {
        return Err(format!("{} is not available for automatic installation on this system. Download it from {}", e.name, e.url));
    }
    let _one = LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let r = root().ok_or("configuration directory not found")?;

    // Path A: Native conda-forge solver
    if let Some((_, pkgs, _)) = PKG.iter().find(|p| p.0 == e.id) {
        return conda(&r, e.id, pkgs, || crate::self_test(e.id));
    }

    // Path B: Open-source PyPI optimization package in isolated py-env
    if !e.pypi.is_empty() && e.exe.first().is_some_and(|x| x.1 == How::PyPkg) {
        let py = ensure_py_env(&r)?;
        let work = r.join(PY_ENV);
        let mut c = command(&py);
        c.args(["-m", "pip", "install", "--no-cache-dir", "--disable-pip-version-check", e.pypi]);
        let (log, killed) = run(c, &work, 1800.0)?;
        if killed { return Err(format!("pip install {}: timed out", e.pypi)); }
        let m = py_marker(e.id).ok_or("marker path error")?;
        std::fs::write(&m, e.pypi).map_err(|err| err.to_string())?;
        match crate::self_test(e.id) {
            Ok(msg) => return Ok(msg),
            Err(err) => {
                let _ = std::fs::remove_file(&m);
                return Err(format!("pip install {} failed: {} ({})", e.pypi, err, tail(&log)));
            }
        }
    }

    Err(format!("{} cannot be installed automatically. Visit {}", e.name, e.url))
}

/// Remove a solver installed by AXIRO. User-installed solvers outside AXIRO are never touched.
pub fn remove(id: &str) -> Result<(), String> {
    let e = catalog::find(id).ok_or_else(|| format!("unknown solver '{id}'"))?;
    if !managed(e.id) { return Err(format!("{} was not installed by AXIRO", e.name)); }
    let _one = LOCK.lock().unwrap_or_else(|p| p.into_inner());
    if let Some(py) = py_pkg_python(e.id) {
        if let Some(dir) = py_env_dir() {
            let mut c = command(&py);
            c.args(["-m", "pip", "uninstall", "-y", e.pypi]);
            let _ = run(c, &dir, 300.0);
        }
        if let Some(m) = py_marker(e.id) { let _ = std::fs::remove_file(m); }
        return Ok(());
    }
    std::fs::remove_dir_all(root().unwrap().join(e.id)).map_err(|x| format!("cannot remove {}: {x}", e.name))
}

/// Solver DLLs live in their own folder; expose them only to that solver process.
pub(crate) fn environment(exe: &Path, c: &mut std::process::Command) {
    let Some(id) = exe.ancestors().find(|a| a.join(DONE).is_file()).and_then(|a| a.file_name()).and_then(|n| n.to_str().map(String::from)) else { return };
    let mut v = bins(&id);
    if let Some(p) = std::env::var_os("PATH") { v.extend(std::env::split_paths(&p)); }
    if let Ok(p) = std::env::join_paths(v) { c.env("PATH", p); }
}
