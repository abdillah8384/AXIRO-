//! External solver bridge.
//!
//! Principle: AXIRO writes a model file to a temporary folder, invokes the user's solver executable
//! as a **separate process**, and reads back the solution file. No third-party solver code or library
//! is linked, copied, or bundled. Returned solutions are always independently verified by AXIRO.

pub mod catalog;
pub mod install;
pub mod model;

use catalog::{Entry, How};
use model::Model;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status { Optimal, Feasible, Infeasible, Unbounded, Failed }
#[derive(Clone, Debug)]
pub struct Outcome { pub status: Status, pub x: Vec<f64>, pub message: String, /** Batas bawah yang dibuktikan solver (tanpa konstanta tujuan), bila dilaporkan */ pub bound: Option<f64> }

/// User-configured solver executable paths: `%APPDATA%/Axiro/solvers.json`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Config { pub paths: BTreeMap<String, String> }

/// AXIRO data folder. Legacy AXION folder is preserved if present.
pub(crate) fn own(p: PathBuf) -> PathBuf { let (n, o) = (p.join("Axiro"), p.join("Axion")); if !n.exists() && o.exists() { o } else { n } }

/// AXIRO configuration directory.
pub fn config_dir() -> Option<PathBuf> { Some(config_file()?.parent()?.to_path_buf()) }
fn config_file() -> Option<PathBuf> {
    let d = std::env::var_os("AXIRO_CONFIG_DIR").map(PathBuf::from).or_else(|| std::env::var_os("APPDATA").map(|p| own(PathBuf::from(p)))).or_else(|| std::env::var_os("HOME").map(|p| PathBuf::from(p).join(".config/axiro")))?;
    Some(d.join("solvers.json"))
}
impl Config {
    pub fn load() -> Config { config_file().and_then(|p| std::fs::read_to_string(p).ok()).and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default() }
    pub fn save(&self) -> Result<(), String> {
        let p = config_file().ok_or("configuration directory not found")?;
        std::fs::create_dir_all(p.parent().unwrap()).and_then(|_| std::fs::write(&p, serde_json::to_string_pretty(self).unwrap())).map_err(|e| format!("failed to save configuration: {e}"))
    }
}

fn which(n: &str, dirs: &[PathBuf]) -> Option<PathBuf> {
    let names: Vec<String> = if cfg!(windows) { vec![format!("{n}.exe"), format!("{n}.bat"), format!("{n}.cmd")] } else { vec![n.to_string()] };
    dirs.iter().flat_map(|d| names.iter().map(move |n| d.join(n))).find(|p| p.is_file())
}

/// Directories searched: AXIRO_SOLVER_DIR, PATH, and standard Windows install paths.
fn dirs() -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = vec![];
    for k in ["AXIRO_SOLVER_DIR", "PATH"] { if let Some(p) = std::env::var_os(k) { v.extend(std::env::split_paths(&p)); } }
    for (k, s) in [("GUROBI_HOME", "bin"), ("COPT_HOME", "bin"), ("XPRESSDIR", "bin"), ("KNITRODIR", "knitroampl")] { if let Some(p) = std::env::var_os(k) { v.push(PathBuf::from(p).join(s)); } }
    #[cfg(windows)]
    {
        let sub = |root: &str, pre: &str, tail: &str, v: &mut Vec<PathBuf>| { if let Ok(r) = std::fs::read_dir(root) { let mut m: Vec<PathBuf> = r.flatten().map(|e| e.path()).filter(|p| p.file_name().is_some_and(|n| n.to_string_lossy().to_lowercase().starts_with(pre))).collect(); m.sort(); m.reverse(); v.extend(m.into_iter().map(|p| p.join(tail))); } };
        sub("C:\\", "gurobi", "win64\\bin", &mut v);
        sub("C:\\Program Files\\IBM\\ILOG", "cplex_studio", "cplex\\bin\\x64_win64", &mut v);
        sub("C:\\Program Files", "scipopt", "bin", &mut v);
        sub("C:\\Program Files", "copt", "bin", &mut v);
        sub("C:\\Program Files\\Mosek", "", "tools\\platform\\win64x86\\bin", &mut v);
        sub("C:\\Program Files", "highs", "bin", &mut v);
        for p in ["C:\\xpressmp\\bin", "C:\\Program Files\\glpk\\w64", "C:\\glpk\\w64", "C:\\ampl", "C:\\AMPL", "C:\\baron"] { v.push(p.into()); }
        if let Some(h) = std::env::var_os("USERPROFILE") { for s in ["AMPL", "scip\\bin", "scip", "tools"] { v.push(PathBuf::from(&h).join(s)); } }
    }
    v
}

/// Locate a solver executable and its protocol, if installed.
pub fn locate(e: &Entry, c: &Config) -> Option<(PathBuf, How)> {
    if let Some(p) = c.paths.get(e.id).map(PathBuf::from).filter(|p| p.is_file()) {
        let stem = p.file_stem().map(|s| s.to_string_lossy().to_lowercase()).unwrap_or_default();
        let how = e.exe.iter().find(|x| x.0.eq_ignore_ascii_case(&stem)).unwrap_or(&e.exe[0]).1;
        return Some((p, how));
    }
    if e.exe.first().is_some_and(|x| x.1 == How::PyPkg) {
        return install::py_pkg_python(e.id).map(|p| (p, How::PyPkg));
    }
    let d: Vec<PathBuf> = install::bins(e.id).into_iter().chain(dirs()).collect();
    let f = e.exe.iter().find_map(|(n, h)| if *h == How::Link || *h == How::PyPkg { None } else { which(n, &d).map(|p| (p, *h)) })?;
    let m = match f.1 { How::PyOsqp => "osqp", How::PyScs => "scs", _ => return Some(f) };
    let ok = command(&f.0).args(["-c", &format!("import importlib.util,sys;sys.exit(0 if importlib.util.find_spec('{m}') and importlib.util.find_spec('scipy') else 1)")]).stdout(Stdio::null()).stderr(Stdio::null()).status().is_ok_and(|s| s.success());
    ok.then_some(f)
}

#[derive(Clone, Debug, Serialize)]
pub struct Found {
    #[serde(flatten)]
    pub entry: Entry,
    pub path: Option<String>,
    pub callable: bool,
    /// Estimated download size in MB if one-click installable.
    pub install_mb: Option<u32>,
    /// "conda", "pypi", or "manual"
    pub install_kind: &'static str,
    /// Installed by AXIRO (can be removed from AXIRO).
    pub managed: bool,
}

pub fn scan() -> Vec<Found> {
    let c = Config::load();
    catalog::ALL.iter().map(|e| {
        let how = e.exe[0].1;
        Found {
            entry: *e,
            path: locate(e, &c).map(|p| p.0.display().to_string()),
            callable: how != How::Link && how != How::PyPkg,
            install_mb: install::size(e.id),
            install_kind: install::install_kind(e.id),
            managed: install::managed(e.id),
        }
    }).collect()
}

/// Installed algebraic solvers capable of solving this model, ordered by AXIRO ranking.
pub fn ranked(m: &Model) -> Vec<&'static Entry> {
    let c = Config::load();
    let need = m.needs();
    let mut v: Vec<&'static Entry> = catalog::ALL.iter()
        .filter(|e| e.exe[0].1 != How::Link && e.exe[0].1 != How::PyPkg)
        .filter(|e| able(e, &need))
        .filter(|e| locate(e, &c).is_some())
        .collect();
    v.sort_by(|a, b| b.score.cmp(&a.score));
    v
}

fn able(e: &Entry, need: &str) -> bool {
    need.chars().all(|c| e.can.contains(c) || c == 'G' && e.can.contains('N')) && !(e.id == "highs" && need.contains('I') && need.contains('Q'))
}

fn command(p: &Path) -> Command {
    #[allow(unused_mut)]
    let mut c = Command::new(p);
    #[cfg(windows)] { use std::os::windows::process::CommandExt; c.creation_flags(0x0800_0000); }
    install::environment(p, &mut c);
    c
}

struct Tmp(PathBuf);
impl Tmp { fn new() -> Result<Tmp, String> { static N: AtomicU64 = AtomicU64::new(0); let p = std::env::temp_dir().join(format!("axiro_{}_{}", std::process::id(), N.fetch_add(1, Ordering::Relaxed))); std::fs::create_dir_all(&p).map_err(|e| e.to_string())?; Ok(Tmp(p)) } }
impl Drop for Tmp { fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.0); } }

/// Run a subprocess with a wall-clock timeout, capturing stdout/stderr to a log file.
fn run(mut c: Command, dir: &Path, limit: f64) -> Result<(String, bool), String> {
    let log = dir.join("log.txt");
    let f = std::fs::File::create(&log).map_err(|e| e.to_string())?;
    let g = f.try_clone().map_err(|e| e.to_string())?;
    let mut ch = c.current_dir(dir).stdin(Stdio::null()).stdout(f).stderr(g).spawn().map_err(|e| format!("failed to launch solver process: {e}"))?;
    let t = Instant::now();
    let mut killed = false;
    loop {
        if ch.try_wait().map_err(|e| e.to_string())?.is_some() { break; }
        if t.elapsed().as_secs_f64() > limit + 10.0 { let _ = ch.kill(); let _ = ch.wait(); killed = true; break; }
        std::thread::sleep(Duration::from_millis(if t.elapsed().as_millis() < 200 { 2 } else { 20 }));
    }
    let b = std::fs::read(&log).unwrap_or_default();
    Ok((String::from_utf8_lossy(&b).into_owned(), killed))
}

/// Solve a model using external solver `id`. Errors explain how to install it if missing.
pub fn solve(id: &str, m: &Model, limit: f64) -> Result<Outcome, String> { solve_gap(id, m, limit, None) }

/// Seperti `solve`, dengan selisih relatif MILP yang diminta (dipakai HiGHS, SCIP, dan Gurobi).
pub fn solve_gap(id: &str, m: &Model, limit: f64, gap: Option<f64>) -> Result<Outcome, String> {
    let e = catalog::find(id).ok_or_else(|| format!("unknown solver '{id}'"))?;
    if e.exe[0].1 == How::Link {
        return Err(format!("{} cannot be called directly from AXIRO algebraic models: {}. Official site: {}", e.name, e.note, e.url));
    }
    if e.exe[0].1 == How::PyPkg {
        return Err(format!("{} is a Python optimization package (PyPI: {}). Install it from the Solvers panel to use it in your AXIRO Python environment, or use a direct algebraic solver like highs, scip, ipopt, or gurobi for model blocks.", e.name, e.pypi));
    }
    let need = m.needs();
    if !able(e, &need) {
        let miss: Vec<&str> = need.chars().filter(|c| !e.can.contains(*c) && !(*c == 'G' && e.can.contains('N'))).map(|c| match c { 'I' => "integer variables", 'Q' => "quadratic objective", 'C' => "quadratic/conic constraints", 'N' => "nonlinear functions", 'G' => "global nonconvex optimization", _ => "" }).collect();
        return Err(format!("{} does not support {}", e.name, if miss.is_empty() { "quadratic objective with integer variables".into() } else { miss.join(", ") }));
    }
    let (exe, how) = locate(e, &Config::load()).ok_or_else(|| format!("{} is not installed (license: {}). {} from {}, then try again. If already installed elsewhere, set its path in Solvers or AXIRO_SOLVER_DIR.", e.name, e.license, if install::size(e.id).is_some() { "Click Install in the Solvers panel, or download" } else { "Download" }, e.url))?;
    let limit = if limit.is_finite() && limit > 0.0 { limit } else { 3600.0 };
    solve_at(&exe, how, m, limit, gap).map_err(|x| format!("{}: {}", e.name, x)).map(|mut o| { if o.message.is_empty() { o.message = e.name.into(); } o })
}

fn status_text(t: &str) -> Option<Status> {
    let t = t.to_lowercase();
    let has = |s: &str| t.contains(s);
    if has("infeasible or unbounded") || has("unbounded or infeasible") { return Some(Status::Failed); }
    if has("infeasible") || has("no feasible solution") || has("no primal feasible") { return Some(Status::Infeasible); }
    if has("unbounded") || has("no dual feasible") { return Some(Status::Unbounded); }
    if has("time limit") || has("stopped on time") || has("time_limit") || has("node limit") { return Some(Status::Feasible); }
    if has("optimal") { return Some(Status::Optimal); }
    None
}

fn values(t: &str, n: usize, at: usize) -> Option<Vec<f64>> {
    let mut x = vec![0.0; n];
    let mut k = 0;
    for l in t.lines() {
        let w: Vec<&str> = l.split_whitespace().collect();
        let Some(i) = w.iter().position(|s| s.strip_prefix('x').is_some_and(|d| !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit()))) else { continue };
        let (Ok(j), Some(Ok(v))) = (w[i][1..].parse::<usize>(), w.get(i + at).map(|v| v.parse::<f64>())) else { continue };
        if j < n { x[j] = v; k += 1; }
    }
    (k > 0).then_some(x)
}

/// Angka pertama sesudah tulisan `key` yang terakhir di dalam log.
fn after(log: &str, key: &str) -> Option<f64> { log.rsplit(key).next().filter(|t| t.len() < log.len())?.split_whitespace().find(|w| *w != ":")?.trim_start_matches(':').parse().ok().filter(|v: &f64| v.is_finite() && v.abs() < 1e19) }

fn tail(t: &str) -> String { let v: Vec<&str> = t.lines().filter(|l| !l.trim().is_empty()).collect(); v[v.len().saturating_sub(4)..].join(" / ").chars().take(400).collect() }

fn solve_at(exe: &Path, how: How, m: &Model, limit: f64, gap: Option<f64>) -> Result<Outcome, String> {
    let d = Tmp::new()?;

    let wr = |n: &str, t: String| std::fs::write(d.0.join(n), t).map_err(|e| e.to_string());
    let rd = |n: &str| std::fs::read(d.0.join(n)).map(|b| String::from_utf8_lossy(&b).into_owned()).unwrap_or_default();
    let n = m.n();
    let secs = format!("{}", limit.ceil().max(1.0) as u64);
    let mut c = command(exe);
    let done = |st: Option<Status>, x: Option<Vec<f64>>, log: &str| -> Result<Outcome, String> {
        match (st, x) {
            (Some(s @ (Status::Infeasible | Status::Unbounded)), _) => Ok(Outcome { status: s, x: vec![], message: String::new(), bound: None }),
            (Some(s @ (Status::Optimal | Status::Feasible)), Some(x)) => Ok(Outcome { status: s, x, message: String::new(), bound: None }),
            (None, Some(x)) => Ok(Outcome { status: Status::Feasible, x, message: String::new(), bound: None }),
            _ => Err(format!("no solution produced. Last output: {}", tail(log))),
        }
    };
    let how = if m.has_nl() { How::Nl } else { how };
    match how {
        How::Nl => {
            let (t, ord) = m.nl();
            wr("m.nl", t)?;
            c.arg("m").arg("-AMPL");
            let stem = exe.file_stem().map(|s| s.to_string_lossy().to_lowercase()).unwrap_or_default();
            match stem.as_str() { "ipopt" => { c.arg(format!("max_wall_time={secs}")).args(["print_level=0", "constr_viol_tol=1e-8", "max_iter=5000"]); } "bonmin" => { c.arg(format!("bonmin.time_limit={secs}")); } "scip" => { wr("scip.set", format!("limits/time = {secs}\nlimits/gap = {:e}\n", gap.unwrap_or(0.0)))?; } "knitroampl" | "knitro" => { c.env("knitro_options", format!("maxtime_cpu={secs}")); } "baron" => { c.env("baron_options", format!("maxtime={secs}")); } "conopt" | "conopt4" => { c.env("conopt_options", format!("maxftime={secs}")); } s if s.ends_with("mp") || ["gurobiasl", "amplgurobi", "cplexasl", "xpress", "xpressasl", "coptampl"].contains(&s) => { c.arg(format!("timelim={secs}")); } _ => {} }
            let (log, _) = run(c, &d.0, limit)?;
            let s = rd("m.sol");
            if s.is_empty() { return Err(format!("did not write solution file. Last output: {}", tail(&log))); }
            let (code, x) = read_sol(&s, m.rows.len(), n)?;
            let st = match code { 0..=99 => Status::Optimal, 100..=199 => Status::Feasible, 200..=299 => Status::Infeasible, 300..=399 => Status::Unbounded, 400..=499 => Status::Feasible, _ => Status::Failed };
            let mut y = vec![0.0; n];
            let ok = x.len() == n;
            for (k, v) in x.into_iter().enumerate().take(n) { y[ord[k]] = v; }
            // Tanpa solusi pun batas bawah SCIP tetap berguna bagi pemanggil
            if stem == "scip" && !ok && matches!(st, Status::Feasible | Status::Failed) { return Ok(Outcome { status: Status::Failed, x: vec![], message: String::new(), bound: after(&log, "Dual Bound") }); }
            done(Some(st), ok.then_some(y), &s).map(|mut o| { if stem == "scip" { o.bound = after(&log, "Dual Bound"); } o })
        }
        How::Highs => { wr("m.lp", m.lp())?; if let Some(g) = gap { wr("o.txt", format!("mip_rel_gap = {g:e}\n"))?; c.args(["--options_file", "o.txt"]); } c.args(["--time_limit", &secs, "--solution_file", "s.txt", "m.lp"]); let (log, _) = run(c, &d.0, limit)?; let s = rd("s.txt"); let st = status_text(&s.lines().take(3).collect::<Vec<_>>().join(" ")).or(status_text(&log)); let pr = s.split("# Dual").next().unwrap_or(""); done(st, values(pr.split("# Columns").nth(1).unwrap_or(pr).split("# Rows").next().unwrap_or(""), n, 1), &log).map(|mut o| { o.bound = after(&log, "Dual bound"); o }) }
        How::Glpk => { wr("m.mps", m.mps())?; c.args(["--freemps", "m.mps", "--tmlim", &secs, "-w", "s.txt"]); let (log, _) = run(c, &d.0, limit)?; let s = rd("s.txt"); glpk(&s, n).map_or_else(|| done(status_text(&log), None, &log), |(st, x)| done(Some(st), Some(x), &log)) }
        How::Cbc => { wr("m.mps", coin(m))?; c.args(["m.mps", "sec", &secs, "printingOptions", "all", "solve", "solution", "s.txt"]); let (log, _) = run(c, &d.0, limit)?; let s = rd("s.txt"); let h = s.lines().next().unwrap_or(""); done(status_text(h), values(&s.lines().skip(1).map(|l| l.trim_start_matches([' ', '*'])).collect::<Vec<_>>().join("\n"), n, 1), &log) }
        How::Clp => { wr("m.mps", coin(m))?; c.args(["m.mps", "-seconds", &secs, "-printingOptions", "all", "-solve", "-solution", "s.txt"]); let (log, _) = run(c, &d.0, limit)?; let s = rd("s.txt"); let h = s.lines().next().unwrap_or(""); done(status_text(h).or(status_text(&log)), values(&s, n, 1), &log) }
        How::Symphony => { wr("m.mps", coin(m))?; c.args(["-t", &secs, "-F", "m.mps"]); let (log, _) = run(c, &d.0, limit)?; let st = if log.contains("Optimal Solution Found") { Some(Status::Optimal) } else { status_text(&log) }; let body = log.split("Column names and values").nth(1).unwrap_or(""); let x = values(body, n, 1).or_else(|| (st == Some(Status::Optimal)).then(|| vec![0.0; n])); done(st, x, &log) }
        How::LpSolve => { wr("m.mps", m.mps())?; c.args(["-fmps", "m.mps", "-S4", "-e", "1e-7", "-timeout", &secs]); let (log, _) = run(c, &d.0, limit)?; let st = status_text(&log.lines().filter(|l| l.contains("infeasible") || l.contains("unbounded") || l.contains("UNBOUNDED") || l.contains("INFEASIBLE") || l.contains("sub-optimal")).collect::<Vec<_>>().join(" ")).filter(|s| *s != Status::Optimal); let b = log.split("Actual values of the variables").nth(1).map(|t| t.split("Actual values of the constraints").next().unwrap_or("")); done(st.or(b.map(|_| Status::Optimal)), b.and_then(|b| values(b, n, 1)), &log) }
        How::Scip => { wr("m.lp", m.lp())?; c.args(["-c", "read m.lp", "-c", &format!("set limits time {secs}"), "-c", &gap.map_or("set display verblevel 4".into(), |g| format!("set limits gap {g:e}")), "-c", "optimize", "-c", "write solution s.txt", "-c", "quit"]); let (log, _) = run(c, &d.0, limit)?; let s = rd("s.txt"); let h = s.lines().next().unwrap_or(""); let st = status_text(h); let none = s.is_empty() || s.contains("no solution available"); done(st, if none { None } else { Some(values(&s, n, 1).unwrap_or(vec![0.0; n])) }, &log).map(|mut o| { o.bound = after(&log, "Dual Bound"); o }) }
        How::Gurobi => { wr("m.lp", m.lp())?; c.args([&format!("TimeLimit={secs}"), "ResultFile=s.sol"]); if !m.convex { c.arg("NonConvex=2"); } c.arg("m.lp"); let (log, _) = run(c, &d.0, limit)?; done(status_text(&log), values(&rd("s.sol"), n, 1), &log) }
        How::Cplex => { wr("m.lp", m.lp())?; c.args(["-c", "read m.lp", &format!("set timelimit {secs}"), "optimize", "write s.sol", "quit"]); let (log, _) = run(c, &d.0, limit)?; done(status_text(&log), xml(&rd("s.sol"), n), &log) }
        How::Copt => { wr("m.lp", m.lp())?; c.args(["-c", &format!("set TimeLimit {secs}; read m.lp; optimize; write s.sol; quit")]); let (log, _) = run(c, &d.0, limit)?; done(status_text(&log), values(&rd("s.sol"), n, 1), &log) }
        How::Xpress => { wr("m.lp", m.lp())?; wr("run.tcl", format!("setcontrol maxtime -{secs}\nreadprob m.lp\n{}\nwriteslxsol s\nquit\n", if m.has_int() { "mipoptimize" } else { "lpoptimize" }))?; c.arg("@run.tcl"); let (log, _) = run(c, &d.0, limit)?; done(status_text(&log), values(&rd("s.slx"), n, 1), &log) }
        How::Mosek => { wr("m.lp", m.lp())?; c.args(["-d", "MSK_DPAR_OPTIMIZER_MAX_TIME", &secs, "m.lp"]); let (log, _) = run(c, &d.0, limit)?; let s = [rd("m.int"), rd("m.bas"), rd("m.sol")].into_iter().find(|s| !s.is_empty()).unwrap_or_default(); let b = s.split("VARIABLES").nth(1).unwrap_or(""); done(status_text(&s).or(status_text(&log)), values(b, n, 2), &log) }
        How::CuOpt => { wr("m.mps", m.mps())?; c.args(["--time-limit", &secs, "--solution-file", "s.txt", "m.mps"]); let (log, _) = run(c, &d.0, limit)?; let s = rd("s.txt"); done(status_text(&s).or(status_text(&log)), values(&s, n, 1), &log) }
        How::CuPdlp => { wr("m.mps", m.mps())?; c.args(["--time_limit", &secs, "m.mps", "."]); let (log, _) = run(c, &d.0, limit)?; let x: Vec<f64> = rd("m_primal_solution.txt").split_whitespace().filter_map(|v| v.parse().ok()).collect(); done(status_text(&rd("m_summary.txt")).or(status_text(&log)), (x.len() == n).then_some(x), &log) }
        How::PyOsqp | How::PyScs => {
            wr("m.json", python_data(m)?)?; wr("run.py", if how == How::PyOsqp { PY_OSQP.into() } else { PY_SCS.to_string() })?;
            c.args(["-I", "run.py", &secs]); let (log, _) = run(c, &d.0, limit)?; let s = rd("s.txt"); let mut l = s.lines(); let st = status_text(l.next().unwrap_or("")); let x: Vec<f64> = l.filter_map(|v| v.trim().parse().ok()).collect(); done(st, (x.len() == n).then_some(x), &log)
        }
        How::PyPkg | How::Link => Err("cannot be invoked directly for algebraic models".into()),
    }
}

fn coin(m: &Model) -> String { m.mps().replacen("NAME AXIRO", "NAME AXIRO FREE", 1) }

fn read_sol(s: &str, m: usize, n: usize) -> Result<(i32, Vec<f64>), String> {
    let l: Vec<&str> = s.lines().collect();
    let i = l.iter().position(|v| v.trim() == "Options").ok_or("unrecognized .sol file")?;
    let k: usize = l.get(i + 1).and_then(|v| v.trim().parse().ok()).ok_or("corrupted .sol file")?;
    let mut q = i + 2 + k;
    let mut h = [0usize; 4];
    for _ in 0..2 { let ok = (0..4).all(|t| l.get(q + t).and_then(|v| v.trim().parse::<usize>().ok()).map(|v| h[t] = v).is_some()); if ok && h[0] == m && h[2] == n { break; } q += 1; }
    if h[0] != m || h[2] != n { return Err("dimensions in .sol file do not match".into()); }
    let st = q + 4 + h[1];
    let x = l.get(st..st + h[3]).unwrap_or(&[]).iter().filter_map(|v| v.trim().parse().ok()).collect();
    let code = l.iter().rev().find_map(|v| v.strip_prefix("objno ")).and_then(|v| v.split_whitespace().nth(1)).and_then(|v| v.parse().ok()).unwrap_or(500);
    Ok((code, x))
}

fn glpk(s: &str, n: usize) -> Option<(Status, Vec<f64>)> {
    let mut x = vec![0.0; n];
    let mut st = None;
    let mut mip = false;
    for l in s.lines() {
        let w: Vec<&str> = l.split_whitespace().collect();
        match w.first() {
            Some(&"s") => { mip = w.get(1) == Some(&"mip"); let k = w.get(4); let d = w.get(5); st = Some(match (mip, k.copied(), d.copied()) { (true, Some("o"), _) => Status::Optimal, (true, Some("f"), _) => Status::Feasible, (true, Some("n"), _) => Status::Infeasible, (false, Some("f"), Some("f")) => Status::Optimal, (false, Some("n" | "i"), _) => Status::Infeasible, (false, Some("f"), Some("n")) => Status::Unbounded, _ => Status::Failed }); }
            Some(&"j") => { let (Some(j), Some(v)) = (w.get(1).and_then(|v| v.parse::<usize>().ok()), w.get(if mip { 2 } else { 3 }).and_then(|v| v.parse().ok())) else { continue }; if j >= 1 && j <= n { x[j - 1] = v; } }
            _ => {}
        }
    }
    st.filter(|s| *s != Status::Failed).map(|s| (s, x))
}

fn xml(s: &str, n: usize) -> Option<Vec<f64>> {
    let at = |l: &str, k: &str| -> Option<String> { let i = l.find(&format!("{k}=\""))? + k.len() + 2; Some(l[i..].split('"').next()?.to_string()) };
    let mut x = vec![0.0; n];
    let mut k = 0;
    for l in s.lines().filter(|l| l.contains("<variable ")) { if let (Some(j), Some(v)) = (at(l, "name").and_then(|v| v.strip_prefix('x').and_then(|v| v.parse::<usize>().ok())), at(l, "value").and_then(|v| v.parse().ok())) { if j < n { x[j] = v; k += 1; } } }
    (k > 0).then_some(x)
}

fn python_data(m: &Model) -> Result<String, String> {
    let (mut a, mut l, mut u) = (vec![], vec![], vec![]);
    let lim = |v: f64| v.clamp(-1e30, 1e30);
    let mut soc = vec![];
    for r in &m.rows {
        if r.quad.is_empty() { for &(j, v) in &r.lin { a.push((l.len(), j, v)); } l.push(lim(r.lo)); u.push(lim(r.hi)); continue; }
        let mut g: Vec<(usize, f64)> = r.quad.iter().filter(|q| q.0 == q.1).map(|q| (q.0, q.2.max(0.0).sqrt())).collect();
        if g.is_empty() || r.hi >= 1e20 { return Err("this quadratic constraint form is not yet supported for conic solvers".into()); }
        let f = g[0].0;
        for q in g.iter_mut().skip(1) { let s: f64 = r.quad.iter().filter(|t| (t.0 == f && t.1 == q.0) || (t.1 == f && t.0 == q.0)).map(|t| t.2).sum(); if s < 0.0 { q.1 = -q.1; } }
        soc.push(serde_json::json!({ "g": g, "a": r.lin, "b": r.hi }));
    }
    for j in 0..m.n() { if m.lo[j] > -1e20 || m.hi[j] < 1e20 { a.push((l.len(), j, 1.0)); l.push(lim(m.lo[j])); u.push(lim(m.hi[j])); } }
    let mut q = vec![0.0; m.n()]; for &(j, v) in &m.obj.lin { q[j] += v; }
    Ok(serde_json::json!({ "n": m.n(), "P": m.obj.quad, "q": q, "A": a, "l": l, "u": u, "soc": soc }).to_string())
}

const PY_OSQP: &str = r#"import json, sys
import numpy as np, osqp
from scipy import sparse as sp
d = json.load(open("m.json")); n = d["n"]; m = len(d["l"])
P = sp.lil_matrix((n, n))
for i, j, v in d["P"]:
    if i == j: P[i, i] += 2 * v
    else: P[min(i, j), max(i, j)] += v
A = sp.csc_matrix(([t[2] for t in d["A"]], ([t[0] for t in d["A"]], [t[1] for t in d["A"]])), shape=(m, n))
s = osqp.OSQP()
s.setup(sp.csc_matrix(P), np.array(d["q"]), A, np.array(d["l"]), np.array(d["u"]), verbose=False, eps_abs=1e-8, eps_rel=1e-8, max_iter=200000)
r = s.solve(); st = str(r.info.status).lower()
st = "optimal" if st == "solved" else ("infeasible" if "primal infeasible" in st else "unbounded" if "dual infeasible" in st else st)
open("s.txt", "w").write(st + "\n" + "\n".join(repr(float(v)) for v in (r.x if r.x is not None else [])))
"#;

const PY_SCS: &str = r#"import json, sys
import numpy as np, scs
from scipy import sparse as sp
d = json.load(open("m.json")); n = d["n"]; R = [[] for _ in d["l"]]
for i, j, v in d["A"]: R[i].append((j, v))
eq, le = [], []
for r, l, u in zip(R, d["l"], d["u"]):
    if l == u: eq.append((r, u)); continue
    if u < 1e29: le.append((r, u))
    if l > -1e29: le.append(([(j, -v) for j, v in r], -l))
rows = eq + le; q = []
for c in d["soc"]:  # |(2 g'x, b - a'x - 1)| <= b - a'x + 1
    rows += [(c["a"], c["b"] + 1), ([(j, -2 * v) for j, v in c["g"]], 0.0), (c["a"], c["b"] - 1)]; q.append(3)
I = [i for i, r in enumerate(rows) for _ in r[0]]; J = [t[0] for r in rows for t in r[0]]; V = [t[1] for r in rows for t in r[0]]
A = sp.csc_matrix((V, (I, J)), shape=(len(rows), n)); P = sp.lil_matrix((n, n))
for i, j, v in d["P"]:
    if i == j: P[i, i] += 2 * v
    else: P[min(i, j), max(i, j)] += v
cone = {"z": len(eq), "l": len(le)}
if q: cone["q"] = q
r = scs.solve({"A": A, "b": np.array([t[1] for t in rows], float), "c": np.array(d["q"], float), "P": sp.csc_matrix(P)}, cone, verbose=False, eps_abs=1e-8, eps_rel=1e-8, max_iters=500000, time_limit_secs=float(sys.argv[1]))
st = r["info"]["status"].lower(); st = "optimal" if st == "solved" else st
open("s.txt", "w").write(st + "\n" + "\n".join(repr(float(v)) for v in r["x"]))
"#;

/// Verify a solver installation: runs a small LP test for algebraic solvers, or checks version for PyPI packages.
pub fn self_test(id: &str) -> Result<String, String> {
    let e = catalog::find(id).ok_or_else(|| format!("unknown solver '{id}'"))?;
    if e.exe[0].1 == How::PyPkg {
        let (py, _) = locate(e, &Config::load()).ok_or_else(|| format!("{} is not installed", e.name))?;
        let d = Tmp::new()?;
        let mut c = command(&py);
        c.args(["-c", &format!("import importlib.metadata as m; print(m.version('{}'))", e.pypi)]);
        let (out, killed) = run(c, &d.0, 20.0)?;
        let ver = out.trim();
        if !killed && !ver.is_empty() && !ver.contains("PackageNotFoundError") && !ver.contains("Traceback") {
            return Ok(format!("Ready (v{})", ver.lines().last().unwrap_or(ver)));
        }
        return Err(format!("package '{}' not found in Python environment", e.pypi));
    }
    let r = |l: Vec<(usize, f64)>, h: f64| model::Row { lin: l, lo: -1e30, hi: h, ..Default::default() };
    let m = Model { lo: vec![0.0; 2], hi: vec![1e30; 2], int: vec![false; 2], obj: r(vec![(0, -3.0), (1, -5.0)], 0.0), rows: vec![r(vec![(0, 1.0)], 4.0), r(vec![(1, 2.0)], 12.0), r(vec![(0, 3.0), (1, 2.0)], 18.0)], convex: true, ..Default::default() };
    let t = Instant::now();
    let o = solve(id, &m, 20.0)?;
    let v = o.x.first().map_or(0.0, |x| 3.0 * x + 5.0 * o.x[1]);
    if o.status == Status::Optimal && (v - 36.0).abs() < 1e-3 { Ok(format!("Working ({:.0} ms)", t.elapsed().as_secs_f64() * 1e3)) } else { Err(format!("verification answer mismatch: {v}")) }
}
