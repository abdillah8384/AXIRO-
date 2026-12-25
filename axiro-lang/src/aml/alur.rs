//! Alur kerja di sekitar model: banyak skenario dari satu model, dan hasil berlabel di berkas CSV.
//!
//! Struktur model ditulis sekali. Tiap skenario hanya mengganti data luar yang dipakai model; semua
//! himpunan, `param` turunan, dan pemeriksaan `check` dihitung ulang, lalu tiap skenario diselesaikan
//! mandiri pada benangnya sendiri.
//!
//! Gagasan memisahkan struktur model, data berlabel, dan instans skenario mengikuti alur CVXlab
//! (M. V. Rocco, SoftwareX 36, 103297, 2026); kode di sini ditulis sendiri dan tidak memakai kodenya.

use std::fmt::Write as _;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use super::{bind, report, solve_ext, Ext, Model, Record};
use crate::bytecode::Value;

type R<T> = Result<T, String>;

/// Model baru dengan sebagian data luar diganti.
pub fn with(m: &Model, change: &[(String, Value)]) -> R<Arc<Model>> {
    let mut v = (*m.raw).clone();
    for (n, x) in change {
        let i = m.tpl.captures.iter().position(|c| c == n).ok_or_else(|| format!("model {} tidak memakai data luar bernama '{}' (tersedia: {})", m.tpl.name, n, m.tpl.captures.join(", ")))?;
        v[i] = x.clone();
    }
    match bind(&m.tpl, v)? { Value::Model(m) => Ok(m), _ => unreachable!() }
}

fn pairs(l: &[Value], what: &str) -> R<Vec<(String, Value)>> {
    if l.len() % 2 != 0 { return Err(format!("{what}: tulis berpasangan, \"nama data\", nilai")); }
    l.chunks(2).map(|p| match p { [Value::Str(n), v] => Ok((n.clone(), v.clone())), _ => Err(format!("{what}: nama data harus teks")) }).collect()
}

/// scenarios(Model, [["nama", "Data", nilai, ...], ...] [, engine] [, batas_detik] [, gap])
pub fn scenarios(a: &[Value]) -> R<Value> {
    let help = "scenarios(Model, [[\"nama\", \"Data\", nilai, ...], ...] [, engine] [, batas_detik] [, gap])";
    let (Some(Value::Model(m)), Some(Value::List(l))) = (a.first(), a.get(1)) else { return Err(help.into()) };
    let (mut engine, mut limit, mut gap) = ("auto".to_string(), 60.0, None);
    let mut nums = 0;
    for v in &a[2..] { match v { Value::Str(s) => engine = s.clone(), Value::Scalar(x) if *x > 0.0 => { if nums == 0 { limit = *x } else { gap = Some(*x) } nums += 1; } _ => return Err(help.into()) } }
    let mut jobs = vec![];
    for row in l.iter() {
        let Value::List(r) = row else { return Err(help.into()) };
        let Some(Value::Str(n)) = r.first() else { return Err("scenarios: tiap baris diawali nama skenario".into()) };
        if jobs.iter().any(|j: &(String, Arc<Model>)| j.0 == *n) { return Err(format!("scenarios: nama '{n}' dipakai dua kali")); }
        let tag = |e| format!("skenario '{n}': {e}");
        jobs.push((n.clone(), with(m, &pairs(&r[1..], "data").map_err(tag)?).map_err(tag)?));
    }
    // Data semua skenario sudah lolos pemeriksaan sebelum ada yang diselesaikan
    let next = AtomicUsize::new(0);
    let out: Mutex<Vec<Option<R<Record>>>> = Mutex::new(jobs.iter().map(|_| None).collect());
    let k = std::thread::available_parallelism().map_or(1, |k| k.get()).min(jobs.len());
    std::thread::scope(|s| for _ in 0..k {
        s.spawn(|| loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            let Some((_, m)) = jobs.get(i) else { break };
            let r = solve_ext(m, &engine, limit, &mut Ext { gap, ..Default::default() });
            out.lock().unwrap()[i] = Some(r);
        });
    });
    let mut v = vec![];
    for ((n, _), r) in jobs.iter().zip(out.into_inner().unwrap()) {
        let mut r = r.ok_or("skenario tidak selesai")?.map_err(|e| format!("skenario '{n}': {e}"))?;
        r.fields.insert(0, ("scenario".into(), Value::Str(n.clone())));
        v.push(Value::Record(Arc::new(r)));
    }
    Ok(Value::List(v.into()))
}

fn cell(v: &Value) -> String {
    match v { Value::Scalar(x) => format!("{x}"), Value::Str(s) if s.contains([',', '"', '\n', '\r']) => format!("\"{}\"", s.replace('"', "\"\"")), Value::Str(s) => s.clone(), v => cell(&Value::Str(super::show(v))) }
}

/// save_results(hasil atau daftar hasil, "folder"): satu CSV per variabel, ditambah ringkasan.csv.
pub fn save(a: &[Value]) -> R<Value> {
    let help = "save_results(hasil solve() atau scenarios(), \"folder\")";
    let Some(Value::Str(dir)) = a.get(1) else { return Err(help.into()) };
    let list: Vec<Arc<Record>> = match a.first() { Some(Value::Record(r)) => vec![r.clone()], Some(Value::List(l)) => l.iter().map(|v| if let Value::Record(r) = v { Ok(r.clone()) } else { Err(help.to_string()) }).collect::<R<_>>()?, _ => return Err(help.into()) };
    let dir = Path::new(dir);
    let io = |e: std::io::Error| format!("save_results: {}: {e}", dir.display());
    std::fs::create_dir_all(dir).map_err(io)?;
    let of = |r: &Record, k: &str| r.fields.iter().find(|f| f.0 == k).map(|f| cell(&f.1)).unwrap_or_default();
    let head = ["scenario", "status", "obj", "bound", "gap", "viol", "engine", "nodes", "time_ms"];
    let mut t = head.join(",") + "\n";
    for r in &list { t += &(head.map(|k| of(r, k)).join(",") + "\n"); }
    std::fs::write(dir.join("ringkasan.csv"), t).map_err(io)?;
    // Urutan variabel menurut kemunculan pertama
    let mut names: Vec<(String, usize)> = vec![];
    for r in &list { if let Some(w) = &r.world { for (n, _) in &r.fields { if let Some(d) = w.doms.get(n) { if !names.iter().any(|x| x.0 == *n) { names.push((n.clone(), d.arity)); } } } } }
    for (n, k) in &names {
        let mut t = String::from("scenario");
        for i in 1..=*k { let _ = write!(t, ",indeks{i}"); }
        t += ",nilai\n";
        for r in &list {
            if !r.fields.iter().any(|f| f.0 == *n) { continue; } // skenario tanpa solusi
            let Value::List(rows) = report::table(r, n, true)? else { continue };
            let s = of(r, "scenario");
            for row in rows.iter() { if let Value::List(c) = row { t += &s; for v in c.iter() { t.push(','); t += &cell(v); } t.push('\n'); } }
        }
        std::fs::write(dir.join(format!("{n}.csv")), t).map_err(io)?;
    }
    Ok(Value::Str(format!("{} berkas di {}", names.len() + 1, dir.display())))
}
