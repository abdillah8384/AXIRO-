//! Explorer: contoh bawaan, pohon folder, dan dialog buka berkas.

use serde::Serialize;
use std::cmp::Ordering;
use std::fs;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};

include!(concat!(env!("OUT_DIR"), "/examples.rs"));

#[derive(Serialize)]
pub struct ExampleFile { name: &'static str, content: &'static str }
#[derive(Serialize)]
pub struct ExampleDir { dir: String, label: String, files: Vec<ExampleFile> }

/// Urutan alami: deret angka dibandingkan sebagai bilangan, jadi 2 sebelum 11.
pub fn natural(a: &str, b: &str) -> Ordering {
    let (a, b): (Vec<char>, Vec<char>) = (a.to_lowercase().chars().collect(), b.to_lowercase().chars().collect());
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        if a[i].is_ascii_digit() && b[j].is_ascii_digit() {
            let run = |s: &[char], mut k: usize| { let st = k; while k < s.len() && s[k].is_ascii_digit() { k += 1; } let t: String = s[st..k].iter().collect(); (t.trim_start_matches('0').to_string(), k) };
            let ((x, p), (y, q)) = (run(&a, i), run(&b, j));
            let o = x.len().cmp(&y.len()).then_with(|| x.cmp(&y));
            if o != Ordering::Equal { return o; }
            (i, j) = (p, q);
        } else {
            if a[i] != b[j] { return a[i].cmp(&b[j]); }
            i += 1; j += 1;
        }
    }
    (a.len() - i).cmp(&(b.len() - j)).then_with(|| a.cmp(&b))
}
fn label(d: &str) -> String {
    match d { "01_scientific_cpu_gpu" => "Scientific & CPU/GPU", "02_oop_and_core" => "Core & OOP", "03_scientific_plots" => "Plots", "04_ai_ml_bilevel" => "AI & Optimization", "05_3d_simulations" => "3D Simulations", "06_kendali" => "Control", "07_sistem_tenaga" => "Power Systems", _ => return d.trim_start_matches(|c: char| c.is_ascii_digit() || c == '_').replace('_', " ") }.into()
}

#[derive(Serialize)]
pub struct SimFile { name: String, path: Option<String>, title: String, content: String }
#[derive(Serialize)]
pub struct SimFolder { dir: String, files: Vec<SimFile> }
/// Judul naskah: baris komentar pertama yang memuat huruf.
fn title(s: &str) -> String { s.lines().take(12).filter_map(|l| l.trim().strip_prefix("//")).map(|l| l.trim().trim_matches(|c| c == '=' || c == '-').trim()).find(|l| l.chars().any(char::is_alphabetic)).unwrap_or("").chars().take(120).collect() }
/// Naskah simulasi 3D di folder pilihan, di `simulations_3d` dekat program, atau yang tertanam.
#[tauri::command]
pub fn list_sim_folder(dir: Option<String>) -> Result<SimFolder, String> {
    let scan = |d: &Path| -> Result<Vec<SimFile>, String> {
        let mut v: Vec<SimFile> = fs::read_dir(d).map_err(|e| format!("Failed to read folder '{}': {}", d.display(), e))?.flatten().map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|e| e == "axr") && fs::metadata(p).is_ok_and(|m| m.is_file() && m.len() < 20_000_000))
            .filter_map(|p| { let c = fs::read_to_string(&p).ok()?; Some(SimFile { name: p.file_name()?.to_string_lossy().into(), title: title(&c), path: Some(p.display().to_string()), content: c }) }).collect();
        v.sort_by(|a, b| natural(&a.name, &b.name));
        Ok(v)
    };
    if let Some(d) = dir { return Ok(SimFolder { files: scan(Path::new(&d))?, dir: d }); }
    let exe = std::env::current_exe().ok().and_then(|p| p.parent().map(Path::to_path_buf));
    for d in exe.into_iter().chain(std::env::current_dir().ok()).map(|p| p.join("simulations_3d")) {
        if d.is_dir() { let files = scan(&d)?; if !files.is_empty() { return Ok(SimFolder { dir: d.display().to_string(), files }); } }
    }
    let mut files: Vec<SimFile> = EXAMPLES.iter().filter(|e| e.0 == "05_3d_simulations").map(|(_, n, c)| SimFile { name: n.to_string(), path: None, title: title(c), content: c.to_string() }).collect();
    files.sort_by(|a, b| natural(&a.name, &b.name));
    Ok(SimFolder { dir: "simulations_3d (built-in)".into(), files })
}

#[tauri::command]
pub fn list_examples() -> Vec<ExampleDir> {
    let mut o: Vec<ExampleDir> = vec![];
    for (d, f, c) in EXAMPLES {
        if o.last().map_or(true, |e| e.dir != *d) { o.push(ExampleDir { dir: d.to_string(), label: label(d), files: vec![] }); }
        o.last_mut().unwrap().files.push(ExampleFile { name: f, content: c });
    }
    o.sort_by(|a, b| natural(&a.dir, &b.dir));
    for e in &mut o { e.files.sort_by(|a, b| natural(a.name, b.name)); }
    o
}

#[derive(Serialize)]
pub struct Node { name: String, path: String, dir: bool, #[serde(skip_serializing_if = "Vec::is_empty")] children: Vec<Node>, #[serde(skip_serializing_if = "std::ops::Not::not")] more: bool }
#[derive(Serialize)]
pub struct Tree { root: Node, stamp: String, truncated: bool }

const SKIP: &[&str] = &["target", "node_modules", "__pycache__", "dist-windows"];
const MAX: usize = 5000;

/// Telusuri folder sampai kedalaman `depth`. Tautan simbolik tidak diikuti agar tidak berputar.
fn walk(p: &Path, depth: usize, left: &mut usize, h: &mut impl Hasher) -> Vec<Node> {
    let mut v = vec![];
    let Ok(rd) = fs::read_dir(p) else { return v };
    for e in rd.flatten() {
        let name = e.file_name().to_string_lossy().to_string();
        let Ok(t) = e.file_type() else { continue };
        if name.starts_with('.') || t.is_symlink() || (t.is_dir() && SKIP.contains(&name.as_str())) { continue; }
        if *left == 0 { break; }
        *left -= 1;
        v.push(Node { path: e.path().display().to_string(), name, dir: t.is_dir(), children: vec![], more: false });
    }
    v.sort_by(|a, b| b.dir.cmp(&a.dir).then_with(|| natural(&a.name, &b.name)));
    for n in &mut v { n.name.hash(h); n.dir.hash(h); if n.dir { if depth > 0 { n.children = walk(Path::new(&n.path), depth - 1, left, h); } else { n.more = true; } } }
    v
}
/// `stamp` berubah bila ada berkas atau folder yang ditambah, dihapus, atau diganti nama.
#[tauri::command]
pub async fn read_tree(path: String) -> Result<Tree, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let p = PathBuf::from(&path);
        if !p.is_dir() { return Err(format!("Folder '{}' tidak ditemukan", path)); }
        let mut h = std::collections::hash_map::DefaultHasher::new();
        let mut left = MAX;
        let children = walk(&p, 8, &mut left, &mut h);
        let name = p.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or(path.clone());
        Ok(Tree { root: Node { name, path, dir: true, children, more: false }, stamp: format!("{:x}", h.finish()), truncated: left == 0 })
    }).await.map_err(|e| e.to_string())?
}

#[derive(Serialize)]
pub struct FilePayload { pub path: String, pub name: String, pub content: String }
#[derive(Serialize, Default)]
pub struct Opened { files: Vec<FilePayload>, errors: Vec<String> }

fn load(p: &Path) -> Result<FilePayload, String> {
    let e = |m: String| format!("{}: {}", p.display(), m);
    let n = fs::metadata(p).map_err(|x| e(x.to_string()))?.len();
    if n > 20_000_000 { return Err(e("terlalu besar untuk editor (lebih dari 20 MB)".into())); }
    let content = String::from_utf8(fs::read(p).map_err(|x| e(x.to_string()))?).map_err(|_| e("bukan berkas teks".into()))?;
    Ok(FilePayload { path: p.display().to_string(), name: p.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default(), content })
}
#[tauri::command]
pub async fn read_text_file(path: String) -> Result<FilePayload, String> { tauri::async_runtime::spawn_blocking(move || load(Path::new(&path))).await.map_err(|e| e.to_string())? }

/// Dialog bawaan Windows dengan pilihan ganda: Ctrl+A, Ctrl+klik, Shift+klik.
#[tauri::command]
pub async fn open_files_dialog(dir: Option<String>) -> Result<Opened, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let mut d = rfd::FileDialog::new().set_title("Open Files").add_filter("AXIRO Script", &["axr", "ax"]).add_filter("All Files", &["*"]);
        if let Some(p) = dir.filter(|p| Path::new(p).is_dir()) { d = d.set_directory(p); }
        let mut v = d.pick_files().unwrap_or_default();
        v.sort_by(|a, b| natural(&a.display().to_string(), &b.display().to_string()));
        let mut o = Opened::default();
        // Satu berkas yang gagal tidak membatalkan yang lain
        for p in v { match load(&p) { Ok(f) => o.files.push(f), Err(e) => o.errors.push(e) } }
        o
    }).await.map_err(|e| e.to_string())
}
#[tauri::command]
pub async fn open_folder_dialog() -> Result<Option<String>, String> {
    tauri::async_runtime::spawn_blocking(|| rfd::FileDialog::new().set_title("Open Folder").pick_folder().map(|p| p.display().to_string())).await.map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn natural_order() {
        let mut v = vec!["11_b.axr", "2_c.axr", "01_a.axr", "20_d.axr", "x.axr", "3_a.axr"];
        v.sort_by(|a, b| natural(a, b));
        assert_eq!(v, ["01_a.axr", "2_c.axr", "3_a.axr", "11_b.axr", "20_d.axr", "x.axr"]);
    }
    #[test]
    fn examples_are_embedded_and_grouped() {
        let e = list_examples();
        assert_eq!(e.len(), 4);
        assert!(e.iter().all(|d| !d.files.is_empty()));
        assert_eq!(e[0].files[0].name, "01_cpu_ode_rk4.axr");
    }
    #[test]
    fn tree_lists_folders_first_and_stamp_changes() {
        let d = std::env::temp_dir().join(format!("axiro_tree_{}", std::process::id()));
        fs::create_dir_all(d.join("b")).unwrap();
        for f in ["10.axr", "2.axr", "b/x.axr"] { fs::write(d.join(f), "").unwrap(); }
        let go = || tauri::async_runtime::block_on(read_tree(d.display().to_string())).unwrap();
        let t = go();
        assert_eq!(t.root.children.iter().map(|n| n.name.as_str()).collect::<Vec<_>>(), ["b", "2.axr", "10.axr"]);
        fs::write(d.join("b/y.axr"), "").unwrap();
        assert_ne!(t.stamp, go().stamp);
        fs::remove_dir_all(&d).unwrap();
    }
}
