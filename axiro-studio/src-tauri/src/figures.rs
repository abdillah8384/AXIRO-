//! Gambar: model disimpan di sini, layar hanya mengirim suntingannya. Semua gambar dan ekspor dibuat `axiro-plot`.

use serde::Serialize;
use serde_json::{json, Map, Value as J};
use std::collections::{BTreeMap, HashMap};
use std::sync::Mutex;

struct Store { next: u64, base: BTreeMap<u64, J> }
static STORE: Mutex<Store> = Mutex::new(Store { next: 1, base: BTreeMap::new() });
fn store() -> std::sync::MutexGuard<'static, Store> { STORE.lock().unwrap_or_else(|e| e.into_inner()) }

#[derive(Serialize)]
pub struct Built { id: u64, model: J }

fn keep(f: axiro_plot::Figure) -> Result<Built, String> {
    let model = serde_json::to_value(&f).map_err(|e| e.to_string())?;
    let mut s = store();
    let id = s.next;
    s.next += 1;
    s.base.insert(id, model.clone());
    // Gambar lama dibuang agar memori tidak terus bertambah
    while s.base.len() > 400 { let k = *s.base.keys().next().unwrap(); s.base.remove(&k); }
    Ok(Built { id, model })
}
/// `panels.0.series.1.color` -> nilai. Jalur yang tidak ada lagi diabaikan.
fn set(m: &mut J, path: &str, v: &J) {
    let k: Vec<&str> = path.split('.').collect();
    let mut p = m;
    for q in &k[..k.len() - 1] { p = match p { J::Array(a) => match q.parse::<usize>().ok().and_then(|i| a.get_mut(i)) { Some(x) => x, None => return }, J::Object(o) => match o.get_mut(*q) { Some(x) => x, None => return }, _ => return }; }
    if let J::Object(o) = p { o.insert(k[k.len() - 1].to_string(), v.clone()); }
}
fn figure(id: u64, edits: &Map<String, J>) -> Result<axiro_plot::Figure, String> {
    let mut m = store().base.get(&id).cloned().ok_or("gambar ini sudah tidak tersimpan; jalankan ulang skripnya")?;
    for (k, v) in edits { set(&mut m, k, v); }
    serde_json::from_value(m).map_err(|e| format!("suntingan gambar tidak sah: {}", e))
}

#[tauri::command]
pub fn fig_build(raw: String) -> Result<Built, String> { keep(axiro_plot::build(&raw)?) }

/// Data `plot("nama", x, y)` menjadi gambar biasa.
#[tauri::command]
pub fn fig_from_series(series: BTreeMap<String, Vec<(f64, f64)>>, mode: String) -> Result<Built, String> {
    let k = match mode.as_str() { "scatter" => "points", "bar" => "bars", _ => "line" };
    let mut items = vec![json!({ "k": "size", "a": [160, 90], "o": {} })];
    for (n, p) in series { items.push(json!({ "k": k, "a": [p.iter().map(|v| v.0).collect::<Vec<_>>(), p.iter().map(|v| v.1).collect::<Vec<_>>()], "o": { "label": n } })); }
    keep(axiro_plot::build(&json!({ "title": "Live plot", "items": items }).to_string())?)
}

#[derive(Serialize)]
pub struct Screen { svg: String, w: f64, h: f64, hot: Vec<axiro_plot::Hot> }
#[tauri::command]
pub async fn fig_render(id: u64, edits: Map<String, J>, width: f64, uid: String) -> Result<Screen, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let f = figure(id, &edits)?;
        let uid: String = uid.chars().filter(|c| c.is_ascii_alphanumeric()).collect();
        let (svg, w, h, hot) = axiro_plot::screen(&f, width, &uid);
        Ok(Screen { svg, w, h, hot })
    }).await.map_err(|e| e.to_string())?
}
fn clean(n: &str) -> String { let s: String = n.chars().map(|c| if c.is_alphanumeric() || c == '-' { c } else { '_' }).take(60).collect(); if s.trim_matches('_').is_empty() { "figure".into() } else { s } }

#[tauri::command]
pub async fn fig_export(id: u64, edits: Map<String, J>, ext: String, dpi: f64) -> Result<Option<String>, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let f = figure(id, &edits)?;
        let b = axiro_plot::export(&f, &ext, dpi)?;
        let Some(mut p) = rfd::FileDialog::new().set_title("Export Figure").set_file_name(format!("{}.{}", clean(&f.title), ext)).add_filter(ext.to_uppercase(), &[ext.as_str()]).save_file() else { return Ok(None) };
        if p.extension().is_none() { p.set_extension(&ext); }
        std::fs::write(&p, b).map_err(|e| format!("Gagal menyimpan '{}': {}", p.display(), e))?;
        Ok(Some(p.display().to_string()))
    }).await.map_err(|e| e.to_string())?
}
#[derive(serde::Deserialize)]
pub struct Item { id: u64, edits: Map<String, J> }
/// Simpan semua gambar sekaligus ke satu folder: fig01_judul.pdf, fig02_judul.pdf, ...
#[tauri::command]
pub async fn fig_export_all(items: Vec<Item>, ext: String, dpi: f64) -> Result<Option<String>, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let Some(d) = rfd::FileDialog::new().set_title("Folder untuk semua gambar").pick_folder() else { return Ok(None) };
        let n = items.len();
        for (i, q) in items.into_iter().enumerate() {
            let f = figure(q.id, &q.edits)?;
            let p = d.join(format!("fig{:02}_{}.{}", i + 1, clean(&f.title), ext));
            std::fs::write(&p, axiro_plot::export(&f, &ext, dpi)?).map_err(|e| format!("Gagal menyimpan '{}': {}", p.display(), e))?;
        }
        Ok(Some(format!("{} gambar di {}", n, d.display())))
    }).await.map_err(|e| e.to_string())?
}
#[tauri::command]
pub fn fig_options() -> J { json!({ "sizes": axiro_plot::SIZES, "maps": axiro_plot::color::map_names() }) }

/// Gambar yang dilepas ke jendela sendiri: nama jendela -> (nomor gambar, suntingan).
static DETACHED: Mutex<Option<HashMap<String, (u64, Map<String, J>)>>> = Mutex::new(None);
#[tauri::command]
pub async fn detach_figure(app: tauri::AppHandle, label: String, title: String, id: u64, edits: Map<String, J>) -> Result<(), String> {
    if !label.starts_with("fig-") { return Err("nama jendela gambar harus diawali fig-".into()); }
    DETACHED.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashMap::new).insert(label.clone(), (id, edits));
    tauri::WebviewWindowBuilder::new(&app, &label, tauri::WebviewUrl::App("figure.html".into())).title(title).inner_size(1080.0, 720.0).min_inner_size(640.0, 420.0).build().map(|_| ()).map_err(|e| format!("Gagal membuka jendela gambar: {}", e))
}
#[tauri::command]
pub fn detached_figure(window: tauri::WebviewWindow) -> Option<J> {
    let (id, edits) = DETACHED.lock().unwrap_or_else(|e| e.into_inner()).as_mut()?.remove(window.label())?;
    let model = store().base.get(&id).cloned()?;
    Some(json!({ "id": id, "model": model, "edits": edits }))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn edits_change_only_known_paths() {
        let b = fig_build(r#"{"title":"a","items":[{"k":"line","a":[[0,1],[0,2]],"o":{}}]}"#.into()).unwrap();
        let mut e = Map::new();
        e.insert("title".into(), json!("Baru"));
        e.insert("panels.0.series.0.color".into(), json!("#ff0000"));
        e.insert("panels.0.x.min".into(), J::Null);
        e.insert("panels.7.title".into(), json!("tidak ada"));
        let f = figure(b.id, &e).unwrap();
        assert_eq!((f.title.as_str(), f.panels.len(), f.panels[0].series[0].color.as_deref()), ("Baru", 1, Some("#ff0000")));
        for x in ["svg", "pdf", "png"] { assert!(axiro_plot::export(&f, x, 100.0).unwrap().len() > 500); }
    }
}
