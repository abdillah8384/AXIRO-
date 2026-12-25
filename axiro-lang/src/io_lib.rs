//! AXIRO File I/O (CSV, Native Image PNG/JPG/BMP/WebP/TIFF) & Standard Utilities

use std::fs;
use std::path::Path;
use crate::bytecode::Value;
use crate::nd::Nd;
use crate::plugin::{AxiroLibrary, LibraryRegistry};
use crate::tensor::Tensor;

pub fn save_csv(path: &str, t: &Tensor) -> Result<(), String> {
    let mut out = String::new();
    for r in 0..t.rows {
        let mut row_strs = Vec::with_capacity(t.cols);
        for c in 0..t.cols {
            row_strs.push(format!("{:.8}", t.data[r * t.cols + c]));
        }
        out.push_str(&row_strs.join(","));
        out.push('\n');
    }
    fs::write(path, out).map_err(|e| format!("Gagal menyimpan CSV '{}': {}", path, e))
}

pub fn load_csv(path: &str) -> Result<Tensor, String> {
    let content = fs::read_to_string(path)
        .map_err(|e| format!("Gagal membaca CSV '{}': {}", path, e))?;
    let mut data = Vec::new();
    let mut rows = 0usize;
    let mut cols = 0usize;

    for line in content.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() { continue; }
        let nums: Result<Vec<f64>, _> = trimmed.split(',').map(|s| s.trim().parse::<f64>()).collect();
        let row = nums.map_err(|_| format!("Baris CSV tidak valid: '{}'", trimmed))?;
        if rows == 0 {
            cols = row.len();
        } else if row.len() != cols {
            return Err("Jumlah kolom CSV tidak konsisten".into());
        }
        data.extend(row);
        rows += 1;
    }
    if rows == 0 || cols == 0 {
        return Err("File CSV kosong".into());
    }
    Ok(Tensor::from_vec(rows, cols, data))
}

/// Load PNG/JPG/BMP/GIF/WebP/TIFF image into 3D RGB Nd [H, W, 3] in [0.0, 1.0].
pub fn load_image_rgb(path: &str, resize: Option<(u32, u32)>) -> Result<Value, String> {
    let mut img = image::open(path)
        .map_err(|e| format!("load_image: gagal membuka '{}': {}", path, e))?;
    if let Some((w, h)) = resize {
        img = img.resize_exact(w, h, image::imageops::FilterType::Triangle);
    }
    let rgb = img.to_rgb8();
    let (w, h) = rgb.dimensions();
    let raw = rgb.into_raw();
    let data: Vec<f64> = raw.into_iter().map(|b| (b as f64) / 255.0).collect();
    Ok(Nd { dims: vec![h as usize, w as usize, 3], data: data.into() }.value())
}

/// Load PNG/JPG/BMP/GIF/WebP/TIFF image into 2D grayscale Tensor [H, W] in [0.0, 1.0].
pub fn load_image_gray(path: &str, resize: Option<(u32, u32)>) -> Result<Tensor, String> {
    let mut img = image::open(path)
        .map_err(|e| format!("load_image_gray: gagal membuka '{}': {}", path, e))?;
    if let Some((w, h)) = resize {
        img = img.resize_exact(w, h, image::imageops::FilterType::Triangle);
    }
    let gray = img.to_luma8();
    let (w, h) = gray.dimensions();
    let raw = gray.into_raw();
    let data: Vec<f64> = raw.into_iter().map(|b| (b as f64) / 255.0).collect();
    Ok(Tensor::from_vec(h as usize, w as usize, data))
}

/// Save 2D [H, W] grayscale Tensor or 3D [H, W, 3] RGB Nd array (in [0, 1]) as PNG/JPG/BMP.
pub fn save_image_val(path: &str, val: &Value) -> Result<String, String> {
    let nd = Nd::of(val).ok_or_else(|| "save_image(path, img) butuh Tensor [H,W] atau Array [H,W,3]".to_string())?;
    let to_u8 = |v: f64| -> u8 { (v.clamp(0.0, 1.0) * 255.0).round() as u8 };
    match nd.dims.as_slice() {
        [h, w] => {
            let buf: Vec<u8> = nd.data.iter().map(|&v| to_u8(v)).collect();
            let img = image::GrayImage::from_raw(*w as u32, *h as u32, buf)
                .ok_or_else(|| "save_image: dimensi grayscale tidak cocok".to_string())?;
            img.save(path).map_err(|e| format!("save_image: gagal menyimpan '{}': {}", path, e))?;
            Ok(format!("Gambar tersimpan: {} ({}x{} gray)", path, h, w))
        }
        [h, w, 3] => {
            let buf: Vec<u8> = nd.data.iter().map(|&v| to_u8(v)).collect();
            let img = image::RgbImage::from_raw(*w as u32, *h as u32, buf)
                .ok_or_else(|| "save_image: dimensi RGB tidak cocok".to_string())?;
            img.save(path).map_err(|e| format!("save_image: gagal menyimpan '{}': {}", path, e))?;
            Ok(format!("Gambar tersimpan: {} ({}x{}x3 RGB)", path, h, w))
        }
        other => Err(format!("save_image: bentuk {:?} tidak didukung (pakai [H, W] atau [H, W, 3])", other)),
    }
}

/// List sorted file paths in a directory, optionally filtered by extension (e.g. ".png").
pub fn list_files_dir(dir: &str, ext_filter: Option<&str>) -> Result<Vec<Value>, String> {
    let entries = fs::read_dir(dir)
        .map_err(|e| format!("list_files: gagal membaca folder '{}': {}", dir, e))?;
    let ext_low = ext_filter.map(|s| s.to_ascii_lowercase());
    let mut paths: Vec<String> = Vec::new();
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_file() {
            if let Some(ref ext) = ext_low {
                let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
                if !name.ends_with(ext) { continue; }
            }
            if let Some(s) = Path::new(&p).to_str() {
                paths.push(s.replace('\\', "/"));
            }
        }
    }
    paths.sort();
    Ok(paths.into_iter().map(Value::Str).collect())
}

fn parse_resize(args: &[Value], name: &str) -> Result<Option<(u32, u32)>, String> {
    match args.len() {
        1 => Ok(None),
        3 => match (&args[1], &args[2]) {
            (Value::Scalar(w), Value::Scalar(h)) if *w >= 1.0 && *h >= 1.0 => Ok(Some((*w as u32, *h as u32))),
            _ => Err(format!("{}(path, width, height) butuh lebar & tinggi >= 1", name)),
        },
        _ => Err(format!("{}(path [, width, height]) butuh 1 atau 3 argumen", name)),
    }
}

pub struct StdIoLib;

impl AxiroLibrary for StdIoLib {
    fn name(&self) -> &'static str { "stdio" }
    fn register(&self, registry: &mut LibraryRegistry) {
        registry.register_fn("save_csv", |args| {
            if args.len() != 2 { return Err("save_csv(path, tensor) butuh 2 argumen".into()); }
            match (&args[0], &args[1]) {
                (Value::Str(p), Value::Tensor(t)) => {
                    save_csv(p, t)?;
                    Ok(Value::Str(format!("CSV tersimpan: {} ({}x{})", p, t.rows, t.cols)))
                }
                _ => Err("save_csv butuh (String path, Tensor)".into()),
            }
        });
        registry.register_fn("load_csv", |args| match args.first() {
            Some(Value::Str(p)) => Ok(Value::Tensor(load_csv(p)?)),
            _ => Err("load_csv(path) butuh String path".into()),
        });
        registry.register_fn("load_image", |args| {
            let resize = parse_resize(args, "load_image")?;
            match args.first() {
                Some(Value::Str(p)) => load_image_rgb(p, resize),
                _ => Err("load_image(path [, width, height]) butuh String path".into()),
            }
        });
        registry.register_fn("load_image_gray", |args| {
            let resize = parse_resize(args, "load_image_gray")?;
            match args.first() {
                Some(Value::Str(p)) => Ok(Value::Tensor(load_image_gray(p, resize)?)),
                _ => Err("load_image_gray(path [, width, height]) butuh String path".into()),
            }
        });
        registry.register_fn("save_image", |args| {
            if args.len() != 2 { return Err("save_image(path, img) butuh 2 argumen".into()); }
            match args.first() {
                Some(Value::Str(p)) => Ok(Value::Str(save_image_val(p, &args[1])?)),
                _ => Err("save_image(path, img) butuh String path".into()),
            }
        });
        registry.register_fn("list_files", |args| {
            if args.is_empty() || args.len() > 2 {
                return Err("list_files(dir [, ext]) butuh 1 atau 2 argumen".into());
            }
            let dir = match &args[0] {
                Value::Str(d) => d.as_str(),
                _ => return Err("list_files(dir [, ext]) butuh String folder".into()),
            };
            let ext = match args.get(1) {
                None => None,
                Some(Value::Str(e)) => Some(e.as_str()),
                _ => return Err("list_files: argumen ke-2 (ekstensi) harus String".into()),
            };
            Ok(Value::List(list_files_dir(dir, ext)?.into()))
        });
        registry.register_fn("sqrt", |args| match args.first() {
            Some(Value::Scalar(x)) => Ok(Value::Scalar(x.sqrt())),
            _ => Err("sqrt(x) butuh angka".into()),
        });
        registry.register_fn("sin", |args| match args.first() {
            Some(Value::Scalar(x)) => Ok(Value::Scalar(x.sin())),
            _ => Err("sin(x) butuh angka".into()),
        });
        registry.register_fn("cos", |args| match args.first() {
            Some(Value::Scalar(x)) => Ok(Value::Scalar(x.cos())),
            _ => Err("cos(x) butuh angka".into()),
        });
        registry.register_fn("abs", |args| match args.first() {
            Some(Value::Scalar(x)) => Ok(Value::Scalar(x.abs())),
            _ => Err("abs(x) butuh angka".into()),
        });
        registry.register_fn("exp", |args| match args.first() {
            Some(Value::Scalar(x)) => Ok(Value::Scalar(x.exp())),
            _ => Err("exp(x) butuh angka".into()),
        });
        registry.register_fn("log", |args| match args.first() {
            Some(Value::Scalar(x)) => Ok(Value::Scalar(x.ln())),
            _ => Err("log(x) butuh angka".into()),
        });
    }
}
