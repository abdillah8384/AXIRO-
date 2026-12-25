//! Mesin gambar AXIRO. Satu tata letak menghasilkan SVG, PDF vektor, dan PNG yang identik.
//!
//! ```no_run
//! let raw = r#"{"title":"Uji","items":[{"k":"line","a":[[0,1,2],[0,1,4]],"o":{}}]}"#;
//! let f = axiro_plot::build(raw).unwrap();
//! std::fs::write("uji.pdf", axiro_plot::export(&f, "pdf", 600.0).unwrap()).unwrap();
//! ```

pub mod color;
pub mod layout;
pub mod model;
pub mod out;
pub mod scene;
pub mod text;

pub use layout::{layout, Hot};
pub use model::{build, Figure, SIZES};

/// `ext`: svg, pdf, atau png. `dpi` hanya berlaku untuk png.
pub fn export(f: &Figure, ext: &str, dpi: f64) -> Result<Vec<u8>, String> {
    let (s, _) = layout(f);
    match ext {
        "svg" => Ok(out::svg(&s, None, f.live_text, "a").into_bytes()),
        "pdf" => Ok(out::pdf(&s, &f.title)),
        "png" => { if !(30.0..=2400.0).contains(&dpi) { return Err("dpi harus antara 30 dan 2400".into()); } out::png(&s, dpi) }
        _ => Err(format!("format '{ext}' tidak didukung; pilih svg, pdf, atau png")),
    }
}
/// SVG selebar `px` untuk layar beserta letak tiap panel.
pub fn screen(f: &Figure, px: f64, uid: &str) -> (String, f64, f64, Vec<Hot>) { let (s, h) = layout(f); (out::svg(&s, Some(px), false, uid), s.w, s.h, h) }
