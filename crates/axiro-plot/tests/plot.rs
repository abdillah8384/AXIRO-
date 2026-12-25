//! Semua contoh gambar harus dapat dibuat pada setiap format, ukuran jurnal, dan resolusi.
use axiro_plot::{build, export};
const F: &str = r#"{"title":"T","panels":[{"title":"a","x":{"label":"$t$ (s)"},"y":{"label":"\\alpha_{ij}^2"},"s":[{"t":"line","x":[0,1,2],"y":[1,null,3],"label":"A"},{"t":"line","x":[0,1,2],"y":[2,2,2]}]}]}"#;
#[test]
fn formats_and_resolution() {
    let f = build(F).unwrap();
    let svg = String::from_utf8(export(&f, "svg", 600.0).unwrap()).unwrap();
    assert!(svg.starts_with("<svg") || svg.starts_with("<?xml"));
    assert!(!svg.contains("NaN") && !svg.contains("inf"));
    let pdf = export(&f, "pdf", 600.0).unwrap();
    assert!(pdf.starts_with(b"%PDF-1.") && pdf.windows(5).any(|w| w == b"%%EOF"));
    let (a, b) = (export(&f, "png", 300.0).unwrap(), export(&f, "png", 600.0).unwrap());
    let w = |p: &[u8]| u32::from_be_bytes(p[16..20].try_into().unwrap()) as f64;
    assert!(a.starts_with(b"\x89PNG") && (w(&b) / w(&a) - 2.0).abs() < 0.01, "{} {}", w(&a), w(&b));
    assert!(export(&f, "bmp", 300.0).is_err());
}
#[test]
fn empty_and_broken_input() {
    for j in ["", "{}", "[]", r#"{"title":"x","panels":[]}"#, r#"{"title":"x","panels":[{"s":[]}]}"#, r#"{"title":"x","panels":[{"s":[{"t":"line","x":[],"y":[]}]}]}"#, r#"{"title":"x","panels":[{"s":[{"t":"line","x":[1],"y":[1]}],"y":{"log":true}}]}"#] {
        if let Ok(f) = build(j) { export(&f, "svg", 600.0).unwrap(); export(&f, "png", 72.0).unwrap(); }
    }
}
