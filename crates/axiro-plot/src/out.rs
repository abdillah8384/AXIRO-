//! Tiga keluaran dari satu daftar primitif: SVG, PDF, dan PNG.

use crate::color::{to_hex, Rgb};
use crate::scene::{Anchor, Prim, Scene, Seg};
use crate::text::Fonts;
use std::fmt::Write;

fn n(v: f64) -> String { let s = format!("{:.3}", v); let s = s.trim_end_matches('0').trim_end_matches('.'); if s == "-0" || s.is_empty() { "0".into() } else { s.into() } }
fn esc(s: &str) -> String { s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;") }
fn dstr(d: &[Seg]) -> String {
    let mut o = String::with_capacity(d.len() * 14);
    for s in d { let _ = match s { Seg::M(x, y) => write!(o, "M{} {}", n(*x), n(*y)), Seg::L(x, y) => write!(o, "L{} {}", n(*x), n(*y)), Seg::C(a, b, c, e, x, y) => write!(o, "C{} {} {} {} {} {}", n(*a), n(*b), n(*c), n(*e), n(*x), n(*y)), Seg::Z => write!(o, "Z") }; }
    o
}
/// Pola putus mengikuti tebal garis.
fn dashes(d: &[f64], w: f64) -> Vec<f64> { d.iter().map(|v| v * w.max(0.6)).collect() }
fn shift(a: Anchor, w: f64) -> f64 { match a { Anchor::Start => 0.0, Anchor::Middle => -w / 2.0, Anchor::End => -w } }
fn rotate(d: &mut [Seg], deg: f64, cx: f64, cy: f64) {
    if deg == 0.0 { return; }
    let (s, c) = deg.to_radians().sin_cos();
    let f = |x: &mut f64, y: &mut f64| { let (a, b) = (*x - cx, *y - cy); *x = cx + a * c - b * s; *y = cy + a * s + b * c; };
    for g in d { match g { Seg::M(x, y) | Seg::L(x, y) => f(x, y), Seg::C(a, b, c, e, x, y) => { f(a, b); f(c, e); f(x, y); } Seg::Z => {} } }
}
fn b64(b: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut o = String::with_capacity(b.len() * 4 / 3 + 4);
    for c in b.chunks(3) { let v = (c[0] as u32) << 16 | (*c.get(1).unwrap_or(&0) as u32) << 8 | *c.get(2).unwrap_or(&0) as u32; for k in 0..4 { o.push(if k <= c.len() { T[(v >> (18 - 6 * k)) as usize & 63] as char } else { '=' }); } }
    o
}
fn encode(w: u32, h: u32, data: &[u8], ct: png::ColorType, ppm: Option<u32>) -> Result<Vec<u8>, String> {
    let mut o = vec![];
    let mut e = png::Encoder::new(&mut o, w, h);
    e.set_color(ct); e.set_depth(png::BitDepth::Eight); e.set_compression(png::Compression::Fast);
    if let Some(p) = ppm { e.set_pixel_dims(Some(png::PixelDimensions { xppu: p, yppu: p, unit: png::Unit::Meter })); }
    let mut w = e.write_header().map_err(|e| e.to_string())?;
    w.write_image_data(data).map_err(|e| e.to_string())?;
    w.finish().map_err(|e| e.to_string())?;
    Ok(o)
}

/// `px`: lebar tampilan; kosong berarti ukuran cetak dalam mm. `live`: teks tetap berupa teks.
pub fn svg(s: &Scene, px: Option<f64>, live: bool, uid: &str) -> String {
    let f = Fonts::new(&s.font);
    let (mut o, mut defs, mut nc) = (String::new(), String::new(), 0);
    let idq = |id: &str| if id.is_empty() { String::new() } else { format!(" data-id=\"{}\"", esc(id)) };
    for q in &s.p {
        match q {
            Prim::Path { d, fill, stroke, alpha, id } => {
                if d.is_empty() { continue; }
                let _ = write!(o, "<path{} d=\"{}\" fill=\"{}\"", idq(id), dstr(d), fill.map(to_hex).unwrap_or("none".into()));
                if let Some(k) = stroke { let _ = write!(o, " stroke=\"{}\" stroke-width=\"{}\" stroke-linejoin=\"round\"", to_hex(k.c), n(k.w)); if !k.dash.is_empty() { let _ = write!(o, " stroke-dasharray=\"{}\"", dashes(&k.dash, k.w).iter().map(|v| n(*v)).collect::<Vec<_>>().join(" ")); } }
                if *alpha != 1.0 { let _ = write!(o, " opacity=\"{}\"", n(*alpha)); }
                o.push_str("/>");
            }
            Prim::Clip { x, y, w, h } => { nc += 1; let _ = write!(defs, "<clipPath id=\"{uid}c{nc}\"><rect x=\"{}\" y=\"{}\" width=\"{}\" height=\"{}\"/></clipPath>", n(*x), n(*y), n(*w), n(*h)); let _ = write!(o, "<g clip-path=\"url(#{uid}c{nc})\">"); }
            Prim::EndClip => o.push_str("</g>"),
            Prim::Image { x, y, w, h, nx, ny, px, id } => {
                // Perbesar tanpa interpolasi agar kotak heatmap tetap tajam di semua pembaca SVG
                let k = (600 / (*nx).max(*ny)).max(1);
                let mut b = Vec::with_capacity(nx * ny * k * k * 3);
                for r in 0..ny * k { for c in 0..nx * k { b.extend(px[r / k * nx + c / k]); } }
                let Ok(img) = encode((nx * k) as u32, (ny * k) as u32, &b, png::ColorType::Rgb, None) else { continue };
                let _ = write!(o, "<image{} x=\"{}\" y=\"{}\" width=\"{}\" height=\"{}\" preserveAspectRatio=\"none\" href=\"data:image/png;base64,{}\"/>", idq(id), n(*x), n(*y), n(*w), n(*h), b64(&img));
            }
            Prim::Text { x, y, s, size, c, a, rot, bold, id } => {
                let l = f.line(s, *size, *bold);
                let x0 = x + shift(*a, l.width);
                let tr = if *rot != 0.0 { format!(" transform=\"rotate({} {} {})\"", n(*rot), n(*x), n(*y)) } else { String::new() };
                if live {
                    let _ = write!(o, "<text{}{tr} xml:space=\"preserve\" fill=\"{}\"{}>", idq(id), to_hex(*c), if *bold { " font-weight=\"bold\"" } else { "" });
                    let mut k = 0;
                    while k < l.g.len() {
                        let g = &l.g[k];
                        let mut t = String::new();
                        let mut e = k;
                        while e < l.g.len() && l.g[e].y == g.y && l.g[e].style == g.style && l.g[e].size == g.size && (e == k || l.g[e].x >= l.g[e - 1].x) { t.push(l.g[e].c); e += 1; }
                        let _ = write!(o, "<tspan x=\"{}\" y=\"{}\" font-size=\"{}\"{}>{}</tspan>", n(x0 + g.x), n(y + g.y), n(g.size), if g.style == crate::text::Style::Italic { " font-style=\"italic\"" } else { "" }, esc(&t));
                        k = e;
                    }
                    o.push_str("</text>");
                    for &(p, q, h, w) in &l.bars { let _ = write!(o, "<path{tr} d=\"M{} {}H{}\" stroke=\"{}\" stroke-width=\"{}\"/>", n(x0 + p), n(y + h + w / 2.0), n(x0 + q), to_hex(*c), n(w)); }
                } else {
                    let _ = write!(o, "<path{}{tr} d=\"{}\" fill=\"{}\"/>", idq(id), dstr(&f.outline(&l, x0, *y)), to_hex(*c));
                }
            }
        }
    }
    let sz = match px { Some(p) => format!("width=\"{}\" height=\"{}\"", n(p), n(p * s.h / s.w)), None => format!("width=\"{}mm\" height=\"{}mm\"", n(s.w / 72.0 * 25.4), n(s.h / 72.0 * 25.4)) };
    format!("<svg xmlns=\"http://www.w3.org/2000/svg\" {sz} viewBox=\"0 0 {} {}\" font-family=\"{}\"><defs>{defs}</defs>{o}</svg>", n(s.w), n(s.h), esc(&f.css()))
}

pub fn pdf(s: &Scene, title: &str) -> Vec<u8> {
    let f = Fonts::new(&s.font);
    let h0 = s.h;
    let (mut o, mut gs, mut im) = (String::new(), Vec::<f64>::new(), Vec::<(usize, usize, Vec<u8>)>::new());
    let col = |c: Rgb, k: &str| format!("{} {} {} {k}\n", n(c[0] as f64 / 255.0), n(c[1] as f64 / 255.0), n(c[2] as f64 / 255.0));
    let path = |o: &mut String, d: &[Seg]| for g in d { let _ = match g { Seg::M(x, y) => writeln!(o, "{} {} m", n(*x), n(h0 - y)), Seg::L(x, y) => writeln!(o, "{} {} l", n(*x), n(h0 - y)), Seg::C(a, b, c, e, x, y) => writeln!(o, "{} {} {} {} {} {} c", n(*a), n(h0 - b), n(*c), n(h0 - e), n(*x), n(h0 - y)), Seg::Z => writeln!(o, "h") }; };
    for q in &s.p {
        match q {
            Prim::Path { d, fill, stroke, alpha, .. } => {
                if d.is_empty() { continue; }
                o.push_str("q\n");
                if *alpha != 1.0 { let k = gs.iter().position(|g| g == alpha).unwrap_or_else(|| { gs.push(*alpha); gs.len() - 1 }); let _ = writeln!(o, "/G{k} gs"); }
                if let Some(c) = fill { o.push_str(&col(*c, "rg")); }
                if let Some(k) = stroke { o.push_str(&col(k.c, "RG")); let _ = writeln!(o, "{} w 1 j", n(k.w)); if !k.dash.is_empty() { let _ = writeln!(o, "[{}] 0 d", dashes(&k.dash, k.w).iter().map(|v| n(*v)).collect::<Vec<_>>().join(" ")); } }
                path(&mut o, d);
                o.push_str(match (fill, stroke) { (Some(_), Some(_)) => "B\nQ\n", (Some(_), None) => "f\nQ\n", (None, Some(_)) => "S\nQ\n", _ => "n\nQ\n" });
            }
            Prim::Clip { x, y, w, h } => { let _ = writeln!(o, "q {} {} {} {} re W n", n(*x), n(h0 - y - h), n(*w), n(*h)); }
            Prim::EndClip => o.push_str("Q\n"),
            Prim::Image { x, y, w, h, nx, ny, px, .. } => { im.push((*nx, *ny, px.concat())); let _ = writeln!(o, "q {} 0 0 {} {} {} cm /I{} Do Q", n(*w), n(*h), n(*x), n(h0 - y - h), im.len() - 1); }
            Prim::Text { x, y, s, size, c, a, rot, bold, .. } => {
                let l = f.line(s, *size, *bold);
                let mut d = f.outline(&l, x + shift(*a, l.width), *y);
                rotate(&mut d, *rot, *x, *y);
                if d.is_empty() { continue; }
                o.push_str("q\n"); o.push_str(&col(*c, "rg")); path(&mut o, &d); o.push_str("f\nQ\n");
            }
        }
    }
    let z = |b: &[u8]| miniz_oxide::deflate::compress_to_vec_zlib(b, 6);
    let mut obj: Vec<Vec<u8>> = vec![b"<</Type/Catalog/Pages 2 0 R>>".to_vec(), b"<</Type/Pages/Kids[3 0 R]/Count 1>>".to_vec()];
    let gstr: String = gs.iter().enumerate().map(|(i, a)| format!("/G{i}<</ca {}/CA {}>>", n(*a), n(*a))).collect();
    let istr: String = (0..im.len()).map(|i| format!("/I{i} {} 0 R", 6 + i)).collect();
    obj.push(format!("<</Type/Page/Parent 2 0 R/MediaBox[0 0 {} {}]/Contents 4 0 R/Resources<</ExtGState<<{gstr}>>/XObject<<{istr}>>>>>>", n(s.w), n(s.h)).into_bytes());
    let stream = |head: String, b: Vec<u8>| { let mut v = format!("<<{head}/Filter/FlateDecode/Length {}>>\nstream\n", b.len()).into_bytes(); v.extend(b); v.extend(b"\nendstream"); v };
    obj.push(stream(String::new(), z(o.as_bytes())));
    let t: String = title.encode_utf16().map(|u| format!("{u:04X}")).collect();
    obj.push(format!("<</Producer(AXIRO Studio)/Title<FEFF{t}>>>").into_bytes());
    for (w, h, b) in im { obj.push(stream(format!("/Type/XObject/Subtype/Image/Width {w}/Height {h}/ColorSpace/DeviceRGB/BitsPerComponent 8"), z(&b))); }
    let mut b = b"%PDF-1.4\n%\xE2\xE3\xCF\xD3\n".to_vec();
    let mut off = vec![];
    for (i, k) in obj.iter().enumerate() { off.push(b.len()); b.extend(format!("{} 0 obj\n", i + 1).bytes()); b.extend(k); b.extend(b"\nendobj\n"); }
    let x = b.len();
    b.extend(format!("xref\n0 {}\n0000000000 65535 f \n", obj.len() + 1).bytes());
    for p in off { b.extend(format!("{p:010} 00000 n \n").bytes()); }
    b.extend(format!("trailer\n<</Size {}/Root 1 0 R/Info 5 0 R>>\nstartxref\n{x}\n%%EOF\n", obj.len() + 1).bytes());
    b
}

pub fn png(s: &Scene, dpi: f64) -> Result<Vec<u8>, String> { let (w, h, rgb) = pixels(s, dpi)?; encode(w, h, &rgb, png::ColorType::Rgb, Some((dpi / 0.0254).round() as u32)) }
pub fn encode_rgb(w: u32, h: u32, rgb: &[u8]) -> Result<Vec<u8>, String> { encode(w, h, rgb, png::ColorType::Rgb, None) }
/// Piksel RGB: (lebar, tinggi, isi)
pub fn pixels(s: &Scene, dpi: f64) -> Result<(u32, u32, Vec<u8>), String> {
    use tiny_skia as sk;
    let k = dpi / 72.0;
    let (w, h) = ((s.w * k).round().max(1.0), (s.h * k).round().max(1.0));
    if !(w * h <= 2e8) { return Err("gambar terlalu besar; kecilkan DPI atau ukuran".into()); }
    let mut pm = sk::Pixmap::new(w as u32, h as u32).ok_or("ukuran gambar tidak sah")?;
    let f = Fonts::new(&s.font);
    let tr = sk::Transform::from_scale(k as f32, k as f32);
    let mk = |d: &[Seg]| { let mut b = sk::PathBuilder::new(); for g in d { match g { Seg::M(x, y) => b.move_to(*x as f32, *y as f32), Seg::L(x, y) => b.line_to(*x as f32, *y as f32), Seg::C(a, c, e, g, x, y) => b.cubic_to(*a as f32, *c as f32, *e as f32, *g as f32, *x as f32, *y as f32), Seg::Z => b.close() } } b.finish() };
    let paint = |c: Rgb, a: f64| { let mut p = sk::Paint::default(); p.set_color_rgba8(c[0], c[1], c[2], (a * 255.0).round() as u8); p.anti_alias = true; p };
    let mut clip: Option<sk::Mask> = None;
    for q in &s.p {
        match q {
            Prim::Path { d, fill, stroke, alpha, .. } => {
                let Some(p) = mk(d) else { continue };
                if let Some(c) = fill { pm.fill_path(&p, &paint(*c, *alpha), sk::FillRule::Winding, tr, clip.as_ref()); }
                if let Some(t) = stroke {
                    let ds = dashes(&t.dash, t.w);
                    let st = sk::Stroke { width: t.w as f32, line_join: sk::LineJoin::Round, dash: if ds.is_empty() { None } else { sk::StrokeDash::new(ds.iter().map(|v| *v as f32).collect(), 0.0) }, ..Default::default() };
                    pm.stroke_path(&p, &paint(t.c, *alpha), &st, tr, clip.as_ref());
                }
            }
            Prim::Clip { x, y, w, h } => { let mut m = sk::Mask::new(pm.width(), pm.height()).ok_or("memori kurang")?; if let Some(p) = mk(&crate::scene::rect(*x, *y, *w, *h)) { m.fill_path(&p, sk::FillRule::Winding, true, tr); } clip = Some(m); }
            Prim::EndClip => clip = None,
            Prim::Image { x, y, w, h, nx, ny, px, .. } => {
                let mut b = Vec::with_capacity(nx * ny * 4);
                for p in px { b.extend([p[0], p[1], p[2], 255]); }
                let Some(sz) = sk::IntSize::from_wh(*nx as u32, *ny as u32) else { continue };
                let Some(img) = sk::Pixmap::from_vec(b, sz) else { continue };
                let t = sk::Transform::from_row((w * k / *nx as f64) as f32, 0.0, 0.0, (h * k / *ny as f64) as f32, (x * k) as f32, (y * k) as f32);
                pm.draw_pixmap(0, 0, img.as_ref(), &sk::PixmapPaint { quality: sk::FilterQuality::Nearest, ..Default::default() }, t, clip.as_ref());
            }
            Prim::Text { x, y, s, size, c, a, rot, bold, .. } => {
                let l = f.line(s, *size, *bold);
                let mut d = f.outline(&l, x + shift(*a, l.width), *y);
                rotate(&mut d, *rot, *x, *y);
                if let Some(p) = mk(&d) { pm.fill_path(&p, &paint(*c, 1.0), sk::FillRule::Winding, tr, None); }
            }
        }
    }
    // Latar selalu buram, jadi alfa dapat dibuang
    let rgb: Vec<u8> = pm.pixels().iter().flat_map(|p| [p.red(), p.green(), p.blue()]).collect();
    Ok((w as u32, h as u32, rgb))
}
