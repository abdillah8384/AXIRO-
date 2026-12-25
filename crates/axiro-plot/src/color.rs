//! Palet dan peta warna. Palet "paper" adalah Okabe-Ito (aman bagi buta warna).

pub type Rgb = [u8; 3];

pub fn hex(s: &str) -> Option<Rgb> {
    let s = s.trim().to_ascii_lowercase();
    let named = match s.as_str() {
        "red" => "#d62728", "blue" => "#1f4fd6", "green" => "#2ca02c", "black" => "#000000", "white" => "#ffffff", "gray" | "grey" => "#808080",
        "orange" => "#ff7f0e", "purple" => "#7e2f8e", "cyan" => "#17becf", "magenta" => "#cc33aa", "yellow" => "#edb120", "brown" => "#8c564b", o => o,
    };
    let h = named.strip_prefix('#')?;
    if !h.bytes().all(|c| c.is_ascii_hexdigit()) { return None; }
    let v = |a: &str| u8::from_str_radix(a, 16).ok();
    match h.len() {
        3 => { let c: Vec<u8> = h.chars().filter_map(|c| v(&format!("{c}{c}"))).collect(); Some([c[0], c[1], c[2]]) }
        6 => Some([v(&h[0..2])?, v(&h[2..4])?, v(&h[4..6])?]),
        _ => None,
    }
}
pub fn to_hex(c: Rgb) -> String { format!("#{:02x}{:02x}{:02x}", c[0], c[1], c[2]) }
const fn c(v: u32) -> Rgb { [(v >> 16) as u8, (v >> 8) as u8, v as u8] }

pub struct Look { pub name: &'static str, pub bg: Rgb, pub ax: Rgb, pub fg: Rgb, pub grid: Rgb, pub grid_on: bool, pub frame: &'static str, pub tick_in: bool, pub pal: &'static [Rgb] }
const OKABE: &[Rgb] = &[c(0x0072B2), c(0xD55E00), c(0x009E73), c(0xCC79A7), c(0xE69F00), c(0x56B4E9), c(0x000000)];
static LOOKS: [Look; 5] = [
    Look { name: "paper", bg: c(0xffffff), ax: c(0xffffff), fg: c(0), grid: c(0xd9d9d9), grid_on: false, frame: "box", tick_in: true, pal: OKABE },
    Look { name: "classic", bg: c(0xffffff), ax: c(0xffffff), fg: c(0x262626), grid: c(0xdfdfdf), grid_on: true, frame: "box", tick_in: true, pal: &[c(0x0072BD), c(0xD95319), c(0xEDB120), c(0x7E2F8E), c(0x77AC30), c(0x4DBEEE), c(0xA2142F)] },
    Look { name: "soft", bg: c(0xffffff), ax: c(0xeaeaf2), fg: c(0x262626), grid: c(0xffffff), grid_on: true, frame: "none", tick_in: false, pal: &[c(0x4C72B0), c(0xDD8452), c(0x55A868), c(0xC44E52), c(0x8172B3), c(0x937860), c(0xDA8BC3)] },
    Look { name: "dark", bg: c(0x0b1220), ax: c(0x0b1220), fg: c(0xe2e8f0), grid: c(0x24314a), grid_on: true, frame: "axes", tick_in: false, pal: &[c(0x22d3ee), c(0x10b981), c(0xf59e0b), c(0xa78bfa), c(0xf472b6), c(0x38bdf8), c(0xfb7185)] },
    Look { name: "gray", bg: c(0xffffff), ax: c(0xffffff), fg: c(0), grid: c(0xd9d9d9), grid_on: false, frame: "axes", tick_in: false, pal: &[c(0x000000), c(0x6e6e6e), c(0xa8a8a8), c(0x3c3c3c), c(0x8c8c8c), c(0xc4c4c4), c(0x555555)] },
];
pub fn look(n: &str) -> Option<&'static Look> { { let n = if n == "matlab" { "classic" } else { n }; LOOKS.iter().find(|l| l.name == n) } }
pub fn look_names() -> String { LOOKS.iter().map(|l| l.name).collect::<Vec<_>>().join(", ") }

const MAPS: &[(&str, &[Rgb])] = &[
    ("viridis", &[c(0x440154), c(0x482878), c(0x3e4989), c(0x31688e), c(0x26828e), c(0x1f9e89), c(0x35b779), c(0x6ece58), c(0xb5de2b), c(0xfde725)]),
    ("cividis", &[c(0x00204d), c(0x00336f), c(0x39486b), c(0x575d6d), c(0x707173), c(0x8a8779), c(0xa69d75), c(0xc4b56c), c(0xe4cf5b), c(0xffea46)]),
    ("plasma", &[c(0x0d0887), c(0x46039f), c(0x7201a8), c(0x9c179e), c(0xbd3786), c(0xd8576b), c(0xed7953), c(0xfb9f3a), c(0xfdca26), c(0xf0f921)]),
    ("inferno", &[c(0x000004), c(0x1b0c41), c(0x4a0c6b), c(0x781c6d), c(0xa52c60), c(0xcf4446), c(0xed6925), c(0xfb9b06), c(0xf7d13d), c(0xfcffa4)]),
    ("coolwarm", &[c(0x3b4cc0), c(0x6788ee), c(0x9abbff), c(0xc9d7f0), c(0xedd1c2), c(0xf7a889), c(0xe26952), c(0xb40426)]),
    ("gray", &[c(0x000000), c(0xffffff)]),
];
pub fn map_names() -> Vec<&'static str> { MAPS.iter().map(|m| m.0).collect() }
pub fn cmap(name: &str, t: f64) -> Rgb {
    let m = MAPS.iter().find(|m| m.0 == name).unwrap_or(&MAPS[0]).1;
    if !t.is_finite() { return c(0xcccccc); }
    let t = t.clamp(0.0, 1.0) * (m.len() - 1) as f64;
    let i = (t as usize).min(m.len() - 2);
    mix(m[i], m[i + 1], t - i as f64)
}
pub fn mix(a: Rgb, b: Rgb, f: f64) -> Rgb { let g = |k: usize| (a[k] as f64 + (b[k] as f64 - a[k] as f64) * f).round() as u8; [g(0), g(1), g(2)] }
pub fn luma(c: Rgb) -> f64 { (0.299 * c[0] as f64 + 0.587 * c[1] as f64 + 0.114 * c[2] as f64) / 255.0 }
