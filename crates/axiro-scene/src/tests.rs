use super::*;
fn scene(items: &str) -> Result<Spec, String> { Spec::parse(&format!(r#"{{"title":"Uji","items":[{items}]}}"#)) }
const BASIC: &str = r##"{"k":"ground","a":["lantai"],"o":{"size":6}},{"k":"box","a":["meja"],"o":{"size":[1,1,0.1],"at":[0,0,0.5],"color":"#eeeeee"}},{"k":"ball","a":["bola"],"o":{"r":0.15,"on":"meja","at":[0,0,0.2],"color":"red","trail":2}},{"k":"chart","a":["Jarak"],"o":{"y":"mm","series":["a"]}},{"k":"run","a":[1],"o":{}}"##;
fn count(px: &[u8], f: impl Fn(&[u8]) -> bool) -> usize { px.chunks_exact(4).filter(|p| f(p)).count() }
fn red(p: &[u8]) -> bool { p[0] as i32 > p[1] as i32 + 70 }
#[test]
fn draws_moves_and_follows_the_parent() {
    let s = Session::new(scene(BASIC).unwrap(), false);
    s.running(0.0).unwrap();
    let mid = |px: &[u8]| { let (mut x, mut n) = (0.0, 0.0); for (i, p) in px.chunks_exact(4).enumerate() { if red(p) { x += (i % 320) as f64; n += 1.0; } } x / n };
    let a = s.image(None, (55.0 - 90.0, 0.0, 1.0), (0.0, 0.0), false, 320, 240);
    assert!(count(&a, red) > 200);
    s.place("bola", &[0.4, 0.0, 0.2]).unwrap(); s.running(0.5).unwrap();
    let b = s.image(None, (55.0 - 90.0, 0.0, 1.0), (0.0, 0.0), false, 320, 240);
    assert!(mid(&b) > mid(&a) + 15.0, "{} {}", mid(&a), mid(&b));
    s.place("meja", &[-1.0, 0.0, 0.5]).unwrap(); s.running(0.8).unwrap();
    assert!(mid(&s.image(None, (55.0 - 90.0, 0.0, 1.0), (0.0, 0.0), false, 320, 240)) < mid(&b) - 15.0, "bola ikut meja");
    assert_eq!(s.image(Some(0.0), (-35.0, 0.0, 1.0), (0.0, 0.0), false, 320, 240), a, "riwayat tidak berubah");
    assert!(!s.running(1.0).unwrap() && s.done());
}
#[test]
fn shadow_falls_on_the_floor() {
    let f = |z: &str| { let s = Session::new(scene(&format!(r##"{{"k":"ground","a":["g"],"o":{{"size":8,"grid":8,"color":"white"}}}},{{"k":"box","a":["b"],"o":{{"size":[1,1,0.1],"at":[0,0,{z}],"color":"white"}}}},{{"k":"camera","a":[0,80,6],"o":{{"look":[0,0,0]}}}}"##)).unwrap(), false); count(&s.image(None, (0.0, 0.0, 1.0), (0.0, 0.0), false, 200, 200), |p| p[0] < 170) };
    assert!(f("1.0") > 300, "{}", f("1.0"));
}
#[test]
fn stop_pause_speed_and_open_end() {
    let s = Arc::new(Session::new(scene(r#"{"k":"ball","a":["b"],"o":{}}"#).unwrap(), true));
    let t0 = Instant::now(); let mut t = 0.0; while t < 0.3 { assert!(s.running(t).unwrap()); t += 0.01; }
    let e = t0.elapsed().as_secs_f64(); assert!((0.25..0.45).contains(&e), "waktu nyata: {e}");
    s.ctl.set_speed(10.0); let t0 = Instant::now(); while t < 2.3 { assert!(s.running(t).unwrap()); t += 0.01; } assert!(t0.elapsed().as_secs_f64() < 0.35);
    s.ctl.pause.store(true, Relaxed); let q = s.clone();
    std::thread::spawn(move || { std::thread::sleep(Duration::from_millis(150)); q.ctl.stop.store(true, Relaxed); });
    let t0 = Instant::now(); let mut more = s.running(t).unwrap(); if more { more = s.running(t + 0.01).unwrap(); }
    assert!(!more && t0.elapsed().as_millis() >= 140 && s.done());
}
#[test]
fn clear_errors() {
    let e = |i: &str| scene(i).err().unwrap();
    assert!(e(r#"{"k":"ball","a":["b"],"o":{"warna":"red"}}"#).contains("yang ada"));
    assert!(e(r#"{"k":"ball","a":["b"],"o":{"on":"x"}}"#).contains("di atasnya"));
    assert!(e(r#"{"k":"ball","a":["b"],"o":{"r":-1}}"#).contains("lebih dari 0"));
    let s = Session::new(scene(BASIC).unwrap(), false);
    assert!(s.place("bolaa", &[0.0; 3]).unwrap_err().contains("bola, lantai, meja"));
    assert!(s.place("bola", &[f64::NAN, 0.0, 0.0]).unwrap_err().contains("dt"));
}
#[test]
fn views_numbers_charts_and_gif() {
    let s = Session::new(scene(r#"{"k":"box","a":["alas"],"o":{"size":[1,1,0.1]}},{"k":"view","a":["A"],"o":{}},{"k":"ball","a":["b"],"o":{"r":0.2}},{"k":"view","a":["B"],"o":{}},{"k":"ball","a":["b"],"o":{"r":0.2}},{"k":"run","a":[1],"o":{}}"#).unwrap(), false);
    let mut t = 0.0;
    while s.running(t).unwrap() { s.place("A/b", &[t, 0.0, 0.3]).unwrap(); s.show("A/galat", Some(t * 10.0), "", "mm"); s.show("fase", None, "uji", ""); s.trace("Jarak/A", t * t, None).unwrap(); t += 0.01; }
    let j = s.info(None, &[], 0, 400, 200);
    assert_eq!((j["cells"].as_array().unwrap().len(), j["done"].as_bool().unwrap(), j["shows"][0][0].as_u64()), (2, true, Some(0)));
    assert_eq!(s.info(None, &[40], 0, 400, 200)["series"][0]["from"], 40);
    assert_eq!(s.figures().len(), 1); axiro_plot::build(&s.figures()[0]).unwrap();
    assert!(s.csv().lines().count() > 90);
    let g = s.gif((0.0, 0.0, 1.0), (0.0, 0.0), false, 360, 5.0, 1.0, |_| {}).unwrap(); assert!(g.starts_with(b"GIF89a") && g.len() > 5000);
}
#[test]
fn long_runs_stay_small() {
    let s = Session::new(scene(r#"{"k":"ball","a":["b"],"o":{}}"#).unwrap(), false); let mut t = 0.0;
    for _ in 0..120_000 { s.running(t).unwrap(); s.trace("x", t, None).unwrap(); t += 0.02; }
    let l = grab(&s.live); assert!(l.snaps.len() <= 18_000 && l.ser[0].d.len() <= 24_000 && l.ser[0].d[0].0 == 0.0 && l.ser[0].d.last().unwrap().0 > t - 1.0);
}

#[test]
#[ignore]
fn speed() {
    let s = Session::new(scene(BASIC).unwrap(), false); s.running(0.0).unwrap();
    for (w, h) in [(720, 400), (1100, 700)] { let t = Instant::now(); for _ in 0..20 { s.image(None, (0.0, 0.0, 1.0), (0.0, 0.0), false, w, h); } println!("image {w}x{h}: {:.1} ms", t.elapsed().as_secs_f64() * 50.0); }
    let t = Instant::now(); let (w, h, px) = s.poster(None, (0.0, 0.0, 1.0), (0.0, 0.0), false, 720).unwrap(); println!("poster: {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
    let t = Instant::now(); let _ = gif::Frame::from_rgb_speed(w as u16, h as u16, &px, 12); println!("gif: {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
}

/// Segitiga menghadap keluar dan arah permukaannya searah: syarat bayangan dan cahaya yang benar.
#[test]
fn new_shapes_are_closed_and_face_outward() {
    use crate::math::*;
    for m in [mesh::rounded([0.4, 0.2, 0.1], 0.03), mesh::capsule(0.1, 0.05, 0.4, 0.7), mesh::capsule(0.05, 0.1, 0.4, 1.0)] {
        let mut vol = 0.0; let mut area = [0.0f32; 3];
        for t in &m.t { let [a, b, c] = t.map(|k| m.v[k as usize]); let n = cross(sub(b, a), sub(c, a)); if len(n) < 1e-9 { continue; } assert!(dot(n, m.n[t[0] as usize]) > 0.0 && dot(n, a) > -1e-6); vol += dot(a, cross(b, c)) / 6.0; area = add(area, n); }
        assert!(len(area) < 1e-4 && vol > 0.0); 
    }
    let m = mesh::capsule(0.1, 0.1, 0.4, 1.0); let v: f32 = m.t.iter().map(|t| { let [a, b, c] = t.map(|k| m.v[k as usize]); dot(a, cross(b, c)) / 6.0 }).sum();
    let e = std::f32::consts::PI * 0.01 * (0.4 + 4.0 / 3.0 * 0.1); assert!((v / e - 1.0).abs() < 0.03, "{v} {e}");
}
#[test]
fn camera_follows_and_materials_are_checked() {
    let s = Session::new(scene(r##"{"k":"camera","a":[-60,20,4],"o":{"look":[0,0,0.5],"follow":"r"}},{"k":"box","a":["r"],"o":{"size":[0.5,0.5,0.5],"round":0.05,"color":"#cc0000","shine":0.4,"at":[0,0,0.5]}}"##).unwrap(), false);
    s.running(0.0).unwrap(); let a = s.image(None, (0.0, 0.0, 1.0), (0.0, 0.0), false, 200, 150);
    s.place("r", &[7.0, -3.0, 0.5]).unwrap(); s.running(0.5).unwrap(); let b = s.image(None, (0.0, 0.0, 1.0), (0.0, 0.0), false, 200, 150);
    let d = a.iter().zip(&b).filter(|(x, y)| x.abs_diff(**y) > 6).count(); assert!(count(&a, red) > 300 && d < 400, "{d}");
    assert!(scene(r#"{"k":"ball","a":["b"],"o":{"shine":3}}"#).err().unwrap().contains("0 dan 1"));
    assert!(scene(r#"{"k":"camera","a":[0,0,1],"o":{"follow":"x"}},{"k":"ball","a":["b"],"o":{}}"#).err().unwrap().contains("follow"));
}
