//! Sistem tenaga: angka buku teks dan perhitungan terpisah.
use axiro::bytecode::{BytecodeCompiler, BytecodeVM};
fn run(c: &str) -> Result<Vec<String>, String> { let p = BytecodeCompiler::compile(c)?; let mut v = BytecodeVM::new(); v.run(&p)?; Ok(v.output_log) }
fn last(c: &str) -> String { run(c).unwrap_or_else(|e| panic!("{e}\n{c}")).last().unwrap().trim().to_string() }
fn num(c: &str) -> f64 { let r = last(c); r.parse().unwrap_or_else(|_| panic!("bukan angka {r:?}\n{c}")) }
fn close(a: f64, b: f64) { assert!((a - b).abs() < 1e-5 * (1.0 + b.abs()), "{a} != {b}"); }
fn fails(c: &str, want: &[&str]) { let e = run(c).err().unwrap_or_else(|| panic!("seharusnya galat:\n{c}")); for w in want { assert!(e.contains(w), "{e:?} tidak memuat {w:?}"); } }

const WSCC: &str = r#"KA = 20
grid WSCC
    base 100, 60
    bus 1, "slack", v=1.04
    bus 2, "pv", p=1.63, v=1.025
    bus 3, "pv", p=0.85, v=1.025
    bus 4
    bus 5
    bus 6
    bus 7
    bus 8
    bus 9
    load 5, p=1.25, q=0.5
    load 6, p=0.9, q=0.3
    load 8, p=1, q=0.35
    line 4, 5, r=0.01, x=0.085, b=0.176
    line 4, 6, r=0.017, x=0.092, b=0.158
    line 5, 7, r=0.032, x=0.161, b=0.306
    line 6, 9, r=0.039, x=0.17, b=0.358
    line 7, 8, r=0.0085, x=0.072, b=0.149
    line 8, 9, r=0.0119, x=0.1008, b=0.209
    transformer 1, 4, x=0.0576
    transformer 2, 7, x=0.0625
    transformer 3, 9, x=0.0586
    machine 1, h=23.64, xd=0.146, xdp=0.0608, xq=0.0969, xqp=0.0969, td0=8.96, tq0=0.31
    machine 2, h=6.4, xd=0.8958, xdp=0.1198, xq=0.8645, xqp=0.1969, td0=6, tq0=0.535
    machine 3, h=3.01, xd=1.3125, xdp=0.1813, xq=1.2578, xqp=0.25, td0=5.89, tq0=0.6
    for k from 1 until 4
        exciter k, model="dc", ka=KA, ta=0.2, ke=1, te=0.314, kf=0.063, tf=0.35, a=0.0039, b=1.555
    end
end
"#;
const SMIB: &str = r#"grid Smib
    base 100, 60
    bus 1, "pv", p=0.8, v=1.05
    bus 2, "slack", v=1.0
    line 1, 2, x=0.4
    machine 1, model="classical", h=5, xdp=0.2
end
"#;
const KUNDUR: &str = r#"grid DuaArea
    base 900, 60
    bus 1, "pv", p=700/900, v=1.03
    bus 2, "pv", p=700/900, v=1.01
    bus 3, "slack", v=1.03, angle=-6.8
    bus 4, "pv", p=700/900, v=1.01
    bus 5
    bus 6
    bus 7, b=200/900
    bus 8
    bus 9, b=350/900
    bus 10
    bus 11
    load 7, p=967/900, q=100/900, i=1, zq=1
    load 9, p=1767/900, q=100/900, i=1, zq=1
    transformer 1, 5, x=0.15
    transformer 2, 6, x=0.15
    transformer 3, 11, x=0.15
    transformer 4, 10, x=0.15
    kl = 9
    line 5, 6, r=0.0001*25*kl, x=0.001*25*kl, b=0.00175*25/kl
    line 6, 7, r=0.0001*10*kl, x=0.001*10*kl, b=0.00175*10/kl
    line 7, 8, r=0.0001*110*kl, x=0.001*110*kl, b=0.00175*110/kl
    line 7, 8, r=0.0001*110*kl, x=0.001*110*kl, b=0.00175*110/kl
    line 8, 9, r=0.0001*110*kl, x=0.001*110*kl, b=0.00175*110/kl
    line 8, 9, r=0.0001*110*kl, x=0.001*110*kl, b=0.00175*110/kl
    line 9, 10, r=0.0001*10*kl, x=0.001*10*kl, b=0.00175*10/kl
    line 10, 11, r=0.0001*25*kl, x=0.001*25*kl, b=0.00175*25/kl
    H = [6.5, 6.5, 6.175, 6.175]
    for k from 0 until 4
        machine k + 1, h=H[k], ra=0.0025, xd=1.8, xq=1.7, xl=0.2, xdp=0.3, xqp=0.55, xdpp=0.25, xqpp=0.249, td0=8, tq0=0.4, td0pp=0.03, tq0pp=0.05
    end
end
"#;
const PANDUAN: &str = r#"grid Kecil
    base 100, 60
    bus 1, "slack", v=1.04
    bus 2, "pv", p=1.63, v=1.025, qmin=-1, qmax=1
    bus 3
    load 3, p=1.8, q=0.6, z=0.5          // z, i: bagian impedansi dan arus konstan saat simulasi
    line 1, 3, r=0.01, x=0.085, b=0.176
    line 2, 3, r=0.01, x=0.1, b=0.1
    machine 1, h=23.6, xdp=0.06          // model klasik
    machine 2, h=6.4, xd=0.9, xdp=0.12, xq=0.86, xqp=0.2, td0=6, tq0=0.54
    exciter 2, model="static", ka=100, min=-5, max=6
    stabilizer 2, k=10
    governor 2, r=0.05, max=2.5
    fault 3, at=1, clear=1.05
end
r = simulate_grid(Kecil, 5)
"#;

#[test]
fn nine_bus_flow_and_modes() {
    close(num(&format!("{WSCC}f = power_flow(WSCC)\nprint(f.pg[0])")), 0.7164102);
    // Sauer & Pai: -0.7209 +- j12.7486 dan -0.1908 +- j8.3672
    let m = |r: usize, c: usize| num(&format!("{WSCC}s = small_signal(WSCC)\nm = s.modes\nprint(m[{r}, {c}])"));
    for (r, re, im) in [(0, -0.7209, 12.7486), (2, -0.1908, 8.3672), (4, -5.4875, 7.9487)] { assert!((m(r, 0) - re).abs() < 0.002 && (m(r, 1).abs() - im).abs() < 0.005); }
}

#[test]
fn equal_area_time() {
    // Teori luas sama: 0.26421 s
    assert!((num(&format!("{SMIB}print(critical_time(Smib, 1))")) - 0.26421).abs() < 1e-3);
}

#[test]
fn detailed_critical_time_matches_scipy() {
    let z = WSCC.replace("q=0.5", "q=0.5, z=1").replace("q=0.3\n", "q=0.3, z=1\n").replace("q=0.35", "q=0.35, z=1");
    for (a, t) in [("7, [5, 7]", 0.08447), ("7", 0.18213), ("9, [6, 9]", 0.14111)] { assert!((num(&format!("{z}print(critical_time(WSCC, {a}))")) - t).abs() < 1.1e-3); }
    assert!((num(&format!("{WSCC}c = voltage_curve(WSCC)\nprint(c.max)")) - 1.65315).abs() < 1e-3);
}

#[test]
fn two_area_system() {
    let a = |i: usize| num(&format!("{KUNDUR}f = power_flow(DuaArea)\nprint(f.angle[{i}])"));
    for (i, t) in [(0, 20.2), (1, 10.5), (3, -17.0)] { assert!((a(i) - t).abs() < 0.1); }
}

#[test]
fn guide_example_runs_and_mistakes_are_named() {
    assert_eq!(last(&format!("{PANDUAN}print(r.stable)")), "1");
    fails(&WSCC.replace("line 4, 5", "line 4, 55"), &["55"]);
    fails(&WSCC.replace("xd=0.8958, ", ""), &["xd"]);
    fails(&WSCC.replace("p=1.25", "pp=1.25"), &["pp"]);
}
