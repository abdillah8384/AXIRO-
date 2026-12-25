//! Array N-dimensi: dibandingkan dengan perhitungan langsung pada larik datar.
use axiro::bytecode::{BytecodeCompiler, BytecodeVM};
fn run(c: &str) -> Result<Vec<String>, String> { let p = BytecodeCompiler::compile(c)?; let mut v = BytecodeVM::new(); v.run(&p)?; Ok(v.output_log) }
fn num(c: &str) -> f64 { let r = run(c).unwrap_or_else(|e| panic!("{e}\n{c}")); r.last().unwrap().trim().parse().unwrap_or_else(|_| panic!("bukan angka {r:?}\n{c}")) }

/// Bangun larik berukuran `d` dengan isi 0, 1, 2, ... (indeks terakhir paling cepat).
fn iota(d: &[usize]) -> String {
    let s = d.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(", ");
    let mut c = format!("let a = zeros({s})\n");
    let ix: Vec<String> = (0..d.len()).map(|k| format!("i{k}")).collect();
    for (k, n) in d.iter().enumerate() { c += &format!("for i{k} in 0..{n}\n"); }
    let mut e = String::from("0");
    for (k, n) in d.iter().enumerate() { e = format!("({e})*{n} + i{k}"); }
    c += &format!("a[{}] = {e}\n", ix.join(", "));
    for _ in d { c += "end\n"; }
    c
}
#[test]
fn slices_match_flat_arithmetic() {
    let mut seed = 77u64;
    let mut r = |n: usize| { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; (seed % n as u64) as usize };
    for _ in 0..60 {
        let d: Vec<usize> = (0..2 + r(4)).map(|_| 2 + r(3)).collect();
        let (mut sel, mut picks) = (vec![], vec![]);
        for &n in &d {
            match r(3) {
                0 => { let i = r(n); sel.push(i.to_string()); picks.push(vec![i]); }
                1 => { sel.push(":".into()); picks.push((0..n).collect::<Vec<_>>()); }
                _ => { let a = r(n - 1); sel.push(format!("{a}..{n}")); picks.push((a..n).collect()); }
            }
        }
        let mut want = 0.0; let mut idx = vec![0usize; d.len()];
        'l: loop {
            let f = idx.iter().zip(&picks).zip(&d).fold(0, |s, ((&i, p), &n)| s * n + p[i]);
            want += (f as f64).powi(2);
            for k in (0..d.len()).rev() { idx[k] += 1; if idx[k] < picks[k].len() { continue 'l; } idx[k] = 0; }
            break;
        }
        assert_eq!(num(&format!("{}let b = a[{}]\nprint(sum(b*b))", iota(&d), sel.join(", "))), want, "{d:?} {sel:?}");
    }
}
#[test]
fn growth_axes_and_seven_dimensions() {
    assert_eq!(num("let a = zeros(2, 2)\na[1, 1, 4] = 3\nprint(numel(a) + sum(a))"), 23.0);
    assert_eq!(num("let a = []\nfor i in 0..100\na[i] = i\nend\nprint(sum(a) + a[end])"), 5049.0);
    let c = iota(&[2, 2, 2, 2, 2, 2, 2]);
    assert_eq!(num(&format!("{c}print(ndims(a))")), 7.0);
    assert_eq!(num(&format!("{c}print(a[1,0,1,0,1,0,1])")), 85.0);
    assert_eq!(num(&format!("{c}print(sum(sum_axis(a, 3)))")), 127.0 * 64.0);
    assert_eq!(num(&format!("{c}a[:, 1, :, :, :, :, :] = 0\nprint(sum(a))")), (0..128).filter(|i| i & 32 == 0).sum::<i32>() as f64);
}
#[test]
fn wrong_use_is_an_error_not_a_crash() {
    for c in ["let a = zeros(2,3,4)\nprint(a[2,0,0])", "let a = zeros(2,3,4)\nprint(a[0,0,-1])", "let a = zeros(2,3,4) + zeros(2,3,5)", "let a = zeros(2,3)\nprint(a[0,0,1])",
              "let a = zeros(1000000, 1000000, 1000000, 1000000)", "let a = zeros(2,2)\na[0.5, 0] = 1", "let a = zeros(-1, 2)", "let a = zeros(2,3,4)\na[0, :, :] = zeros(9, 9)", "let a = zeros(2,2)\na[1e18, 0] = 1"] {
        assert!(run(c).is_err(), "harus galat: {c}");
    }
}
#[test]
fn infeasible_model_names_the_conflict() {
    let r = run("model P\n var x[2] >= 0\n min x[0]\n x[0] + x[1] <= 3\n x[0] >= 5\n x[1] <= 9\nend\nlet s = solve(P)\nprint(s)").unwrap().join("\n");
    assert!(r.contains("conflict") && !r.contains("<= 9"), "{r}");
}
/// Skrip yang rusak harus menghasilkan pesan galat, bukan menghentikan program.
#[test]
fn damaged_scripts_never_panic() {
    let mut seed = 5u64;
    let mut r = |n: usize| { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; (seed % n.max(1) as u64) as usize };
    let src: Vec<String> = ["02_oop_and_core/32_array_n_dimensi.axr", "04_ai_ml_bilevel/31_pilih_solver.axr", "03_scientific_plots/30_gambar_jurnal.axr"].iter().map(|f| std::fs::read_to_string(format!("examples/{f}")).unwrap()).collect();
    for k in 0..1500 {
        let s: Vec<char> = src[k % 3].chars().collect();
        let mut t = s.clone();
        for _ in 0..1 + r(3) {
            let i = r(t.len());
            match r(4) { 0 => { t.remove(i); } 1 => { let c = t[r(t.len())]; t.insert(i, c); } 2 => { let j = (i + r(30)).min(t.len()); t.drain(i..j); } _ => t.truncate(i.max(1)) }
        }
        let t: String = t.into_iter().collect();
        if let Err(e) = std::panic::catch_unwind(|| { let _ = BytecodeCompiler::compile(&t); }) { panic!("{:?}\n{t}", e.downcast_ref::<String>()); }
    }
}
#[test]
fn number_lists_are_column_vectors_in_arithmetic() {
    for (c, w) in [("a = [1, 2]\nprint(sum(a + a), sum(2 * a), sum(a - zeros(2, 1)))", "6 6 3"), ("print(shape([1, 2, 3] + 0), shape(transpose([1, 2, 3])))", "[[3.000000, 1.000000]] [[1.000000, 3.000000]]"), ("print(([1, 2; 3, 4] @ [1, 1])[1, 0])", "7")] {
        let p = axiro::bytecode::BytecodeCompiler::compile(c).unwrap(); let mut v = axiro::bytecode::BytecodeVM::new(); v.run(&p).unwrap_or_else(|e| panic!("{c}: {e}")); assert_eq!(v.output_log[0], w, "{c}");
    }
}
#[test]
fn stop_button_ends_every_kind_of_loop() {
    for c in ["i = 0\nwhile true\ni = i + 1\nend", "for i from 0 until 1000000000000\nx = i * 2\nend", "a = [1]\nwhile true\na = a + 1\nend", "i = 0\nwhile true\ni = i + len(\"a\")\nend", "func f(x)\nwhile true\nx = x + 1\nend\nend\nf(1)"] {
        let p = axiro::bytecode::BytecodeCompiler::compile(c).unwrap(); let mut v = axiro::bytecode::BytecodeVM::new();
        let s = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)); v.stop = Some(s.clone());
        std::thread::spawn(move || { std::thread::sleep(std::time::Duration::from_millis(60)); s.store(true, std::sync::atomic::Ordering::Relaxed); });
        assert!(v.run(&p).unwrap_err().contains("dihentikan"), "{c}");
    }
}
