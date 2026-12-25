//! Fungsi nonlinear, LMI, satuan, titik awal, dan callback di blok `model`.
use axiro::bytecode::{BytecodeCompiler, BytecodeVM};
fn run(c: &str) -> Result<Vec<String>, String> { let p = BytecodeCompiler::compile(c)?; let mut v = BytecodeVM::new(); v.run(&p)?; Ok(v.output_log) }
fn last(c: &str) -> String { run(c).unwrap_or_else(|e| panic!("{e}\n{c}")).last().unwrap().trim().to_string() }
fn num(c: &str) -> f64 { let r = last(c); r.parse().unwrap_or_else(|_| panic!("bukan angka {r:?}\n{c}")) }
fn close(a: f64, b: f64) { assert!((a - b).abs() < 1e-5 * (1.0 + b.abs()), "{a} != {b}"); }
fn fails(c: &str, want: &[&str]) { let e = run(c).err().unwrap_or_else(|| panic!("seharusnya galat:\n{c}")); for w in want { assert!(e.contains(w), "{e:?} tidak memuat {w:?}"); } }


#[test]
fn hock_schittkowski_71_is_proven() {
    let c = "model C\n set I = 1..4\n var x[I] in 1..5\n min x[1]*x[4]*(x[1]+x[2]+x[3]) + x[3]\n p: x[1]*x[2]*x[3]*x[4] >= 25\n q: sum[i in I] x[i]^2 == 40\nend\ns = solve(C, \"auto\", 60)\n";
    assert!((num(&format!("{c}print(s.obj)")) - 17.0140173).abs() < 1e-3);
}

#[test]
fn nonlinear_functions_reach_the_known_optimum() {
    // min exp(x) - 2x = 2 - 2 ln 2
    close(num("model P\n var x in -5..5\n min exp(x) - 2*x\nend\ns = solve(P)\nprint(s.obj)"), 2.0 - 2.0 * 2f64.ln());
    // Banyak lembah: min sin(3x) + x^2/10
    let best = (0..200001).map(|k| { let x = -6.0 + 12.0 * k as f64 / 200000.0; (3.0 * x).sin() + x * x / 10.0 }).fold(f64::INFINITY, f64::min);
    assert!((num("model P\n var x in -6..6\n min sin(3*x) + x^2/10\nend\ns = solve(P)\nprint(s.obj)") - best).abs() < 1e-5);
}

#[test]
fn lmi_agrees_with_stability() {
    let c = |a: &str| last(&format!("A = {a}\nmodel L\n var P[2, 2] symmetric\n P >> 0\n A'@P + P@A << 0\nend\ns = solve(L)\nprint(s.status)"));
    assert_eq!(c("[0, 1; -2, -3]"), "optimal");
    assert_eq!(c("[0, 1; 2, 1]"), "infeasible");
    close(num("Q = [2, 1; 1, 3]\nmodel E\n var t\n min t\n t*eye(2) - Q >> 0\nend\ns = solve(E)\nprint(s.obj)"), (5.0 + 5f64.sqrt()) / 2.0);
}

#[test]
fn unit_mistakes_are_refused() {
    let c = |u: &str, k: &str| format!("model U\n param k = 0.001 unit \"(MW)/(kW)\"\n var p in 0..10 unit \"MW\"\n var q in 0..5000 unit \"{u}\"\n max p\n p <= {k}q\nend\ns = solve(U)\n");
    close(num(&format!("{}print(s.p)", c("kW", "k*"))), 5.0);
    fails(&c("kW", ""), &["0.001"]);
    fails(&c("MWh", ""), &["MW"]);
}

#[test]
fn callback_adds_rows_and_start_is_used() {
    let m = "func potong(s)\n if s.x[0] + s.x[1] > 1.5\n  return \"x[1] + x[2] <= 1\"\n end\n return 0\nend\nmodel G\n set I = 1..3\n var x[I] binary\n max 3*x[1] + 2*x[2] + x[3]\n x[1] + x[2] + x[3] <= 2\nend\n";
    close(num(&format!("{m}s = solve_with(G, potong)\nprint(s.obj)")), 4.0);
    close(num(&format!("{m}s = solve(G)\nw = solve(G, \"auto\", 10, s)\nprint(w.obj)")), 5.0);
}
