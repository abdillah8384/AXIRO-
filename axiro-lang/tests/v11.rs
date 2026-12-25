//! Sintaks dan mesin versi 1.1: hasil bentuk ringkas harus sama dengan bentuk panjang dan dengan mesin biasa.
use axiro::bytecode::{BytecodeCompiler, BytecodeVM};
fn go(c: &str, fast: bool) -> Result<Vec<String>, String> { let p = BytecodeCompiler::compile_with(c, fast)?; let mut v = BytecodeVM::new(); v.run(&p)?; Ok(v.output_log) }
fn run(c: &str) -> Vec<String> { go(c, true).unwrap_or_else(|e| panic!("{e}\n{c}")) }
/// Mesin cepat dan mesin biasa harus mencetak hal yang sama persis.
fn both(c: &str) -> Vec<String> { let a = go(c, true); assert_eq!(a, go(c, false), "{c}"); a.unwrap_or_else(|e| panic!("{e}\n{c}")) }
fn num(c: &str) -> f64 { run(c).last().unwrap().parse().unwrap() }
fn near(a: f64, b: f64, t: f64) { assert!((a - b).abs() <= t * (1.0 + b.abs()), "{a} vs {b}"); }

#[test]
fn index_forms_equal_loops() {
    assert_eq!(both("n = 40\nA[i < n, j < n] = sin(i) * j - i % 3\nB = zeros(n, n)\nfor i from 0 until n\n for j from 0 until n\n  B[i, j] = sin(i) * j - i % 3\n end\nend\nprint(sum(abs(A - B)), A[3, 7])")[0].split(' ').next().unwrap(), "0");
    assert_eq!(both("a = [1, 2, 3]\nprint(sum[i < 3] a[i]^2, 2 * sum[i < 3 | a[i] > 1] a[i] + 1, max[i < 3] (-a[i]), prod[1 <= i <= 5] i, -sum[i < 3] i)"), ["14 11 -1 120 -3"]);
    assert_eq!(both("n = 5\nT[i < n, j < n | j <= i] = 1\nprint(sum(T), sum[i < n, j < i] T[i, j])"), ["15 10"]);
    assert_eq!(both("n = 6\nA[i < n, j < n] = i + 2 * j\nC[i < n, j < n] = sum[k < n] A[i, k] * A[k, j]\nprint(sum(abs(C - A @ A)))"), ["0"]);
    // Indeks tidak bocor dan tidak menimpa variabel dengan nama yang sama
    assert_eq!(both("i = 7\nv[i < 3] = i\nprint(i, v[2])"), ["7 2"]);
    assert!(go("A[1 <= i < 3] = i", true).is_err());
}
#[test]
fn big_sums_do_not_depend_on_threads() {
    let c = "n = 300000\nprint(sum[1 <= i <= n] 1 / (i * i))\nx[i < n] = i / 7\nprint(sum(x * x), max(x - 1))";
    let a = run(c);
    let p = rayon_one(c);
    assert_eq!(a, p);
    near(a[0].parse().unwrap(), std::f64::consts::PI.powi(2) / 6.0, 1e-5);
}
fn rayon_one(c: &str) -> Vec<String> { rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap().install(|| run(c)) }
#[test]
fn loops_in_machine_code_match_the_vm() {
    for c in [
        "n = 90\nu = zeros(n, n)\nv = zeros(n, n)\nfor j from 0 until n\n u[0, j] = 100 + j\n v[0, j] = 100 + j\nend\nfor t from 0 until 30\n for i from 1 until n - 1\n  for j from 1 until n - 1\n   v[i, j] = 0.25 * (u[i - 1, j] + u[i + 1, j] + u[i, j - 1] + u[i, j + 1])\n  end\n end\n for i from 1 until n - 1\n  for j from 1 until n - 1\n   u[i, j] = 0.25 * (v[i - 1, j] + v[i + 1, j] + v[i, j - 1] + v[i, j + 1])\n  end\n end\nend\nprint(sum(u), u[5, 7], i, j, t)",
        // nilai dibawa antarputaran, syarat, dan variabel yang hanya kadang diisi
        "s = 0\nlast_hit = -1\nx = zeros(500, 1)\nfor i from 0 until 500\n x[i] = (i * 37) % 101\nend\nfor r from 0 until 200\n for i from 1 until 500\n  if x[i] > x[i - 1] & x[i] % 2 == 0\n   s = s + x[i] / (1 + i)\n   last_hit = i\n  end\n end\nend\nprint(s, last_hit)",
        // penulisan ke array yang juga dibaca pada baris lain: tidak boleh dibagi
        "n = 120\nA = ones(n, n)\nfor k from 0 until 40\n for i from 1 until n\n  for j from 0 until n\n   A[i, j] = A[i - 1, j] * 0.5 + A[i, j] * 0.5 + j\n  end\n end\nend\nprint(sum(A), A[n - 1, 3])",
        "n = 5000\na = zeros(n, 1)\nb = zeros(n, 1)\nc = 0\nfor i from 0 until n\n a[i] = sqrt(i) - floor(i / 3)\n b[i] = min(a[i], 5) + (i >= 100) * 2\n c = max(c, b[i])\nend\nfor i from 1 until n\n a[i] = a[i - 1] + b[i]\nend\nprint(sum(a), c, a[n - 1])",
        // indeks lewat array lain
        "n = 6000\np = zeros(n, 1)\nx = zeros(n, 1)\ny = zeros(n, 1)\nfor i from 0 until n\n p[i] = (i * 7) % n\n x[i] = i * i\nend\nfor i from 0 until n\n y[i] = x[p[i]] * 2 - p[i]\nend\nprint(sum(y), y[17])",
        "k = 0\nw = 1\nwhile w < 1e200\n w = w * 1.0001\n k += 1\nend\nprint(k, w)",
        "n = 64\nx = zeros(n, n)\ny = zeros(n, n)\nfor r from 0 until 3\n for i from 0 until n\n  t = i * 2\n  for j from 0 until n\n   x[i, j] = t + j + r\n   y[j, i] = x[i, j] - 1\n  end\n end\nend\nprint(sum(x), sum(y), t, y[5, 6])",
    ] { both(c); }
}
#[test]
fn errors_inside_fast_loops_keep_their_line() {
    let c = "x = ones(9000, 1)\ns = 0\nfor i from 0 until 9001\n s = s + x[i]\nend";
    let (a, b) = (go(c, true).unwrap_err(), go(c, false).unwrap_err());
    assert_eq!(a, b); assert!(a.contains("Baris 4"), "{a}");
    // Array yang membesar di tengah perulangan
    both("x = zeros(1, 1)\nfor i from 0 until 8000\n x[i] = i\nend\nprint(len(x), sum(x))");
}
#[test]
fn sharing_never_changes_meaning() {
    assert_eq!(both("a = ones(3, 1)\nb = a\nb[0] = 9\nfunc f(v)\n v[1] = 5\n return v\nend\nc = f(a)\nprint(a, b, c)\nl = [1, 2]\nm = l\nm[0] = 7\nprint(l, m)"), ["[1.000000, 1.000000, 1.000000] [9.000000, 1.000000, 1.000000] [1.000000, 5.000000, 1.000000]", "[1, 2] [7, 2]"]);
    assert_eq!(both("a = ones(4, 1)\nb = a\na = a * 2 + 1\nprint(a[0], b[0])\nP, Q = zeros(2, 2)\nP[0, 0] = 1\nprint(P[0, 0], Q[0, 0])"), ["3 1", "1 0"]);
    assert_eq!(both("a, b = 1, 2\na, b = b, a + b\nprint(a, b)"), ["2 3"]);
    assert_eq!(both("x = ones(2000, 1)\nfor k from 0 until 3\n if k == 1\n  y = x\n end\n x = x * 2 + k\nend\nprint(x[0], y[0])"), ["12 2"]);
}
#[test]
fn formulas() {
    assert_eq!(both("f(x) = x^2 + 1\ng(x, a) = a * f(x + 1)\nprint(f(3), g(1, 2), f(f(1)))"), ["10 10 5"]);
    assert_eq!(run("f(x) = x^3\nprint(diff(f, \"x\"))\nprint(fmt(integrate(f, \"x\", 0, 2), 6))"), ["3*x^2", "4.000000"]);
    near(num("f(t, y) = -2 * y\ns = solve_ode([f], [\"y\"], [1], 0, 1, 11)\nprint(s.y_end[0])"), (-2f64).exp(), 1e-6);
    assert!(go("f(x) = f(x - 1)\nprint(f(2))", true).unwrap_err().contains("memanggil dirinya"));
    near(num("f(x) = 1 / (1 + x^2)\nn = 100000\nh = 1 / n\nprint(4 * h * sum[i < n] f((i + 0.5) * h))"), std::f64::consts::PI, 1e-9);
}
#[test]
fn tables() {
    assert_eq!(run("table unit\n nama Pmax b\n G1 100 1.5\n \"G 2\", 80, 2\nend\nprint(unit, nama[1], sum(Pmax), b[0])"), ["2 G 2 180 1.5"]);
    assert!(go("table u\n a b\n 1 2 3\nend", true).unwrap_err().contains("kolom"));
}
#[test]
fn indexed_models_equal_matrix_models() {
    let a = "table unit\n Pmin Pmax b ramp\n 50 200 12.5 60\n 30 150 14 50\n 20 100 18 80\nend\nD = [180, 260, 330, 240]\njam = len(D)\n";
    let m = format!("{a}model U\n var P[unit, jam] in 0..Pmax[unit], u[unit, jam] binary\n min sum[unit, jam] (b[unit] P[unit, jam] + 100 u[unit, jam])\n imbang[jam]: sum[unit] P[unit, jam] = D[jam]\n batas: Pmin[unit] u[unit, jam] ≤ P[unit, jam] ≤ Pmax[unit] u[unit, jam]\n naik: P[unit, jam] - P[unit, jam-1] ≤ ramp[unit] for jam ≥ 1\nend\ns = solve(U)\nprint(s.status)\nprint(s.obj)");
    let o = run(&m); assert_eq!(o[0], "optimal"); near(o[1].parse().unwrap(), 13845.0, 1e-6);
    // Program kuadratik dengan jawaban tertutup: min sum (x_i - i)^2, sum x = 0  ->  x_i = i - rata
    near(num("n = 5\nmodel Q\n i in n\n var x[i] free\n min sum[i] (x[i] - i)^2\n sum[i] x[i] = 0\nend\ns = solve(Q)\nprint(s.x[4])"), 2.0, 1e-5);
    // Tiga dimensi, data tiga dimensi, dan syarat ganda
    near(num("c = zeros(2, 2, 3)\nc[1, 0, 2] = 5\nmodel T\n i, j in 2\n t in 3\n var x[i, j, t] in 0..3\n max sum[i, j, t] c[i, j, t] x[i, j, t]\n x[i, j, t] ≤ 2 for i != j, t ≥ 1\nend\ns = solve(T)\nprint(s.x[1, 0, 2])"), 2.0, 1e-9);
    // Bentuk lama tidak berubah: n pada ruas kanan tetap ukuran
    near(num("n = 3\nmodel L\n var x[n] in 0..9\n max sum(x)\n sum(x) <= n\nend\nprint(solve(L).obj)"), 3.0, 1e-9);
    for (m, w) in [("x[i] - x[i-1] <= 1", "for i >= 1"), ("y = x[i]", "y[i]"), ("x[i] <= 1 for q >= 1", "q")] { let e = go(&format!("n = 3\nmodel M\n i in n\n var x[i] >= 0\n min sum[i] x[i]\n {m}\nend\ns = solve(M)"), true).unwrap_err(); assert!(e.contains(w), "{e}"); }
    assert!(go("n = 3\nmodel M\n var x[n] >= 0\n min x[n]\nend", true).unwrap_err().contains("sum[n]"));
}
#[test]
fn control() {
    near(num("K = place([0, 1; -2, -3], [0; 1], [-5, -6])\nprint(K[0])"), 28.0, 1e-9);
    near(num("K = place([0, 1; 0, 0], [0; 1], [-1, 2; -1, -2])\nprint(K[0])"), 5.0, 1e-9);
    // Riccati skalar: p = p a^2 r / (r + p) + q dengan a = q = r = 1 -> rasio emas
    near(num("r = dlqr([1.0; ], [1.0; ], [1.0; ], [1.0; ])\nprint(r.P)".replace("[1.0; ]", "ones(1, 1)").as_str().replace("print(r.P)", "print(r.P[0])").as_str()), (1.0 + 5f64.sqrt()) / 2.0, 1e-10);
    near(num("A = [0.9, 0.2; 0, 0.7]\nQ = identity(2)\nX = dlyap(A, Q)\nprint(sum(abs(A @ X @ transpose(A) - X + Q)))"), 0.0, 1e-10);
    assert_eq!(run("print(rank(ctrb([0, 1; 0, 0], [0; 1])), rank(obsv([0, 1; 0, 0], [1, 0; 0, 0])), is_stable([-1, 0; 0, -2]), is_stable([0.5, 0; 0, 1.5], \"discrete\"))"), ["2 2 1 0"]);
    // Orde dua, zeta = 0.5: overshoot = 100 exp(-pi zeta / sqrt(1 - zeta^2))
    let z = 0.5f64; near(num("r = step_response([1], [1, 1, 1], 40, 40001)\nprint(step_info(r.t, r.y).overshoot)"), 100.0 * (-std::f64::consts::PI * z / (1.0 - z * z).sqrt()).exp(), 1e-4);
    // 1 / (s (s + 1)(s + 2)): gm = 6 pada w = sqrt(2)
    let o = run("m = margins([1], [1, 3, 2, 0])\nprint(m.gm)\nprint(m.wg)\nprint(m.pm)"); near(o[0].parse().unwrap(), 6.0, 1e-4); near(o[1].parse().unwrap(), 2f64.sqrt(), 1e-4); near(o[2].parse().unwrap(), 53.41, 1e-3);
    near(num("r = freq_response([1], [1, 1], [1])\nprint(r.phase[0])"), -45.0, 1e-9);
    let o = run("x = zeros(1, 1)\nP = ones(1, 1)\nI = ones(1, 1)\nfor k from 0 until 200\n r = kalman_step(x, P, zeros(1, 1), I * 3, I, I, I, I * 0.01, I)\n x = r.x\n P = r.P\nend\nprint(x[0])\nprint(P[0])");
    near(o[0].parse().unwrap(), 3.0, 1e-6); near(o[1].parse().unwrap(), 0.0951249, 1e-5);
}
#[test]
fn vectors_and_trig() {
    assert_eq!(run("print(fmt(angle([1, 0], [0, 2]) / pi, 6), fmt(sec(0) + cot(pi / 4), 6), fmt(asinh(sinh(1.5)), 6), deg(pi), norm1([1, -2]), norm_inf([1, -2]))\nprint(project([2, 2], [1, 0]), unit([3, 4]))"), ["0.500000 2.000000 1.500000 180 3 2", "[2.000000, 0.000000] [0.600000, 0.800000]"]);
    near(num("f(x) = atanh(x)\nprint(evalf(diff(f, \"x\"), \"x\", 0.5))"), 4.0 / 3.0, 1e-9);
}
#[test]
fn learning() {
    let o = run("X = [1, 2; 2, 1; 3, 5; 4, 3; 5, 9]\ny[i < 5] = 2 * X[i, 0] - X[i, 1] + 4\nm = linreg(X, y)\nprint(m.w[0])\nprint(m.w[1])\nprint(m.b)\nprint(m.r2)");
    for (a, b) in o.iter().zip([2.0, -1.0, 4.0, 1.0]) { near(a.parse().unwrap(), b, 1e-9); }
    let o = run("X = [0.0; 1; 2; 3; 4; 5]\ny = [0, 0, 1, 0, 1, 1]\nm = logreg(X, y, 0.0001)\nprint(sum(m.prob))\np = m.prob\nh[i < 6] = p[i] > 0.5\nprint(accuracy(y, h))\nprint(confusion(y, h, 2))\nprint(knn(X, y, [0.2; 4.6], 1))\nprint(rmse([1, 2], [1, 4]))");
    near(o[0].parse().unwrap(), 3.0, 1e-6); near(o[1].parse().unwrap(), 4.0 / 6.0, 1e-9); assert_eq!(o[2], "Tensor[2x2] = [2.0, 1.0, 1.0, 2.0]"); assert_eq!(o[3], "Tensor[2x1] = [0.0, 1.0]"); near(o[4].parse().unwrap(), 2f64.sqrt(), 1e-12);
    assert_eq!(run("X[i < 10, j < 2] = i\ny[i < 10] = i\ns = split_data(X, y, 0.7, 3)\nprint(len(s.ytr), len(s.yte), sum(s.ytr) + sum(s.yte), sum(abs(s.Xtr[:, 0] - s.ytr)))"), ["7 3 45 0"]);
}

/// Tiap panggilan randn memberi angka baru; benih yang sama mengulang urutan yang sama.
#[test]
fn randn_draws_fresh_numbers_and_seed_repeats_them() {
    let c = "a = randn(4, 1)\nb = randn(4, 1)\nn = 4\nd = randn(n, 1)\nseed(5)\nx = randn(4, 1)\ny = randn(4, 1)\nseed(5)\nz = randn(4, 1)\nw = randn(4, 1)\nprint(norm(a - b) > 0.01, norm(b - d) > 0.01, norm(x - z), norm(y - w), norm(x - y) > 0.01)\nk = 0\nm = 0\nfor i in 0..4000\n    e = randn(1, 1)\n    k += e[0]\n    m += e[0]^2\nend\nprint(abs(k / 4000) < 0.05, abs(m / 4000 - 1) < 0.08)";
    let p = axiro::bytecode::BytecodeCompiler::compile(c).unwrap(); let mut vm = axiro::bytecode::BytecodeVM::new(); vm.run(&p).unwrap();
    let o = vm.output_log.join("\n"); eprintln!("{o}"); assert!(!o.contains("false") && !o.contains("salah"), "{o}");
}
