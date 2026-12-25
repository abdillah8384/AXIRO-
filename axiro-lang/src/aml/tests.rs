//! Uji silang: setiap mesin dibandingkan dengan enumerasi / grid yang independen.

use crate::bytecode::{BytecodeCompiler, BytecodeVM};

fn run(code: &str) -> Vec<String> {
    let p = BytecodeCompiler::compile(code).unwrap_or_else(|e| panic!("{}\n{}", e, code));
    let mut vm = BytecodeVM::new();
    vm.run(&p).unwrap_or_else(|e| panic!("{}\n{}", e, code));
    vm.output_log
}
fn nums(code: &str) -> Vec<f64> {
    run(code).iter().map(|l| l.parse().unwrap_or_else(|_| panic!("bukan angka: {}\n{}", l, code))).collect()
}
fn fails(code: &str) -> String {
    match BytecodeCompiler::compile(code) { Err(e) => e, Ok(p) => BytecodeVM::new().run(&p).unwrap_err() }
}
struct Rng(u64);
impl Rng {
    fn int(&mut self, a: i64, b: i64) -> f64 {
        self.0 ^= self.0 << 13; self.0 ^= self.0 >> 7; self.0 ^= self.0 << 17;
        (a + (self.0 % (b - a + 1) as u64) as i64) as f64
    }
    fn vec(&mut self, n: usize, a: i64, b: i64) -> Vec<f64> { (0..n).map(|_| self.int(a, b)).collect() }
}
fn mat(n: &str, r: usize, c: usize, d: &[f64]) -> String { format!("let {} = tensor({}, {}, {:?})\n", n, r, c, d) }

#[test]
fn lp_duality_and_pdhg_agree() {
    let m = "model P\n var x[2] >= 0\n max 3*x[0] + 5*x[1]\n x[0] <= 4\n 2*x[1] <= 12\n 3*x[0] + 2*x[1] <= 18\nend\n";
    let v = nums(&format!("{m}let s = solve(P)\nprint(s.obj)\nprint(s.viol)\nlet r = solve(P, \"pdhg\")\nprint(r.obj)"));
    assert!((v[0] - 36.0).abs() < 1e-6 && v[1] < 1e-6 && (v[2] - 36.0).abs() < 1e-3, "{:?}", v);
}

#[test]
fn milp_matches_enumeration() {
    let mut r = Rng(77);
    for _ in 0..40 {
        let (c, a, b) = (r.vec(8, 1, 30), r.vec(8, 1, 20), r.vec(8, 1, 20));
        let (ca, cb) = (r.int(20, 60), r.int(20, 60));
        let mut best = 0.0f64;
        for m in 0..256u32 {
            let f = |v: &[f64]| (0..8).filter(|i| m >> i & 1 == 1).map(|i| v[i]).sum::<f64>();
            if f(&a) <= ca && f(&b) <= cb { best = best.max(f(&c)); }
        }
        let v = nums(&format!("{}{}{}model K\n var z[8] binary\n max dot(c, z)\n dot(a, z) <= {ca}\n dot(b, z) <= {cb}\nend\nlet s = solve(K)\nprint(s.obj)",
            mat("c", 8, 1, &c), mat("a", 8, 1, &a), mat("b", 8, 1, &b)));
        assert!((v[0] - best).abs() < 1e-5, "{} vs {}", v[0], best);
    }
}

#[test]
fn relu_network_global_max_matches_grid() {
    let mut r = Rng(5);
    for _ in 0..15 {
        let s = |v: Vec<f64>| v.iter().map(|x| x / 4.0).collect::<Vec<_>>();
        let (w1, b1, w2) = (s(r.vec(12, -6, 6)), s(r.vec(6, -4, 4)), s(r.vec(6, -6, 6)));
        let f = |x: f64, y: f64| (0..6).map(|i| w2[i] * (w1[2 * i] * x + w1[2 * i + 1] * y + b1[i]).max(0.0)).sum::<f64>();
        let mut g = f64::NEG_INFINITY;
        for i in 0..=400 { for j in 0..=400 { g = g.max(f(-1.0 + i as f64 / 200.0, -1.0 + j as f64 / 200.0)); } }
        let out = run(&format!("{}{}{}model N\n var x[2] in -1..1\n max w2 @ relu(w1 @ x + b1)\nend\nlet s = solve(N)\nprint(s.status)\nprint(s.obj)\nprint(get(s.x, 0))\nprint(get(s.x, 1))",
            mat("w1", 6, 2, &w1), mat("b1", 6, 1, &b1), mat("w2", 1, 6, &w2)));
        let v: Vec<f64> = out[1..].iter().map(|x| x.parse().unwrap()).collect();
        assert_eq!(out[0], "optimal");
        assert!(v[0] >= g - 1e-6 && v[0] <= g + 0.2, "{} vs grid {}", v[0], g);
        assert!((f(v[1], v[2]) - v[0]).abs() < 1e-5, "nilai jaringan {} vs {}", f(v[1], v[2]), v[0]);
    }
}

#[test]
fn bilevel_lp_known_and_random_vs_grid() {
    // Contoh klasik Bard (1998): x = 4, y = 4, F = -12
    let v = nums("model B\n upper\n var x >= 0\n min x - 4*y\n lower\n var y >= 0\n min y\n -1*x - y <= -3\n -2*x + y <= 0\n 2*x + y <= 12\n 3*x - 2*y <= 4\nend\nlet s = solve(B)\nprint(s.obj)\nprint(s.x)\nprint(s.y)\nprint(s.lower_gap)");
    assert!((v[0] + 12.0).abs() < 1e-5 && (v[1] - 4.0).abs() < 1e-5 && v[3] < 1e-6, "{:?}", v);

    let mut r = Rng(2024);
    let mut seen = 0;
    for _ in 0..40 {
        let (f, d, a, g, b) = (r.vec(3, -5, 5), r.vec(3, -5, 5), r.vec(12, -3, 6), r.vec(4, -4, 4), r.vec(4, 5, 20));
        let data = format!("{}{}{}{}{}", mat("f", 3, 1, &f), mat("d", 3, 1, &d), mat("A", 4, 3, &a), mat("g", 4, 1, &g), mat("b", 4, 1, &b));
        let lower = " var y[3] in 0..10\n min dot(d, y)\n A @ y + g * x <= b\n";
        let o = run(&format!("{data}model B\n upper\n var x in 0..5\n min dot(f, y) + 0.7*x\n lower\n{lower}end\nlet s = solve(B)\nprint(s.status)\nif s.status == \"optimal\"\nprint(s.obj)\nprint(s.lower_gap)\nend"));
        let mut grid = f64::INFINITY;
        for i in 0..=50 {
            let x = i as f64 / 10.0;
            let g = run(&format!("{data}let x = {x}\nmodel L\n{lower}end\nlet s = solve(L)\nprint(s.status)\nif s.status == \"optimal\"\nmodel O\n var y[3] in 0..10\n min dot(f, y) + 0.7*x\n A @ y + g * x <= b\n dot(d, y) <= s_obj\nend\nend").replace("model O", "let s_obj = s.obj + 0.0000001\nmodel O").replace("s_obj\nend\nend", "s_obj\nend\nlet t = solve(O)\nprint(t.obj)\nend"));
            if g[0] == "optimal" { grid = grid.min(g[1].parse().unwrap()); }
        }
        if o[0] == "infeasible" { assert!(grid.is_infinite()); continue; }
        assert_eq!(o[0], "optimal");
        seen += 1;
        let v: f64 = o[1].parse().unwrap();
        assert!(v <= grid + 1e-5 && v >= grid - 5.0 && o[2].parse::<f64>().unwrap() < 1e-5, "bilevel {} vs grid {}", v, grid);
    }
    assert!(seen >= 5);
}

#[test]
fn stackelberg_pricing_bilinear() {
    // Permintaan pengikut y = clamp((10-p)/2, 0, 4); pendapatan p*y maksimum di p = 5, nilai 12.5
    let v = nums("model T\n upper\n var p in 0..20\n max p * y\n lower\n var y in 0..4\n max 10*y - y^2 - p*y\nend\nlet s = solve(T)\nprint(s.obj)\nprint(s.p)\nprint(s.y)");
    assert!((v[0] - 12.5).abs() < 1e-3 && (v[1] - 5.0).abs() < 0.05, "{:?}", v);
}

#[test]
fn trilevel_matches_enumeration() {
    // x melindungi, u menyerang (anggaran 2), y memasok permintaan; biaya padam 50.
    let mut r = Rng(99);
    for _ in 0..25 {
        let (h, c, cap, dem) = (r.vec(5, 5, 60), r.vec(5, 1, 9), r.vec(5, 3, 12), r.int(15, 35));
        let v = run(&format!("{}{}{}model D\n upper\n var x[5] binary\n min dot(h, x)\n middle\n var u[5] binary\n max worst_case\n sum(u) <= 2\n lower\n var y[5] >= 0\n var shed >= 0\n min dot(c, y) + 50*shed\n y <= cap * (1 - u * (1 - x))\n sum(y) + shed >= {dem}\nend\nlet s = solve(D)\nprint(s.status)\nprint(s.obj)",
            mat("h", 5, 1, &h), mat("c", 5, 1, &c), mat("cap", 5, 1, &cap)));
        // Respons termurah = merit order
        let mut ord: Vec<usize> = (0..5).collect();
        ord.sort_by(|&a, &b| c[a].total_cmp(&c[b]));
        let resp = |x: u32, u: u32| {
            let (mut need, mut cost) = (dem, 0.0);
            for &i in &ord { if u >> i & 1 == 0 || x >> i & 1 == 1 { let q = cap[i].min(need); need -= q; cost += q * c[i]; } }
            cost + 50.0 * need
        };
        let best = (0..32u32).map(|x| {
            let inv: f64 = (0..5).filter(|i| x >> i & 1 == 1).map(|i| h[i]).sum();
            inv + (0..32u32).filter(|u| u.count_ones() <= 2).map(|u| resp(x, u)).fold(0.0, f64::max)
        }).fold(f64::INFINITY, f64::min);
        assert_eq!(v[0], "optimal");
        assert!((v[1].parse::<f64>().unwrap() - best).abs() < 1e-4 * best, "{} vs {}", v[1], best);
    }
}

#[test]
fn trilevel_handles_infeasible_recourse() {
    // Tanpa perlindungan, serangan membuat level bawah tak layak: x wajib = 1 (biaya 10) + y = 5.
    let v = nums("model F\n upper\n var x binary\n min 10*x\n middle\n var u binary\n max worst_case\n lower\n var y in 0..8\n min y\n y >= 5\n y <= 8 * (1 - u * (1 - x))\nend\nlet s = solve(F)\nprint(s.obj)\nprint(s.x)");
    assert!((v[0] - 15.0).abs() < 1e-5 && v[1] == 1.0, "{:?}", v);
}

#[test]
fn implicit_hyperparameter_matches_grid() {
    let data = "let X = randn_seed(20, 4, 11)\nlet y = X @ tensor(4, 1, [1.0, -2.0, 0.0, 0.5]) + 0.6 * randn_seed(20, 1, 5)\nlet A = slice_rows(X, 0, 10)\nlet a = slice_rows(y, 0, 10)\nlet B = slice_rows(X, 10, 20)\nlet b = slice_rows(y, 10, 20)\n";
    let low = " var w[4]\n min sumsq(A @ w - a) + exp(lam) * sumsq(w)\n";
    let v = nums(&format!("{data}model R\n upper\n var lam in -8..4\n min mse(B @ w, b)\n lower\n{low}end\nlet s = solve(R)\nprint(s.obj)\nprint(s.lam)"));
    let g = nums(&format!("{data}for i in 0..241\nlet lam = i * 0.05 - 8\nmodel L\n{low}end\nlet s = solve(L)\nprint(mse(B @ s.w, b))\nend"));
    let gm = g.iter().copied().fold(f64::INFINITY, f64::min);
    assert!(v[0] <= gm + 1e-7 && v[0] >= gm - 1e-3, "{:?} vs {}", v, gm);
}

#[test]
fn clear_errors_not_silent_answers() {
    assert!(fails("model M\n var x\n min x + q\nend").contains("'q'"));
    assert!(fails("model M\n var x\n min x\n").contains("belum ditutup"));
    assert_eq!(run("model M\n var x\n var y\n min x*y\nend\nlet s = solve(M)\nprint(s.status)"), ["unbounded"]);
    assert!(fails("model M\n upper\n var x in 0..1\n min x + y\n lower\n var y binary\n min y - x\n y >= x\nend\nlet s = solve(M)").contains("integer"));
    assert_eq!(run("model M\n var x in 0..1\n min x\n x >= 2\nend\nlet s = solve(M)\nprint(s.status)"), ["infeasible"]);
    assert_eq!(run("model M\n var x\n min x\nend\nlet s = solve(M)\nprint(s.status)"), ["unbounded"]);
}

/// Solver luar yang kebetulan terpasang harus sepakat dengan mesin AXIRO; yang tidak ada dilewati.
#[test]
fn external_solvers_agree_when_installed() {
    let found: Vec<&str> = axiro_bridge::scan().into_iter().filter(|f| f.path.is_some()).map(|f| f.entry.id).collect();
    eprintln!("terpasang: {:?}", found);
    let mut r = Rng(2026);
    for k in 0..6 {
        let (c, a, b) = (r.vec(5, -9, 9), r.vec(20, -3, 9), r.vec(4, 8, 30));
        let head = format!("{}{}{}", mat("c", 5, 1, &c), mat("A", 4, 5, &a), mat("b", 4, 1, &b));
        for (name, body) in [
            ("lp", "    var x[5] in 0..6\n    max dot(c, x) + 3\n    A @ x <= b\n    1 <= sum(x) <= 9\n"),
            ("milp", "    var x[3] integer in 0..5\n    var y[2] in -2..4\n    max dot(c, [x[0], x[1], x[2], y[0], y[1]])\n"),
            ("qp", "    var x[5] in -3..6\n    min sumsq(x) + dot(c, x)\n    A @ x <= b\n    sum(x) == 2\n"),
            ("soc", "    var x[5] in -3..6\n    min dot(c, x)\n    A @ x <= b\n    sumsq(x) <= 9\n"),
            ("relu", "    var x[5] in -3..6\n    max sum(relu(x - 1)) + dot(c, x)\n    A @ x <= b\n"),
            ("bilin", "    var x in -2..3\n    var y in -1..4\n    min x*y + x - y\n    x + y >= 1\n"),
        ] {
            if name == "milp" { continue; }
            let prog = |e: &str| format!("{head}model M\n{body}end\nlet s = solve(M, \"{e}\")\nprint(s.status)\nprint(s.obj)\n");
            let want: f64 = run(&prog("auto"))[1].parse().unwrap();
            for e in &found {
                let src = prog(e);
                let p = BytecodeCompiler::compile(&src).unwrap();
                let mut vm = BytecodeVM::new();
                match vm.run(&p) {
                    Err(x) => { assert!(x.contains("does not support") || x.contains("not supported"), "{e} {name}: {x}"); continue; }
                    Ok(()) => {}
                }
                let got: f64 = vm.output_log[1].parse().unwrap();
                let loose = matches!(*e, "osqp" | "scs" | "cupdlp");
                assert!((got - want).abs() < if loose { 1e-3 } else { 1e-5 } * (1.0 + want.abs()), "{e} {name} {k}: {got} vs {want} ({})", vm.output_log[0]);
            }
        }
        // Bulat campuran dan tak layak
        let prog = |e: &str| format!("{head}model M\n    var x[5] integer in 0..5\n    max dot(c, x)\n    A @ x <= b\nend\nlet s = solve(M, \"{e}\")\nprint(s.obj)\nmodel N\n    var x[5] integer in 0..5\n    max dot(c, x)\n    sum(x) >= 99\nend\nprint(solve(N, \"{e}\").status)\n");
        let want: f64 = run(&prog("auto"))[0].parse().unwrap();
        for e in &found {
            let p = BytecodeCompiler::compile(&prog(e)).unwrap();
            let mut vm = BytecodeVM::new();
            if let Err(x) = vm.run(&p) { assert!(x.contains("does not support"), "{e}: {x}"); continue; }
            let got: f64 = vm.output_log[0].parse().unwrap();
            assert!((got - want).abs() < 1e-5 * (1.0 + want.abs()), "{e} milp {k}: {got} vs {want}");
            assert_eq!(vm.output_log[1], "infeasible", "{e}");
        }
    }
}
#[test]
fn missing_solver_error_tells_where_to_get_it() {
    if axiro_bridge::scan().iter().any(|f| f.entry.id == "gurobi" && f.path.is_some()) { return; }
    let e = fails("model M\n    var x in 0..1\n    min x\nend\nprint(solve(M, \"gurobi\").obj)");
    assert!(e.contains("not installed") && e.contains("gurobi.com"), "{e}");
}

#[test]
fn installed_pair_agrees_with_spatial_search() {
    // Dilewati bila komputer ini belum punya pasangan solver MILP + NLP
    let id = |n: &str| axiro_bridge::scan().iter().any(|f| f.entry.id == n && f.path.is_some());
    if !id("highs") || !id("ipopt") { return; }
    let mut r = Rng(41);
    for k in 0..10 {
        let (a, b, c) = (r.vec(3, -5, 5), r.vec(3, 1, 4), r.vec(3, -4, 4));
        let m = format!("{}{}{}model G\n var x[3] in -2..3\n var z[3] binary\n var w >= 0\n min dot(a, x) + 0.5*sumsq(x) + 3*sum(z) + w\n x[0]*x[1] + b[0]*x[2] >= {}\n x[1]*abs(x[1]) - c[1]*z[1] == c[0]*z[0] + x[2]\n w >= x[0]*x[2] - 2*z[2]\n sum(x) <= b[1] + 2*z[0]\nend\n", mat("a", 3, 1, &a), mat("b", 3, 1, &b), mat("c", 3, 1, &c), r.int(-3, 3));
        let q = format!("{m}s = solve(G, \"exact\", 60)\nt = solve(G, \"gabung\", 6)\nprint(s.status)\nprint(t.status)");
        let v = run(&q);
        if v[0] == "infeasible" { assert_eq!(v[1], "infeasible", "kasus {k}\n{m}"); continue; }
        assert!(v[0] == "optimal" && matches!(v[1].as_str(), "optimal" | "local_optimal"), "kasus {k}: {v:?}\n{m}");
        let proven = v[1] == "optimal";
        let v = nums(&format!("{m}s = solve(G, \"exact\", 60)\nt = solve(G, \"gabung\", 6)\nprint(s.obj)\nprint(t.obj)\nprint(t.bound)\nprint(t.viol)"));
        let e = 2e-4 * (1.0 + v[0].abs());
        // Batasnya harus selalu sah, dan jawaban berstatus optimal harus sama dengan mesin eksak
        assert!(v[2] <= v[0] + e && v[1] >= v[0] - e && v[3] < 1e-5 && (!proven || (v[0] - v[1]).abs() < e), "kasus {k}: {v:?}\n{m}");
    }
}

#[test]
fn signed_square_is_one_smooth_term() {
    for s in ["f*abs(f)", "abs(f)*f", "-(f*abs(-1*f))*(-1)"] {
        let v = nums(&format!("model W\n var f in -5..9\n var p in 0..100\n min p\n {s} == p - 49\n f >= -3\nend\ns = solve(W)\nprint(s.obj)\nprint(s.f)"));
        assert!((v[0] - 40.0).abs() < 1e-3 && (v[1] + 3.0).abs() < 1e-4, "{s}: {v:?}");
    }
}

#[test]
fn large_models_reach_the_same_answer_with_installed_solvers() {
    // "auto" boleh memakai solver terpasang; jawabannya harus sama dengan mesin AXIRO sendiri
    let mut r = Rng(8);
    let (c, d) = (r.vec(20 * 15, 1, 30), r.vec(15, 5, 20));
    let m = format!("{}{}model F\n set I = 0..19\n set J = 0..14\n var x[I, J] in 0..1\n var y[I] binary\n min sum[i in I, j in J] c[i, j] * d[j] * x[i, j] + 300 * sum[i in I] y[i]\n a[j in J]: sum[i in I] x[i, j] == 1\n b[i in I]: sum[j in J] d[j] * x[i, j] <= 60 * y[i]\nend\n", mat("c", 20, 15, &c), mat("d", 15, 1, &d));
    let v = nums(&format!("{m}s = solve(F)\nprint(s.obj)\nprint(s.viol)\nt = solve(F, \"bnc\")\nprint(t.obj)"));
    assert!((v[0] - v[2]).abs() < 2e-4 * v[2].abs() && v[1] < 1e-5, "{v:?}");
}

#[test]
fn scenarios_rebind_data_and_save_labelled_tables() {
    let d = std::env::temp_dir().join(format!("axiro_uji_{}", std::process::id()));
    let p = d.display().to_string().replace('\\', "/");
    let m = "E = 10\nharga = [3, 5]\nmodel P\n set I = {\"a\", \"b\"}\n param h[I] = harga\n param batas = 2 * E\n var x[I] >= 0\n max sum[i in I] h[i] * x[i]\n sum[i in I] x[i] <= batas\nend\n";
    let v = run(&format!("{m}r = scenarios(P, [[\"rendah\"], [\"tinggi\", \"E\", 20], [\"harga\", \"harga\", [9, 5], \"E\", 1]])\nfor s in r\n print(s.scenario, s.obj)\nend\nprint(save_results(r, \"{p}\"))"));
    assert_eq!(v[..3], ["rendah 100", "tinggi 200", "harga 18"].map(String::from), "{v:?}");
    let t = std::fs::read_to_string(d.join("x.csv")).unwrap();
    assert!(t.starts_with("scenario,indeks1,nilai\nrendah,a,0\nrendah,b,20\n") && t.contains("harga,a,2\n"), "{t}");
    assert!(std::fs::read_to_string(d.join("ringkasan.csv")).unwrap().lines().count() == 4);
    let _ = std::fs::remove_dir_all(&d);
    assert!(fails(&format!("{m}scenarios(P, [[\"x\", \"Z\", 1]])")).contains("tidak memakai data luar"));
}

#[test]
fn requested_gap_is_accepted_and_bad_one_refused() {
    let m = "model K\n var z[3] binary\n max 3*z[0] + 2*z[1] + 2*z[2]\n 2*z[0] + z[1] + z[2] <= 2\nend\n";
    assert!((nums(&format!("{m}s = solve(K, \"auto\", 10, 1e-5)\nprint(s.obj)"))[0] - 4.0).abs() < 1e-6);
    assert!(fails(&format!("{m}s = solve(K, \"auto\", 10, 3)")).contains("gap"));
}

#[test]
fn unfinished_pair_hands_over_to_a_global_solver() {
    // Dilewati bila salah satu solver belum terpasang
    let id = |n: &str| axiro_bridge::scan().iter().any(|f| f.entry.id == n && f.path.is_some());
    if !id("highs") || !id("ipopt") || !id("scip") { return; }
    // 13 suku tak cembung: cukup besar untuk solver luar; tiap suku optimal di z = 1, x = 3, y = 2 (nilai -17)
    let m = "model Q\n set I = 0..12\n var x[I] in 0..3\n var y[I] in 0..2\n var z[I] binary\n min sum[i in I] (z[i] - 3 * x[i] * y[i])\n a[i in I]: x[i] * y[i] <= 6 * z[i]\nend\n";
    let t = std::time::Instant::now();
    let v = run(&format!("{m}s = solve(Q, \"auto\", 20)\nprint(s.status)\nprint(s.obj)\nprint(s.bound)"));
    assert!((v[1].parse::<f64>().unwrap() + 221.0).abs() < 0.03 && v[2].parse::<f64>().unwrap() <= -220.9, "{v:?}");
    assert!(t.elapsed().as_secs_f64() < 32.0);
}
