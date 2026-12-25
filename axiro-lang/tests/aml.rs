//! Himpunan, indeks, logika, dan pemeriksaan di blok `model`.
use axiro::bytecode::{BytecodeCompiler, BytecodeVM};
fn run(c: &str) -> Result<Vec<String>, String> { let p = BytecodeCompiler::compile(c)?; let mut v = BytecodeVM::new(); v.run(&p)?; Ok(v.output_log) }
fn last(c: &str) -> String { run(c).unwrap_or_else(|e| panic!("{e}\n{c}")).last().unwrap().trim().to_string() }
fn num(c: &str) -> f64 { let r = last(c); r.parse().unwrap_or_else(|_| panic!("bukan angka {r:?}\n{c}")) }
fn close(a: f64, b: f64) { assert!((a - b).abs() < 1e-5 * (1.0 + b.abs()), "{a} != {b}"); }
fn fails(c: &str, want: &[&str]) { let e = run(c).err().unwrap_or_else(|| panic!("seharusnya galat:\n{c}")); for w in want { assert!(e.contains(w), "{e:?} tidak memuat {w:?}"); } }

#[test]
fn indexed_model_from_the_guide() {
    let c = "D = [3; 5]\nb = [1; 2; 3]\nmodel Uji\n set G = 1..3\n set T = 1..2\n var P[G, T] >= 0\n min sum[g in G, t in T] b[g] * P[g, t]\n beban[t in T]: sum[g in G] P[g, t] == D[t]\nend\ns = solve(Uji)\n";
    close(num(&format!("{c}print(s.obj)")), 8.0);
    close(num(&format!("{c}print(s.P[0, 1])")), 5.0);
    close(num(&format!("{c}print(look(s, \"P\", 1, 2))")), 5.0);
}

#[test]
fn many_indices_text_labels_and_holes() {
    // x: tiap (i, k) dibatasi i; z: hanya bila i + j <= 3 dan k = "a"
    let c = "model C\n set I = 1..3\n set J = 1..2\n set K = {\"a\", \"b\"}\n set L = 0..1\n set M = {7}\n var x[I, J, K, L, M] in 0..5\n var z[i in I, j in J, k in K, l in L | i + j <= 3 and k != \"b\"] in 0..2\n max sum[i in I, j in J, k in K, l in L, m in M] x[i, j, k, l, m] + sum[i in I, j in J | i + j <= 3] z[i, j, \"a\", 1]\n c[i in I, k in K]: sum[j in J, l in L] x[i, j, k, l, 7] <= i\nend\ns = solve(C)\n";
    close(num(&format!("{c}print(s.obj)")), 12.0 + 6.0);
    assert_eq!(last(&format!("{c}q = shape(s.x)\nprint(numel(s.x), numel(s.z))")), "24 24");
}

#[test]
fn sets_from_data_and_set_algebra() {
    let c = "nm = [\"a\", \"b\", \"c\"]\nJ3 = [[\"a\", \"b\"], [\"b\", \"c\"]]\nmodel S\n set N = nm\n set J in N * N = J3\n set Balik = {(j, i) for (i, j) in J}\n set S = J + Balik\n set X = S - J\n set Y = S & J\n set K = N * 1..2\n set Mundur = 5..1 step -2\n set Tet[n in N] = {m for (n, m) in S}\n var v[n in N, m in Tet[n]] in 0..1\n max sum[n in N, m in Tet[n]] v[n, m] + sum[n in N] 10 * v[n, first(Tet[n])]\nend\ns = solve(S)\n";
    close(num(&format!("{c}print(s.obj)")), 4.0 + 30.0);
    for (n, w) in [("X", "[[b, a], [c, b]]"), ("Y", "[[a, b], [b, c]]"), ("Mundur", "[5, 3, 1]"), ("K", "[[a, 1], [a, 2], [b, 1], [b, 2], [c, 1], [c, 2]]")] { assert_eq!(last(&format!("{c}print(members(S, \"{n}\"))")), w); }
}

#[test]
fn network_flow_with_duals() {
    let c = "tab = [[\"s\", \"a\", 4], [\"a\", \"t\", 6], [\"s\", \"t\", 11]]\nmodel F\n set N = {\"s\", \"a\", \"t\"}\n set J in N * N = {(\"s\", \"a\"), (\"a\", \"t\"), (\"s\", \"t\")}\n param c[J] from tab\n param cap[(i, j) in J] = if(i == \"a\", 3, 100)\n var f[(i, j) in J] in 0..cap[i, j]\n min sum[(i, j) in J] c[i, j] * f[i, j]\n imbang[n in N]: sum[(n, m) in J] f[n, m] - sum[(k, n) in J] f[k, n] ==\n   if(n == \"s\", 5, if(n == \"t\", -5, 0))\nend\ns = solve(F)\nd = duals(F, s)\n";
    close(num(&format!("{c}print(s.obj)")), 52.0);
    // satu satuan lagi harus lewat jalur langsung (11)
    close(num(&format!("{c}print(look(d, \"imbang\", \"s\") - look(d, \"imbang\", \"t\"))")), 11.0);
}

#[test]
fn lag_needs_an_explicit_choice() {
    let c = |r: &str| format!("model L\n set T = 1..3\n var x[T] in 0..9\n max x[1] + x[2] + x[3]\n r[t in T{r}\nend\ns = solve(L)\nprint(s.obj)");
    fails(&c("]: x[t] <= x[t - 1] + 1"), &["r[1]", "x[0]", "1..3"]);
    close(num(&c("]: x[t] <= (x[t - 1] else 2) + 1")), 3.0 + 4.0 + 5.0);
    close(num(&c(" | t > first(T)]: x[t] <= x[prev(T, t)] - 1")), 9.0 + 8.0 + 7.0);
    close(num(&c("]: x[t] + x[wrap(T, t, 1)] <= 4")), 6.0);
}

#[test]
fn logic_and_exact_linearisation() {
    let m = |b: &str| format!("X = [0, 10, 20]\nY = [0, 100, 120]\nmodel M\n var x in 0..20\n var y in 0..20\n var b binary\n{b}\nend\ns = solve(M)\nprint(s.obj)");
    close(num(&m(" max x + y - 5*b\n b == 0 -> x <= 3\n y <= 1")), 16.0);
    close(num(&m(" min x + 2*y\n x >= 7 or y >= 3")), 6.0);
    close(num(&m(" max b*x - 0.5*x + y - b\n y <= 1")), 10.0);
    close(num(&m(" max pwl(x, X, Y) - 3*x")), 70.0);
    close(num(&m(" max max(x, y) - x - 0.5*y")), 10.0);
    close(num(&m(" min max(x, 8 - x) + y")), 4.0);
    close(num(&m(" min 3*x + y\n x + y >= 25 soft 2")), 20.0 + 10.0);
    close(num("model S\n set I = 1..2\n var q[I] semi in 4..8\n min q[1] + 2*q[2]\n a: q[1] + q[2] >= 9\nend\ns = solve(S)\nprint(s.obj)"), 5.0 + 8.0);
}

#[test]
fn infeasible_model_names_the_member_and_the_repair() {
    let c = "D = [40, 90, 55]\nmodel R\n set T = 1..3\n param D[T]\n var p[T] in 0..60\n min sum[t in T] p[t]\n cukup[t in T]: p[t] >= D[t]\n hemat: sum[t in T] p[t] <= 200\nend\ns = solve(R)\n";
    assert_eq!(last(&format!("{c}print(s.status, s.conflict)")), "infeasible [cukup[2]]");
    close(num(&format!("{c}r = repair(R)\nprint(r.total)")), 30.0);
}

#[test]
fn bilevel_with_sets_equals_the_matrix_form() {
    let r = run("model Lama\n upper\n var x[2] in 0..10\n max sum(x) - 0.5*sum(y)\n x[0] + 2*x[1] <= 14\n lower\n var y[2] in 0..8\n max y[0] + 2*y[1]\n y[0] + y[1] <= 9 - 0.5*x[0]\n y[1] <= x[1]\nend\nmodel Baru\n upper\n set I = {\"a\", \"b\"}\n var x[I] in 0..10\n max sum[i in I] x[i] - 0.5*sum[i in I] y[i]\n anggaran: sum[i in I] ord(I, i)*x[i] <= 14\n lower\n var y[I] in 0..8\n max sum[i in I] ord(I, i)*y[i]\n kap: sum[i in I] y[i] <= 9 - 0.5*x[\"a\"]\n ikut[i in I | i != \"a\"]: y[i] <= x[i]\nend\na = solve(Lama)\nb = solve(Baru)\nprint(a.obj)\nprint(b.obj)").unwrap();
    close(r[0].trim().parse().unwrap(), r[1].trim().parse().unwrap());
}

#[test]
fn wrong_data_stops_with_a_reason() {
    let m = |b: &str| format!("D = [1, 2, 3]\nN = 3\nnm = [\"a\", \"b\"]\ntab = [[\"a\", 1], [\"a\", 2]]\nW = zeros(2, 3) + 1\nmodel M\n set T = 1..3\n set S = nm\n var x[T] in 0..9\n min sum[t in T] x[t]\n{b}\nend\ns = solve(M)\nprint(s.obj)");
    for (b, w) in [
        (" param c[S] = D", &["ukuran", "seharusnya 2"][..]),
        (" param c[T, S] = W", &["2x3", "3x2", "terbalik"]),
        (" param c[S] from tab", &["ganda", "c[a]"]),
        (" a[t in N]: x[t] >= 1", &["1..N"]),
        (" a[t in T, t in T]: x[t] >= 1", &["sudah dipakai"]),
        (" a[t in T | x[t] > 1]: x[t] >= 1", &["baris 11"]),
        (" a[t in T]: x[t] >= 1/(t - 1)", &["a[1]", "nol"]),
        (" a[t in T]: x >= 1", &["beri indeks"]),
        (" a[t in T] x[t] >= 1", &["':'"]),
        (" a[t in T]: x[t] > 1", &[">="]),
        (" a[s in S]: x[s] >= 1", &["a[a]", "1..3"]),
        (" a[s in S]: x[1] >= s + 1", &["teks"]),
        (" set Z in T = 2..4", &["4", "bukan anggota"]),
        (" check[t in T] D[t] < 3", &["pemeriksaan data gagal", "[3]"]),
        (" a[t in 1..2]: x[t] >= D[t]", &["param D"]),
    ] { fails(&m(b), w); }
}

#[test]
fn an_empty_constraint_is_reported() {
    let r = run("model K\n set T = 1..3\n var x[T] in 0..9\n max sum[t in T] x[t]\n a[t in T | t > 5]: x[t] <= 1\nend\ns = solve(K)\nprint(s.obj)").unwrap().join("\n");
    assert!(r.contains("Peringatan") && r.contains("'a'"), "{r}");
}

#[test]
fn best_solutions_in_order() {
    // Ransel: nilai 6, 5, 4 dengan bobot 3, 2, 2 dan kapasitas 5
    let r = last("v = [6, 5, 4]\nw = [3, 2, 2]\nmodel Tas\n set I = 1..3\n var b[I] binary\n max sum[i in I] v[i]*b[i]\n kap: sum[i in I] w[i]*b[i] <= 5\nend\np = pool(Tas, 4)\nprint(round(p[0].obj), round(p[1].obj), round(p[2].obj), round(p[3].obj))");
    assert_eq!(r, "11 10 9 6");
}

#[test]
fn sparse_domains_stay_small() {
    // Bentuk penuh akan berisi 9 juta kolom; yang dibuat hanya pasangan bertetangga
    let c = "model B\n set I = 1..300\n set T = 1..100\n set J in I * I = {(i, j) for i in I, j in I | abs(i - j) == 1}\n var f[(i, j) in J, t in T] in 0..10\n min sum[(i, j) in J, t in T] f[i, j, t]\n a[i in I, t in T]: sum[(i, k) in J] f[i, k, t] >= 1\nend\na = analyze(B)\nprint(a.vars, a.cons, a.nnz)";
    assert_eq!(last(c), "59800 30000 59800");
}

#[test]
fn a_list_may_span_lines() {
    assert_eq!(last("A = [1, 2,   // satu\n  3,\n  4]\nprint(len(A))"), "4");
    fails("A = [1, 2]\nB = (3 + 4\nprint(B)", &["Baris 2"]);
}
