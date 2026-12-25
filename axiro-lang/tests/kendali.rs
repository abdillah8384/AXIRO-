//! Kendali: hasil dicocokkan dengan nilai yang diketahui.
use axiro::bytecode::{BytecodeCompiler, BytecodeVM};
fn run(c: &str) -> Result<Vec<String>, String> { let p = BytecodeCompiler::compile(c)?; let mut v = BytecodeVM::new(); v.run(&p)?; Ok(v.output_log) }
fn last(c: &str) -> String { run(c).unwrap_or_else(|e| panic!("{e}\n{c}")).last().unwrap().trim().to_string() }
fn num(c: &str) -> f64 { let r = last(c); r.parse().unwrap_or_else(|_| panic!("bukan angka {r:?}\n{c}")) }
fn close(a: f64, b: f64) { assert!((a - b).abs() < 1e-5 * (1.0 + b.abs()), "{a} != {b}"); }
fn fails(c: &str, want: &[&str]) { let e = run(c).err().unwrap_or_else(|| panic!("seharusnya galat:\n{c}")); for w in want { assert!(e.contains(w), "{e:?} tidak memuat {w:?}"); } }

const G: &str = "A = [0, 1, 0; 0, 0, 1; -6, -11, -6]\nB = [0, 1; 1, 0; 0, 1]\nC = [1, 0, 0; 0, 1, 1]\nG = ss(A, B, C)\n";
const BANDUL: &str = "system Bandul\n state th, w\n input u\n param b = 0.2, m = 1, l = 0.5\n th' = w\n w' = 9.81/l*sin(th) - b/(m*l^2)*w + u/(m*l^2)\n y = th\nend\n";

#[test]
fn norms_match_independent_values() {
    // python-control dan slycot
    close(num(&format!("{G}print(norm(G, 2))")), 1.7606816861659);
    close(num(&format!("{G}print(norm(G, inf))")), 2.6180339887499);
    // Integrator ganda, Q = I, R = 1: K = [1, sqrt(3)]
    close(num("k = lqr([0, 1; 0, 0], [0; 1], [1, 0; 0, 1], 1)\nK = k.K\nprint(K[0, 1])"), 3f64.sqrt());
}

#[test]
fn mpc_keeps_its_limits() {
    let c = "G = ss([0, 1; 0, 0], [0; 1], [1, 0])\nM = mpc(G, [10, 1], 0.1, 20, [\"Ts\", 0.1, \"u_min\", -1, \"u_max\", 1])\nr = simulate(G, M, [0, 0], 6, [\"r\", 1])\ny = r.y\n";
    assert!(num(&format!("{c}print(max(abs(r.u)))")) <= 1.0 + 1e-6);
    assert!((num(&format!("{c}print(y[last, 0])")) - 1.0).abs() < 1e-2);
}

#[test]
fn nonlinear_controllers_reach_the_target() {
    for c in ["feedback_linearize(Bandul, [-3, -4])", "smc(Bandul, 3, 5, 0.05)", "backstepping(Bandul, [2, 2])"] {
        let e = num(&format!("{BANDUL}r = simulate(Bandul, {c}, [2, 0], 8, [\"r\", 0.3])\nx = r.x\nprint(x[last, 0])"));
        assert!((e - 0.3).abs() < 1e-3, "{c}: {e}");
    }
}

#[test]
fn optimal_control_on_an_unstable_system() {
    // Ayun ke atas dengan torsi di bawah torsi gravitasi; keadaan akhir tepat nol
    let c = format!("{BANDUL}o = ocp(Bandul, [3.14159, 0], [0, 0], 0, 0.01, 40, 0.05, [\"u_min\", -3, \"u_max\", 3, \"x_end\", [0, 0]])\nx = o.x\n");
    assert_eq!(last(&format!("{c}print(o.ok, o.optimal)")), "1 1");
    assert!(num(&format!("{c}print(max(abs(x[last, :])))")) < 1e-6);
    // Dekat titik setimbang, horizon panjang = LQR diskret: biaya x0' P x0
    let l = "S = ss([1.1, 0.2; 0, 0.9], [0; 1], [1, 0], 0, 1)\nsystem D\n state x[2]\n input u\n sample 1\n x+ = [1.1, 0.2; 0, 0.9]*x + [0; 1]*u\nend\no = ocp(D, [1, -1], [0, 0], [1, 1], 1, 80, 1)\nk = dlqr([1.1, 0.2; 0, 0.9], [0; 1], [1, 0; 0, 1], 1)\nP = k.P\n";
    close(num(&format!("{l}print(o.cost - (P[0, 0] - 2*P[0, 1] + P[1, 1] - 2))")), 0.0);
}

#[test]
fn identification_recovers_the_system() {
    let c = "S = ss([0.8, 0.3; -0.2, 0.6], [1; 0.5], [1, 0], 0, 0.1)\nu = randn_seed(300, 1, 7)\nq = lsim(S, u, spread(0, 29.9, 300))\nid = subspace(q.y, u, 2, 0.1)\nprint(abs(dcgain(id.G) - dcgain(S)) < 0.00001)";
    let r = last(c); assert!(r.contains('1'), "{r}");
}

const PI: &str = "K = 4\ndiagram M\n input r, d\n param Ti = 0.5, J = 0.5\n G = 1/(J*s + 1)\n e = r - y\n u = K*(1 + 1/(Ti*s))*e\n y = G*(u - d)\n output y, u\nend\n";

#[test]
fn block_diagram_reduces_like_the_textbook() {
    assert_eq!(last(&format!("{PI}print(transfer_formula(M, \"y\", \"r\"))")), "(K*Ti*s + K)/(J*Ti*s^2 + (K*Ti + Ti)*s + K)");
    // Kutub -2 dan nol -2 saling menghapus
    assert_eq!(last(&format!("{PI}print(tf_text(open_loop(M, \"e\")))")), "8/s");
    close(num(&format!("{PI}m = margins(open_loop(M, \"e\"))\nprint(m.pm)")), 90.0);
    // Loop bertingkat dan umpan maju: bentuk simbolik = hitungan ruang keadaan
    let c = "diagram N\n input r\n e = r - 2*y\n a = 3/(s + 1)*(e - 0.5*b)\n b = (s + 2)/(s^2 + s + 4)*a\n y = b + 0.1*a + 0.2*r\nend\nh = freqresp(transfer(N, \"y\", \"r\"), [1.7])\n";
    // Dihitung langsung dari persamaannya di s = j1.7
    let s = (0.0, 1.7);
    let mul = |a: (f64, f64), b: (f64, f64)| (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0);
    let div = |a: (f64, f64), b: (f64, f64)| { let d = b.0 * b.0 + b.1 * b.1; ((a.0 * b.0 + a.1 * b.1) / d, (a.1 * b.0 - a.0 * b.1) / d) };
    let (g, h) = (div((3.0, 0.0), (1.0, s.1)), div((2.0, s.1), (4.0 - s.1 * s.1, s.1)));
    // a = g (r - 2 y - 0.5 h a), y = (h + 0.1) a + 0.2 r
    let q = (h.0 + 0.1, h.1);
    let k = mul(g, (2.0 * q.0 + 0.5 * h.0, 2.0 * q.1 + 0.5 * h.1));
    let a = div((0.6 * g.0, 0.6 * g.1), (1.0 + k.0, k.1));
    let y = mul(q, a);
    close(num(&format!("{c}print(max(h.re))")), y.0 + 0.2);
    close(num(&format!("{c}print(max(h.im))")), y.1);
}

#[test]
fn block_diagram_names_its_mistakes() {
    let d = |b: &str| format!("diagram X\n input r\n{b}\nend\n");
    fails(&d(" y = r*r"), &["baris 3", "linear"]);
    fails(&d(" y = s*r"), &["direalisasikan"]);
    fails(&d(" y = r + 1"), &["konstanta"]);
    fails(&d(" y = G*r"), &["'G'"]);
    fails(&d(" y = r + y"), &["loop aljabar"]);
    fails(&format!("{}transfer(X, \"z\", \"r\")", d(" y = 1/(s+1)*r")), &["'z'", "y"]);
}
