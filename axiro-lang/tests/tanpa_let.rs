//! `let` opsional: x = 5 membuat variabel, seperti MATLAB.
use axiro::bytecode::{BytecodeCompiler, BytecodeVM};
fn run(c: &str) -> Result<Vec<String>, String> { let p = BytecodeCompiler::compile(c)?; let mut v = BytecodeVM::new(); v.run(&p)?; Ok(v.output_log) }

/// Tambahkan `let` pada setiap baris `nama = ...`, kecuali persamaan keluaran di blok `system` dan `diagram`.
fn add(c: &str) -> String { let mut sys = false; c.lines().map(|l| { let t = l.trim_start(); if t.starts_with("system ") || t.starts_with("diagram ") { sys = true; } if sys { if t == "end" { sys = false; } return l.into(); } let n = t.split('=').next().unwrap().trim_end(); let ok = t.contains('=') && !t[n.len()..].trim_start().starts_with("==") && n.chars().all(|c| c.is_alphanumeric() || c == '_') && !n.is_empty(); if ok { format!("{}let {}", &l[..l.len() - t.len()], t) } else { l.into() } }).collect::<Vec<_>>().join("\n") }

#[test]
fn every_example_compiles_to_the_same_program() {
    let mut n = 0;
    for d in std::fs::read_dir("examples").unwrap().flatten().filter(|d| d.path().is_dir()) {
        for f in std::fs::read_dir(d.path()).unwrap().flatten().filter(|f| f.path().extension().is_some_and(|e| e == "axr")) {
            let s = std::fs::read_to_string(f.path()).unwrap();
            let (a, b) = (BytecodeCompiler::compile(&add(&s)), BytecodeCompiler::compile(&s));
            match (a, b) {
                (Ok(a), Ok(b)) => { assert_eq!(format!("{:?}", a.instructions), format!("{:?}", b.instructions), "{:?}", f.path()); assert_eq!(format!("{:?}", a.constants), format!("{:?}", b.constants)); assert_eq!(a.num_locals, b.num_locals); assert!(b.warnings.is_empty(), "{:?} {:?}", f.path(), b.warnings); }
                (a, b) => panic!("{:?}: {:?} {:?}", f.path(), a.err(), b.err()),
            }
            n += 1;
        }
    }
    assert!(n > 25);
}
#[test]
fn works_everywhere_a_let_did() {
    let o = run("a = 3\nfn f(x)\n    y = x + 1\n    return y\nend\nfor i in 0..3\n    s = f(i)\nend\nclass C\n    roda = 4\n    fn g(self)\n        t = self.roda * 2\n        return t\n    end\nend\nif a > 2\n    b = 7\nend\nline = 1\nsize = 2\nmodel M\n    var x[2] >= 0\n    r = x[0] + 2*x[1]\n    max r\n    x[0] + x[1] <= 4\nend\nprint(s, C().g(), b, line + size, fmt(solve(M).obj, 3))").unwrap();
    assert_eq!(o, ["3 8 7 3 8.000"]);
}
#[test]
fn fn_variables_stay_local() { assert_eq!(run("a = 1\nfn f()\n    a = 9\n    return a\nend\nprint(f(), a)").unwrap(), ["9 1"]); }
#[test]
fn typo_is_reported() {
    let o = run("total = 0\nfor i in 0..5\n    totla = total + i\nend\nprint(total)").unwrap();
    assert!(o[0].contains("Baris 3") && o[0].contains("'totla'") && o[0].contains("'total'") && o.len() == 2, "{o:?}");
    // Nama berurut dan nama pendek tidak dituduh
    for c in ["data1 = 1\ndata2 = 2\nprint(data1, data1)", "x1 = 1\nx2 = 2\nprint(x1, x1)", "rata = 1\nluas = 2\nprint(rata, rata)"] { assert_eq!(run(c).unwrap().len(), 1, "{c}"); }
}
#[test]
fn still_an_error() {
    for c in ["x += 1", "x[2] = 1", "print(y)", "a b = 3", "2x = 3", "end = 3", "for = 1", "x = y + 1", "x == 3 = 1"] { assert!(run(c).is_err(), "harus galat: {c}"); }
}
