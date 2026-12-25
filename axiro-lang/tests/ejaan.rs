//! Ejaan AXIRO dan ejaan lama harus menghasilkan program yang sama persis.
use axiro::bytecode::{BytecodeCompiler, BytecodeProgram, BytecodeVM};
use axiro::front::{core, modern, restore};
fn sig(p: &BytecodeProgram) -> String { format!("{:?}{:?}{}", p.instructions, p.constants, p.num_locals) }
fn run(c: &str) -> Result<Vec<String>, String> { let p = BytecodeCompiler::compile(c)?; let mut v = BytecodeVM::new(); v.run(&p)?; Ok(v.output_log) }
fn files(d: &std::path::Path, o: &mut Vec<std::path::PathBuf>) { for e in std::fs::read_dir(d).unwrap().flatten() { let p = e.path(); if p.is_dir() { files(&p, o) } else if p.extension().is_some_and(|e| e == "axr") { o.push(p) } } }

#[test]
fn both_spellings_are_the_same_program() {
    let mut v = vec![]; files(std::path::Path::new("examples"), &mut v);
    if let Ok(d) = std::env::var("AXIRO_UJI") { files(std::path::Path::new(&d), &mut v); }
    assert!(v.len() > 25);
    let home = std::env::current_dir().unwrap();
    for f in v.iter().map(|f| home.join(f)) {
        std::env::set_current_dir(f.parent().unwrap()).unwrap();
        let s = std::fs::read_to_string(&f).unwrap();
        let (a, m) = (core(&s), modern(&s));
        let (x, y) = (BytecodeCompiler::compile(&a).unwrap_or_else(|e| panic!("{f:?} inti: {e}")), BytecodeCompiler::compile(&m).unwrap_or_else(|e| panic!("{f:?} baru: {e}\n{m}")));
        assert_eq!(sig(&x), sig(&y), "{f:?}");
        assert_eq!(s.lines().count(), m.lines().count());
        for (a, b) in modern(&m).lines().zip(m.lines()) { assert_eq!(a, b, "{f:?} harus tetap"); }
        assert!(y.warnings.is_empty(), "{f:?} {:?}", y.warnings);
    }
    std::env::set_current_dir(home).unwrap();
}
#[test]
fn new_spelling_runs() {
    let c = "func luas(p, l)\n    return p * l\nend\nx = spread(0, 1, 5)\nprint(luas(2, 3), x[last])\nfor i from 1 until 4\n    if i == 2\n        skip\n    end\n    print(i)\nend\nclass Titik\n    func init(this, x)\n        this.x = x\n    end\n    @field\n    func dobel(this)\n        return this.x * 2\n    end\n    @dobel.change\n    func dobel(this, v)\n        this.x = v / 2\n    end\n    func on_add(this, o)\n        return Titik(this.x + o.x)\n    end\n    func on_str(this)\n        return \"T\" + this.x\n    end\n    @plain\n    func nol()\n        return 0\n    end\nend\nclass Anak(Titik)\n    func init(this, x)\n        base().init(x + 1)\n    end\nend\na = Titik(1) + Anak(2)\nprint(a)\nprint(a.dobel, Titik.nol())\na.dobel = 10\nprint(a.x)";
    assert_eq!(run(c).unwrap(), ["6 1", "1", "3", "T4", "8 0", "5"]);
}
#[test]
fn old_names_stay_free() {
    // Kata baru bukan kata terlarang: program lama boleh memakainya sebagai nama
    for (c, w) in [("last = 1\nx = [5, 6, 7]\nprint(x[last])", "6"), ("this = 3\nbase = 4\ninit = 5\nprint(this + base + init)", "12"), ("fn spread(a, b, c)\n    return a + b + c\nend\nprint(spread(1, 2, 3))", "6"), ("print(\"fn self end [end] ode45(\")", "fn self end [end] ode45("), ("from = 2\nuntil = 3\nfor i in from..until\n    print(i)\nend", "2")] {
        assert_eq!(run(c).unwrap().last().unwrap(), w, "{c}"); assert_eq!(run(&modern(c)).unwrap().last().unwrap(), w, "{}", modern(c));
    }
}
#[test]
fn error_lines_do_not_move() { let e = run("func f(x)\n    return x\nend\nfor i from 0 until 2\n    print(zzz)\nend").unwrap_err(); assert!(e.contains("Baris 5"), "{e}"); }
#[test]
fn repairs_keep_the_writer_spelling() {
    let o = "func f(x)\n    return x[last]\nend\nfor i from 0 until 2:\n    print(i)\nend\n";
    let f = core(o).replace("2:", "2");
    assert_eq!(restore(o, &f), o.replace("from 0 until 2:", "in 0..2"));
    let o = "func f(x)\n    return x\nend\nfor i from 0 until 2\n    print(i)\n"; assert_eq!(restore(o, &format!("{}end\n", core(o))), format!("{o}end\n"));
}
