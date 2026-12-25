use super::*;
use std::io::{Read, Write};
use std::sync::{Arc, Mutex};

/// Server Ollama tiruan: menjawab berurutan dan mencatat permintaan.
fn fake(replies: Vec<String>) -> (Config, Arc<Mutex<Vec<String>>>) {
    let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", l.local_addr().unwrap());
    let got = Arc::new(Mutex::new(vec![]));
    let g = got.clone();
    std::thread::spawn(move || for r in replies {
        let (mut s, _) = l.accept().unwrap();
        let mut b = vec![]; let mut t = [0u8; 65536];
        loop {
            let n = s.read(&mut t).unwrap(); b.extend(&t[..n]);
            let x = String::from_utf8_lossy(&b).into_owned();
            if let Some(i) = x.find("\r\n\r\n") { let len: usize = x.to_lowercase().split("content-length: ").nth(1).map_or(0, |v| v.split("\r\n").next().unwrap().parse().unwrap()); if b.len() >= x[..i].len() + 4 + len { break; } }
            if n == 0 { break; }
        }
        g.lock().unwrap().push(String::from_utf8_lossy(&b).into_owned());
        let body = json!({ "message": { "content": r } }).to_string();
        write!(s, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", body.len(), body).unwrap();
    });
    (Config { kind: "ollama".into(), url, model: "uji".into(), key: String::new() }, got)
}
fn opt(n: &str) -> Options { let root = std::env::temp_dir().join(format!("axiro_assist_{n}_{}", std::process::id())); let _ = std::fs::remove_dir_all(&root); Options { root, seconds: 5.0, ..Default::default() } }
const PLAN: &str = r#"{"plan":["hitung"],"checks":["angka"],"functions":["linsolve","ode45"]}"#;
const YES: &str = r#"{"ok":true,"reason":"sesuai"}"#;

#[test]
fn samples_run() { let o = opt("s"); for (n, c) in SAMPLES { let d = work_dir(&o.root).unwrap(); let t = trial(c, &d, 20.0); assert!(t.error.is_none() && t.notes.is_empty(), "{n}: {:?} {:?}", t.error, t.notes); } }
#[test]
fn error_is_fed_back_then_solved() {
    let (c, got) = fake(vec![PLAN.into(), "```axiro\nx = linsolv([2, 0; 0, 4], [2; 8])\nprint(tidak_ada_sama_sekali)\n```".into(), "```\nx = linsolve([2, 0; 0, 4], [2; 8])\nprint(\"x\", x)\n```".into(), YES.into()]);
    let r = run("selesaikan sistem linear", c, &opt("a")).unwrap();
    assert_eq!((r.status, r.rounds), ("done", 2), "{:?}", r.log);
    assert!(r.trial.output.contains("2.000000") && r.folder.join("program.axr").is_file());
    let g = got.lock().unwrap();
    assert!(g[1].contains("linsolve(A, b)"), "penjelasan fungsi harus ikut");
    assert!(g[2].contains("Gagal:") && g[3].contains("Keluaran sebenarnya"));
}
#[test]
fn reviewer_cannot_be_talked_into_nan_or_silence() {
    let (c, _) = fake(vec![PLAN.into(), "```\nx = 0/0\nprint(x)\n```".into(), YES.into(), "```\nx = 1\n```".into(), YES.into()]);
    let mut o = opt("b"); o.steps = 2;
    let r = run("hitung", c, &o).unwrap();
    assert_eq!(r.status, "unverified", "{:?}", r.log);
}
#[test]
fn never_ran_is_failed() {
    let (c, _) = fake(vec![PLAN.into(), "```\nprint(zzz_qqq)\n```".into()]);
    let mut o = opt("c"); o.steps = 1;
    assert_eq!(run("hitung", c, &o).unwrap().status, "failed");
}
#[test]
fn fence_keeps_programs_inside_the_folder() {
    let o = opt("d"); let d = work_dir(&o.root).unwrap();
    std::fs::write(o.root.join("rahasia.csv"), "1,2").unwrap();
    for c in ["x = load_csv(\"../rahasia.csv\")\nprint(x)", "x = load_csv(\"/etc/passwd\")\nprint(x)", "save_csv(\"C:\\\\x.csv\", [1, 2; 3, 4])", "save_array(\"../x.axa\", [1, 2])", "import \"../a.axr\"\nprint(1)", "modbus_write(\"127.0.0.1\", 502, 1, 0, 1)", "rt_start(10)", "x = assist(\"lagi\")", "model M\n    var x in 0..1\n    max x\nend\ns = solve(M, \"gurobi\")", "model M\n    var x in 0..1\n    max x\nend\ns = solve(M, \"best\")"] {
        let t = trial(c, &d, 5.0); assert!(t.error.as_ref().is_some_and(|e| e.contains("assist")), "lolos: {c}\n{:?} {}", t.error, t.output);
    }
    assert!(!o.root.join("x.axa").exists());
    let t = trial("save_csv(\"a.csv\", [1, 2; 3, 4])\nprint(load_csv(\"a.csv\"))", &d, 5.0);
    assert!(t.error.is_none() && d.join("a.csv").is_file() && !Path::new("a.csv").exists(), "{:?}", t.error);
    assert!(!crate::guard::on());
}
#[test]
fn endless_programs_stop() {
    let o = opt("e"); let d = work_dir(&o.root).unwrap(); let t0 = Instant::now();
    for c in ["x = 1\nwhile x > 0\n    x += 1\nend", "for i in 0..1000000000000\n    y = i\nend"] { assert!(trial(c, &d, 0.5).error.unwrap().contains("batas waktu")); }
    assert!(t0.elapsed().as_secs() < 5);
}
#[test]
fn no_model_is_explained() {
    let c = Config { url: "http://127.0.0.1:9".into(), ..Default::default() };
    let e = run("x", c, &opt("f")).err().unwrap();
    assert!(e.contains("ollama pull") && e.contains("model bahasa"), "{e}");
}
#[test]
fn online_place_is_named() { let c = Config { kind: "openai".into(), url: "https://api.contoh.com/v1".into(), ..Default::default() }; assert!(c.place().contains("api.contoh.com") && c.place().contains("are sent")); }
