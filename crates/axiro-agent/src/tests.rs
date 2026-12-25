use super::*;
fn fix(code: &str) -> Proposal { let e = doctor::check(code).expect_err("contoh harus salah"); diagnose(code, &e, None).unwrap() }

#[test]
fn rules_repair_common_mistakes() {
    for (bad, want) in [
        ("let total = 3\nprint(totl)\n", "print(total)"),
        ("let x = [1,2,3\nprint(x)\n", "let x = [1,2,3]"),
        ("let x = 3\nif x > 2:\n    print(\"a\")\nelif x == 1:\n    print(\"b\")\nend\n", "orif x == 1"),
        ("for i in 0..3\n    print(i)\n", "end"),
        ("for i in range(3):\n    print(i)\nend\n", "for i in 0..3"),
        ("let x = 3\nwhile x > 0 && x < 9\n    x -= 1\nend\n", "x > 0 & x < 9"),
        ("def f(x):\n    return x ** 2\nend\nprint(f(2))\n", "fn f(x)"),
        ("total = 5\ntotl += 1\nprint(total)\n", "total += 1"),
        ("jumlah = 5\nprint(jumlh)\n", "print(jumlah)"),
        ("model P\n    var x >= 0\n    max x\n    x =< 4\nend\nprint(solve(P).obj)\n", "x <= 4"),
        ("for i in 0..3\n    break\nend\n", "stop"),
    ] {
        let p = fix(bad);
        assert!(p.compiles, "{bad}\n-> {:?}\n{:?}", p.fixed, p.remaining);
        assert!(p.fixed.as_ref().unwrap().contains(want), "{bad}\n-> {}", p.fixed.unwrap());
        assert_eq!(p.source, "rules");
    }
}
#[test]
fn missing_end_follows_indentation() {
    let p = fix("for i in 0..3\n    if i == 1\n        print(i)\n    print(\"luar\")\nend\n");
    assert_eq!(p.fixed.unwrap(), "for i in 0..3\n    if i == 1\n        print(i)\n    end\n    print(\"luar\")\nend\n");
}
#[test]
fn unknown_library_function_is_renamed() {
    let p = diagnose("print(sine(3))\n", "Baris 1: Fungsi library 'sine' tidak terdaftar", None).unwrap();
    assert_eq!(p.fixed.unwrap(), "print(sin(3))\n");
}
#[test]
fn strings_and_comments_are_left_alone() {
    let p = fix("print(\"a && b\") // x ** 2\nlet y = 2 ** 3\n");
    let f = p.fixed.unwrap();
    assert!(f.contains("\"a && b\"") && f.contains("// x ** 2") && f.contains("2 ^ 3"), "{f}");
}
#[test]
fn runtime_errors_are_explained_not_guessed() {
    let p = diagnose("let A = zeros(3, 3)\nprint(A[3, 0])\n", "Baris 2: indeks [3, 0] di luar ukuran 3x3 (indeks mulai dari 0)", None).unwrap();
    assert!(p.fixed.is_none() && p.explanation.contains("mulai dari 0"));
}
#[test]
fn edits_are_validated() {
    let c = "a\nb\nc\n";
    assert_eq!(apply(c, &json!([{"start": 2, "end": 2, "text": "x\ny"}])).unwrap(), "a\nx\ny\nc\n");
    assert_eq!(apply(c, &json!([{"start": 2, "end": 1, "text": "baru"}])).unwrap(), "a\nbaru\nb\nc\n");
    assert!(apply(c, &json!([{"start": 2, "end": 9, "text": ""}])).is_err());
    assert!(apply(c, &json!([{"start": 1, "end": 2, "text": ""}, {"start": 2, "end": 3, "text": ""}])).is_err());
}
/// Server tiruan berformat Ollama: usulan pertama sengaja salah, yang kedua benar.
#[test]
fn llm_answer_is_checked_and_retried() {
    use std::io::{Read, Write};
    let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = l.local_addr().unwrap().port();
    let h = std::thread::spawn(move || {
        let mut seen = vec![];
        for text in ["print(((", "print(1)"] {
            let (mut s, _) = l.accept().unwrap();
            let mut b = vec![]; let mut t = [0u8; 4096];
            loop { let n = s.read(&mut t).unwrap(); b.extend(&t[..n]); let q = String::from_utf8_lossy(&b).to_string(); if let Some(i) = q.find("\r\n\r\n") { let len: usize = q.lines().find_map(|l| l.to_lowercase().strip_prefix("content-length: ").map(|v| v.trim().parse().unwrap())).unwrap(); if b.len() >= i + 4 + len { break; } } }
            seen.push(String::from_utf8_lossy(&b).to_string());
            let a = json!({"diagnosis": "d", "explanation": "e", "edits": [{"start": 1, "end": 1, "text": text}]}).to_string();
            let r = json!({"message": {"content": a}}).to_string();
            write!(s, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", r.len(), r).unwrap();
        }
        seen
    });
    let c = Config { kind: "ollama".into(), url: format!("http://127.0.0.1:{port}"), model: "uji".into(), key: String::new() };
    let code = "@@ ??\n";
    let p = diagnose(code, &doctor::check(code).unwrap_err(), Some(&c)).unwrap();
    assert!(p.compiles && p.source == "llm" && p.fixed.as_deref() == Some("print(1)\n"), "{p:?}");
    let s = h.join().unwrap();
    assert!(s[0].contains("\"format\"") && s[1].contains("masih gagal"));
}
#[test]
fn plain_http_to_other_hosts_is_refused() {
    let c = Config { url: "http://contoh.com".into(), model: "x".into(), ..Default::default() };
    assert!(llm::chat(&c, "", "", None).unwrap_err().contains("https"));
}
