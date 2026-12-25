//! Code Doctor tahap 1: aturan pasti. Setiap usulan harus lolos kompilator, atau paling sedikit
//! memindahkan galat ke baris yang lebih jauh, sebelum ditawarkan. Program tidak pernah dijalankan di sini.

use crate::bytecode::{BytecodeCompiler, BytecodeVM};

pub fn check(code: &str) -> Result<(), String> {
    // Kompilator tidak boleh menjatuhkan Studio pada teks yang aneh
    std::panic::catch_unwind(|| BytecodeCompiler::compile(code).map(|_| ())).unwrap_or_else(|_| Err("kompilator berhenti pada teks ini".into()))
}
/// "Baris 7: ..." -> 7
pub fn line_of(e: &str) -> Option<usize> { let i = e.find("Baris ")? + 6; let d: String = e[i..].chars().take_while(|c| c.is_ascii_digit()).collect(); d.parse().ok() }
/// Galat di dalam blok model menyebut baris sebenarnya: "model P, baris 5: ..."
pub fn deep_line(e: &str) -> Option<usize> { e.find(", baris ").and_then(|i| e[i + 8..].chars().take_while(|c| c.is_ascii_digit()).collect::<String>().parse().ok()).or_else(|| line_of(e)) }

const WORDS: &[&str] = &["system", "state", "input", "output", "sample", "fuzzy", "diagram", "blocks", "rule", "grid", "symmetric", "unit", "start", "bus", "load", "transformer", "shunt", "machine", "exciter", "governor", "stabilizer", "converter", "fault", "trip", "close", "loadstep", "let", "print", "if", "orif", "else", "end", "while", "for", "in", "fn", "return", "stop", "skip", "import", "class", "model", "figure", "table", "prod", "true", "false", "pi", "inf",
    "sqrt", "sin", "cos", "tan", "exp", "log", "abs", "tensor", "randn", "relu", "sigmoid", "param", "grad", "backward", "zero_tape", "mse", "item", "seed", "plot", "clock_ms", "solve", "analyze", "len", "sum", "mean", "max", "min", "zeros", "ones", "eye", "shape", "transpose", "inv", "det", "linspace", "round", "floor", "ceil", "pow", "text", "std", "norm", "median", "variance", "sort", "cumsum", "reshape", "minimize", "integrate", "ode45", "numel", "ndims", "load_csv", "save_csv"];
/// Nama dari bahasa lain yang jarak hurufnya terlalu jauh untuk ditebak
const ALIAS: &[(&str, &str)] = &[("sine", "sin"), ("cosine", "cos"), ("ln", "log"), ("length", "len"), ("size", "shape"), ("avg", "mean"), ("average", "mean"), ("disp", "print"), ("printf", "print"), ("println", "print"), ("console.log", "print"), ("fprintf", "print"), ("arange", "linspace"), ("unit_matrix", "eye"), ("inverse", "inv"), ("quad", "integrate"), ("var", "variance"), ("absolute", "abs"), ("math.sqrt", "sqrt"), ("rand", "rand_uniform"), ("matmul", "cpu_matmul")];

fn dist(a: &str, b: &str) -> usize {
    let (a, b): (Vec<char>, Vec<char>) = (a.to_lowercase().chars().collect(), b.to_lowercase().chars().collect());
    let w = b.len() + 1;
    let mut d = vec![0; (a.len() + 1) * w];
    for i in 0..=a.len() { d[i * w] = i; }
    for j in 0..w { d[j] = j; }
    for i in 1..=a.len() { for j in 1..w {
        let c = (a[i - 1] != b[j - 1]) as usize;
        let mut v = (d[(i - 1) * w + j] + 1).min(d[i * w + j - 1] + 1).min(d[(i - 1) * w + j - 1] + c);
        if i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1] { v = v.min(d[(i - 2) * w + j - 2] + 1); }
        d[i * w + j] = v;
    } }
    d[a.len() * w + b.len()]
}
fn is_w(c: char) -> bool { c.is_alphanumeric() || c == '_' }
/// Ganti kata utuh di luar teks bertanda kutip dan komentar.
fn swap(line: &str, from: &str, to: &str) -> String { outside(line, |s| { let mut o = String::new(); let mut r = s; while let Some(i) = r.find(from) { let e = i + from.len(); let ok = !(r[..i].chars().next_back().or(o.chars().next_back()).is_some_and(is_w) && from.starts_with(is_w)) && !(r[e..].chars().next().is_some_and(is_w) && from.ends_with(is_w)); o += &r[..i]; o += if ok { to } else { from }; r = &r[e..]; } o + r }) }
fn outside(line: &str, f: impl Fn(&str) -> String) -> String {
    let (mut o, mut seg, mut q) = (String::new(), String::new(), false);
    let mut it = line.char_indices().peekable();
    while let Some((i, c)) = it.next() {
        if !q && c == '/' && line[i..].starts_with("//") { return o + &f(&seg) + &line[i..]; }
        if c == '"' { if q { o += &seg; o.push('"'); } else { o += &f(&seg); o.push('"'); } seg.clear(); q = !q; continue; }
        seg.push(c);
    }
    if q { o + &seg } else { o + &f(&seg) }
}
fn quoted(e: &str) -> Option<&str> { let i = e.find('\'')?; let j = e[i + 1..].find('\'')?; Some(&e[i + 1..i + 1 + j]) }

struct Cand { code: String, why: String }

fn names(code: &str) -> Vec<String> {
    let mut v = vec![];
    for l in code.lines() {
        let l = l.trim();
        for p in ["let ", "for ", "fn ", "class ", "model "] { if let Some(r) = l.strip_prefix(p) { let n: String = r.trim().chars().take_while(|c| is_w(*c)).collect(); if !n.is_empty() { v.push(n); } if p == "fn " { if let (Some(a), Some(b)) = (r.find('('), r.find(')')) { if a < b { v.extend(r[a + 1..b].split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty())); } } } } }
    }
    // Pengisian tanpa `let`: x = ...
    for l in code.lines() { if let Some((n, r)) = l.split_once('=') { let n = n.trim(); if !r.starts_with('=') && n.chars().next().is_some_and(|c| c.is_alphabetic() || c == '_') && n.chars().all(is_w) { v.push(n.into()); } } }
    v.sort(); v.dedup(); v
}

/// Kebiasaan bahasa lain pada satu baris.
fn idioms(l: &str) -> Vec<(String, &'static str)> {
    let ind: String = l.chars().take_while(|c| c.is_whitespace()).collect();
    let t = l.trim();
    let mut o: Vec<(String, &'static str)> = vec![];
    let mut all = l.to_string();
    let mut why = vec![];
    let mut step = |n: String, w: &'static str, all: &mut String| if n != *all { *all = n; why.push(w); };
    if t.starts_with('#') { return vec![(format!("{ind}//{}", &t[1..]), "Komentar AXIRO diawali //, bukan #.")]; }
    let c = all.clone();
    if let Some(r) = c.trim().strip_prefix("else if ") { step(format!("{ind}orif {r}"), "Cabang lanjutan ditulis else if.", &mut all); }
    if let Some(r) = c.trim().strip_prefix("elif ").or(c.trim().strip_prefix("elseif ")) { step(format!("{ind}orif {r}"), "Cabang lanjutan ditulis else if.", &mut all); }
    if let Some(r) = c.trim().strip_prefix("def ").or(c.trim().strip_prefix("function ")) { step(format!("{ind}fn {r}"), "Fungsi ditulis dengan fn.", &mut all); }
    for (a, b, w) in [("&&", "&", "Operator dan ditulis &."), ("||", "|", "Operator atau ditulis |."), ("**", "^", "Pangkat ditulis ^."), ("=>", ">=", "Lebih besar atau sama dengan ditulis >=."), ("=<", "<=", "Lebih kecil atau sama dengan ditulis <=."), ("!==", "!=", "Tidak sama dengan ditulis !=."), ("===", "==", "Sama dengan ditulis ==.")] { let n = outside(&all, |s| s.replace(a, b)); step(n, w, &mut all); }
    for (a, b, w) in [("and", "&", "Operator dan ditulis &."), ("or", "|", "Operator atau ditulis |."), ("True", "true", "Nilai benar ditulis true."), ("False", "false", "Nilai salah ditulis false."), ("break", "stop", "Keluar perulangan ditulis stop."), ("continue", "skip", "Lanjut ke putaran berikutnya ditulis skip.")] { let n = swap(&all, a, b); step(n, w, &mut all); }
    for p in ["np.", "math.", "numpy."] { let n = outside(&all, |s| s.replace(p, "")); step(n, "Fungsi AXIRO dipanggil tanpa awalan modul.", &mut all); }
    if let (Some(i), true) = (all.find(" in range("), all.trim_start().starts_with("for ")) {
        let r = all[i + 10..].trim_end().trim_end_matches(':').trim_end();
        if let Some(r) = r.strip_suffix(')') { let a: Vec<&str> = r.split(',').map(str::trim).collect(); let n = match a[..] { [n] => Some(format!("{} in 0..{n}", &all[..i])), [a, b] => Some(format!("{} in {a}..{b}", &all[..i])), _ => None }; if let Some(n) = n { step(n, "Rentang perulangan ditulis awal..akhir.", &mut all); } }
    }
    let k = all.trim().split(|c: char| !is_w(c)).next().unwrap_or("").to_string();
    if ["if", "orif", "else", "while", "for", "fn", "class", "figure", "model"].contains(&k.as_str()) {
        let n = all.trim_end().trim_end_matches([':', '{']).trim_end().to_string(); step(n, "Baris pembuka blok tidak memakai titik dua atau kurung kurawal.", &mut all);
        let n = if k == "if" && all.trim_end().ends_with(" then") { all.trim_end().trim_end_matches("then").trim_end().to_string() } else { all.clone() }; step(n, "Kata then tidak dipakai.", &mut all);
        if ["if", "orif", "while"].contains(&k.as_str()) { let n = outside(&all, |s| { let b: Vec<char> = s.chars().collect(); let mut o = String::new(); for (i, c) in b.iter().enumerate() { o.push(*c); if *c == '=' && !(i > 0 && "=<>!".contains(b[i - 1])) && b.get(i + 1) != Some(&'=') { o.push('='); } } o }); step(n, "Perbandingan memakai ==, bukan =.", &mut all); }
    }
    if all.trim() == "}" { step(format!("{ind}end"), "Penutup blok ditulis end.", &mut all); }
    let n = if all.trim_end().ends_with(';') { all.trim_end().trim_end_matches(';').to_string() } else { all.clone() }; step(n, "Baris tidak diakhiri titik koma.", &mut all);
    let c = all.trim().to_string();
    for (s, r) in [("++", "+= 1"), ("--", "-= 1")] { if let Some(v) = c.strip_suffix(s) { if v.chars().all(is_w) && !v.is_empty() { step(format!("{ind}{v} {r}"), "Penambahan satu ditulis += 1.", &mut all); } } }
    if !all.contains('"') && all.matches('\'').count() >= 2 && all.matches('\'').count() % 2 == 0 { let n = all.replace('\'', "\""); step(n, "Teks memakai tanda kutip ganda.", &mut all); }
    if all != l { let w: &'static str = why[0]; o.push((all, w)); }
    o
}
fn balance(l: &str) -> Option<String> {
    let mut st = vec![];
    let mut bad = false;
    outside(l, |s| s.to_string());
    let mut q = false;
    let cut = l.find("//").filter(|i| l[..*i].matches('"').count() % 2 == 0).unwrap_or(l.len());
    for c in l[..cut].chars() { if c == '"' { q = !q; } if q { continue; } match c { '(' => st.push(')'), '[' => st.push(']'), ')' | ']' => if st.pop() != Some(c) { bad = true; }, _ => {} } }
    if bad || (st.is_empty() && !q) { return None; }
    let mut o = l[..cut].trim_end().to_string();
    if q { o.push('"'); }
    while let Some(c) = st.pop() { o.push(c); }
    if cut < l.len() { o += "  "; o += &l[cut..]; }
    Some(o)
}
/// Letak `end` yang hilang menurut lekukan.
fn add_end(code: &str) -> Vec<String> {
    let ls: Vec<&str> = code.lines().collect();
    let ind = |l: &str| l.chars().take_while(|c| c.is_whitespace()).map(|c| if c == '\t' { 4 } else { 1 }).sum::<usize>();
    let opens = |t: &str| ["if ", "while ", "for ", "fn ", "class ", "abstract class ", "figure", "scene", "model "].iter().any(|k| t.starts_with(k));
    let mut st: Vec<(usize, usize)> = vec![];
    let mut out = vec![];
    let put = |at: usize, pad: usize| { let mut v: Vec<String> = ls.iter().map(|s| s.to_string()).collect(); v.insert(at, format!("{}end", " ".repeat(pad))); v.join("\n") + "\n" };
    for (i, l) in ls.iter().enumerate() {
        let t = l.trim();
        if t.is_empty() || t.starts_with("//") { continue; }
        while let Some(&(p, _)) = st.last() {
            if ind(l) > p || t == "end" && ind(l) == p || ind(l) == p && ["else", "orif"].iter().any(|k| t.starts_with(k)) || t == "end" && ind(l) > p { break; }
            let mut at = i; while at > 0 && ls[at - 1].trim().is_empty() { at -= 1; }
            out.push(put(at, p)); st.pop();
        }
        if t == "end" { st.pop(); } else if opens(t) { st.push((ind(l), i)); }
    }
    let mut n = ls.len(); while n > 0 && ls[n - 1].trim().is_empty() { n -= 1; }
    out.push(put(n, st.last().map_or(0, |s| s.0)));
    out
}

fn candidates(code: &str, err: &str) -> Vec<Cand> {
    let mut ls: Vec<String> = code.lines().map(str::to_string).collect();
    let mut o = vec![];
    if err.contains("belum ditutup") { for c in add_end(code) { o.push(Cand { code: c, why: "Blok belum ditutup; ditambahkan end.".into() }); } }
    let Some(n) = deep_line(err).filter(|n| *n >= 1 && *n <= ls.len()) else { return o };
    let l = ls[n - 1].clone();
    let mut push = |new: String, why: String, ls: &mut Vec<String>| { if new == l { return; } ls[n - 1] = new; o.push(Cand { code: ls.join("\n") + "\n", why }); ls[n - 1] = l.clone(); };
    for (s, w) in idioms(&l) { if let Some(b) = balance(&s) { push(b, w.into(), &mut ls); } push(s, w.into(), &mut ls); }
    if let Some(b) = balance(&l) { push(b, "Kurung atau tanda kutip belum ditutup.".into(), &mut ls); }
    if let (Some(q), true) = (quoted(err), err.contains("gunakan '")) { if let Some(i) = err.find("gunakan '") { if let Some(r) = quoted(&err[i..]) { push(swap(&l, q, r), format!("Kata '{q}' ditulis '{r}' di AXIRO."), &mut ls); } } }
    if err.contains("belum punya nilai") {
        let nm = quoted(err).unwrap_or("");
        let near = names(code).into_iter().filter(|v| v != nm && dist(v, nm) <= 1 && nm.len() > 2).min_by_key(|v| dist(v, nm));
        if let Some(v) = near { push(swap(&l, nm, &v), format!("'{nm}' tampaknya salah ketik dari '{v}'."), &mut ls); }
    } else if err.contains("tidak dikenal") || err.contains("tidak terdaftar") {
        if let Some(q) = quoted(err) {
            // Ambil semua kata di potongan yang tidak dikenal
            let known: Vec<String> = names(code).into_iter().chain(WORDS.iter().map(|s| s.to_string())).collect();
            let ids: Vec<String> = q.split(|c: char| !is_w(c)).filter(|w| w.len() > 1 && !w.chars().next().unwrap().is_ascii_digit() && !known.iter().any(|k| k == w)).map(str::to_string).collect();
            for w in ids {
                if let Some(a) = ALIAS.iter().find(|a| a.0 == w) { push(swap(&l, &w, a.1), format!("Fungsi '{w}' bernama '{}' di AXIRO.", a.1), &mut ls); }
                let lim = if w.len() <= 3 { 1 } else { 2 };
                let mut c: Vec<(usize, String)> = known.iter().map(|k| (dist(&w, k), k.clone())).filter(|k| k.0 <= lim).collect();
                c.sort(); c.dedup();
                for (_, k) in c.into_iter().take(4) { push(swap(&l, &w, &k), format!("'{w}' tampaknya salah ketik dari '{k}'."), &mut ls); }
            }
        }
    }
    o
}
/// Fungsi pustaka baru dicari saat program berjalan, jadi nama yang tidak ada tidak terlihat oleh kompilator.
pub fn unknown_function(err: &str) -> Option<String> { err.contains("Fungsi library").then(|| quoted(err).map(str::to_string)).flatten() }

pub struct Fixed { pub code: String, pub notes: Vec<(usize, String)>, pub left: Option<String> }

/// Perbaiki sebanyak mungkin galat berurutan. `None` bila tidak ada satu pun usulan yang membantu.
pub fn repair(code: &str, err: &str) -> Option<Fixed> {
    // Aturan bekerja pada bentuk inti; hasilnya dikembalikan ke ejaan penulis
    let mut f = repair_core(&crate::front::core(code), err)?;
    f.code = crate::front::restore(code, &f.code);
    Some(f)
}
fn repair_core(code: &str, err: &str) -> Option<Fixed> {
    let mut cur = code.to_string();
    let mut notes: Vec<(usize, String)> = vec![];
    // Nama fungsi salah hanya muncul saat dijalankan; ganti lalu pastikan namanya memang ada
    if let Some(f) = unknown_function(err) {
        let vm = BytecodeVM::new();
        for c in candidates(&cur, err) {
            if check(&c.code).is_ok() && !c.code.lines().nth(line_of(err).unwrap_or(1).saturating_sub(1)).is_some_and(|l| l.contains(&format!("{f}("))) {
                let new = c.code.lines().nth(line_of(err).unwrap_or(1).saturating_sub(1)).unwrap_or("").to_string();
                let called = new.split('(').filter_map(|s| s.rsplit(|c: char| !is_w(c)).next()).filter(|s| !s.is_empty()).all(|n| vm.registry.contains(n) || WORDS.contains(&n) || code.contains(&format!("fn {n}")));
                if called { return Some(Fixed { code: c.code, notes: vec![(line_of(err).unwrap_or(1), c.why)], left: None }); }
            }
        }
        return None;
    }
    for _ in 0..40 {
        let Err(e) = check(&cur) else { break };
        let at = deep_line(&e).unwrap_or(usize::MAX);
        let mut best: Option<(usize, Cand)> = None;
        for c in candidates(&cur, &e) {
            let sc = match check(&c.code) { Ok(()) => usize::MAX, Err(q) => { let l = deep_line(&q).unwrap_or(usize::MAX - 1); if l > at && q != e { l } else { continue } } };
            if best.as_ref().map_or(true, |b| sc > b.0) { best = Some((sc, c)); }
            if sc == usize::MAX { break; }
        }
        let Some((_, c)) = best else { break };
        notes.push((if at == usize::MAX { 0 } else { at }, c.why));
        cur = c.code;
    }
    if notes.is_empty() { return None; }
    if !code.ends_with('\n') { while cur.ends_with('\n') { cur.pop(); } }
    let left = check(&cur).err();
    Some(Fixed { code: cur, notes, left })
}

/// Penjelasan pasti untuk galat saat program berjalan yang tidak dapat diperbaiki tanpa menebak maksud penulis.
pub fn explain(err: &str) -> Option<&'static str> {
    let has = |s: &str| err.contains(s);
    Some(if has("di luar ukuran") || has("di luar daftar") || has("tidak sah untuk array") { "Indeks AXIRO mulai dari 0, jadi elemen terakhir array berukuran n ada di n - 1 (atau tulis last). Rentang 0..n berhenti di n - 1." }
        else if has("untuk '@'") { "Pada A @ B, jumlah kolom A harus sama dengan jumlah baris B. Periksa ukurannya dengan print(shape(A), shape(B)); sering kali yang dibutuhkan transpose(B) atau perkalian elemen A * B." }
        else if has("ukuran tidak cocok") { "Operasi elemen membutuhkan ukuran yang sama, atau salah satu dimensinya 1. Periksa dengan print(shape(x))." }
        else if has("Gagal membaca CSV") || has("Gagal import") { "Berkas dicari di folder skrip. Simpan skrip di folder yang sama dengan datanya." }
        else if has("memori tidak cukup") { "Array ini lebih besar daripada memori yang tersedia. Tiap elemen memakan 8 bita." }
        else if has("batas hingga pada keduanya") { "Perkalian dua variabel keputusan diselesaikan dengan amplop McCormick, yang membutuhkan batas bawah dan atas: var x in 0..10." }
        else { return None })
}
