//! Ejaan AXIRO. Ejaan baru diterjemahkan ke bentuk inti baris demi baris, jadi nomor baris galat tidak bergeser
//! dan program dengan ejaan lama tetap berjalan sama. [`modern`] melakukan kebalikannya.

/// (ejaan AXIRO, nama inti) untuk fungsi yang namanya khas MATLAB/Julia/NumPy.
pub const FUNCS: &[(&str, &str)] = &[("spread", "linspace"), ("solve_ode", "ode45"), ("solve_ode_stiff", "ode_stiff"), ("join_cols", "hcat"), ("join_rows", "vcat"), ("identity", "eye"), ("fit_poly", "polyfit"), ("eval_poly", "polyval")];
pub fn canonical(n: &str) -> &str { FUNCS.iter().find(|f| f.0 == n).map_or(n, |f| f.1) }
/// Ganti nama inti dengan ejaan AXIRO pada teks bantuan.
pub fn spell(t: &str) -> String { FUNCS.iter().fold(t.to_string(), |s, (a, b)| calls(&s, b, a)) }

const TAGS: &[(&str, &str)] = &[("@field", "@property"), ("@shared", "@classmethod"), ("@plain", "@staticmethod")];

fn is_w(c: char) -> bool { c.is_alphanumeric() || c == '_' }
/// Potong baris menjadi (teks, apakah kode). Teks dalam kutip dan komentar bukan kode.
fn parts(l: &str) -> Vec<(&str, bool)> {
    let (mut o, mut st, mut q) = (vec![], 0, false);
    let b = l.as_bytes();
    for i in 0..b.len() {
        if b[i] == b'"' { if q { o.push((&l[st..=i], false)); st = i + 1; } else { o.push((&l[st..i], true)); st = i; } q = !q; }
        else if !q && b[i] == b'/' && b.get(i + 1) == Some(&b'/') { o.push((&l[st..i], true)); o.push((&l[i..], false)); return o; }
    }
    o.push((&l[st..], !q));
    o
}
fn map(l: &str, mut f: impl FnMut(&str) -> String) -> String { parts(l).into_iter().map(|(t, k)| if k { f(t) } else { t.to_string() }).collect() }
/// Ganti kata utuh. `ok(sebelum, sesudah)` memutuskan tiap kemunculan.
fn words(t: &str, a: &str, b: &str, ok: impl Fn(&str, &str) -> bool) -> String {
    let (mut o, mut i) = (String::new(), 0);
    while let Some(k) = t[i..].find(a) {
        let (s, e) = (i + k, i + k + a.len());
        let hit = !t[..s].chars().next_back().is_some_and(is_w) && !t[e..].chars().next().is_some_and(is_w) && ok(&t[..s], &t[e..]);
        o += &t[i..s]; o += if hit { b } else { a }; i = e;
    }
    o + &t[i..]
}
fn calls(t: &str, a: &str, b: &str) -> String { words(t, a, b, |p, n| !p.ends_with('.') && n.starts_with('(')) }
fn has_word(src: &str, w: &str) -> bool { src.lines().any(|l| parts(l).iter().any(|(t, k)| *k && words(t, w, "\0", |_, _| true).contains('\0'))) }
/// Ganti kata di dalam kurung siku saja (indeks).
fn index(l: &str, a: &str, b: &str) -> String {
    let mut d = 0i32;
    map(l, |t| {
        let (mut o, mut st) = (String::new(), 0);
        for (i, c) in t.char_indices() {
            if c == '[' || c == ']' { let s = &t[st..i]; o += &if d > 0 { words(s, a, b, |_, _| true) } else { s.to_string() }; o.push(c); st = i + 1; d += if c == '[' { 1 } else { -1 }; }
        }
        let s = &t[st..]; o + &if d > 0 { words(s, a, b, |_, _| true) } else { s.to_string() }
    })
}
/// Posisi `pat` di luar kurung dan kutip.
fn top(t: &str, pat: &str) -> Option<usize> {
    let (mut d, mut q) = (0i32, false);
    for (i, c) in t.char_indices() {
        match c { '"' => q = !q, '(' | '[' if !q => d += 1, ')' | ']' if !q => d -= 1, _ => {} }
        if d == 0 && !q && t[i..].starts_with(pat) { return Some(i); }
    }
    None
}
/// `i < n`, `a <= i < b`, `a <= i <= b` menjadi (nama, awal, akhir tak ikut).
fn bounds(r: &str) -> Option<(String, String, String)> {
    let r = r.trim();
    if r.contains(" in ") { return None; }
    let (lo, rest) = match top(r, "<=") { Some(i) if !(is_name(r[..i].trim()) && top(&r[i + 2..], "<").is_none()) => (r[..i].trim(), &r[i + 2..]), _ => ("0", r) };
    let i = top(rest, "<")?;
    let (v, h) = (rest[..i].trim(), &rest[i + 1..]);
    if !is_name(v) || lo.is_empty() { return None; }
    let h = match h.strip_prefix('=') { Some(h) => match h.trim().parse::<i64>() { Ok(k) => (k + 1).to_string(), _ => format!("{} + 1", h.trim()) }, None => h.trim().to_string() };
    (!h.is_empty()).then(|| (v.to_string(), lo.to_string(), h))
}
fn is_name(s: &str) -> bool { s.chars().next().is_some_and(|c| c.is_alphabetic() || c == '_') && s.chars().all(is_w) }
fn code_len(l: &str) -> usize { match parts(l).last() { Some((t, false)) if t.starts_with("//") => l.len() - t.len(), _ => l.len() } }
/// Metode khusus: `init`, `on_add`, ... dengan `__init__`, `__add__`, ...
fn method(n: &str, up: bool) -> Option<String> {
    if up { return if n == "init" { Some("__init__".into()) } else { n.strip_prefix("on_").filter(|r| !r.is_empty()).map(|r| format!("__{r}__")) }; }
    let r = n.strip_prefix("__")?.strip_suffix("__").filter(|r| !r.is_empty())?;
    Some(if r == "init" { "init".into() } else { format!("on_{r}") })
}

fn turn(src: &str, up: bool) -> String {
    let (kw, me, sup, last) = if up { (("func ", "fn "), ("this", "self"), ("base", "super"), ("last", "end")) } else { (("fn ", "func "), ("self", "this"), ("super", "base"), ("end", "last")) };
    // Nama yang dipakai program sendiri tidak disentuh
    let use_last = !has_word(src, "last") || up && !src.lines().any(|l| { let t = l.trim(); t.starts_with("last ") || t.starts_with("last=") || t.starts_with("let last") || t.starts_with("for last ") || t.starts_with("var last") || (t.starts_with("fn ") || t.starts_with("func ")) && has_word(t, "last") });
    let use_me = up || !has_word(src, "this");
    let use_sup = up || !has_word(src, "base");
    let funcs: Vec<(&str, &str)> = if up { vec![] } else { FUNCS.iter().filter(|f| !has_word(src, f.0) && !src.contains(&format!("fn {}(", f.1)) && !src.contains(&format!("func {}(", f.1))).map(|f| (f.1, f.0)).collect() };
    let (mut inside, mut model) = (false, false);
    let mut out: Vec<String> = Vec::new();
    for raw in src.lines() {
        let n = code_len(raw);
        let (code, rem) = raw.split_at(n);
        let pad = &code[..code.len() - code.trim_start().len()];
        let mut t = code[pad.len()..].to_string();
        let was_model = model;
        if t.starts_with("model ") && !t.contains('=') { model = true; } else if model && t.trim_end() == "end" { model = false; }
        if t.starts_with('@') { for (a, b) in TAGS { let (a, b) = if up { (a, b) } else { (b, a) }; if t.trim_end() == *a { t = t.replacen(a, b, 1); } } let (a, b) = if up { (".change", ".setter") } else { (".setter", ".change") }; if let Some(p) = t.trim_end().strip_suffix(a) { t = format!("{p}{b}"); } }
        if let Some(r) = t.strip_prefix(kw.0).filter(|r| { let n = r.trim_start(); n.find('(').is_some_and(|i| i > 0 && n[..i].trim().chars().all(is_w)) }) {
            let i = r.find('(').unwrap();
            let (name, args) = (r[..i].trim(), &r[i..]);
            inside = args[1..].split([',', ')']).next().unwrap_or("").trim() == me.0;
            let name = if inside && use_me { method(name, up).unwrap_or(name.into()) } else { name.into() };
            t = format!("{}{name}{args}", kw.1);
        } else if t.starts_with("class ") { inside = false; }
        if inside && use_me { t = map(&t, |s| words(s, me.0, me.1, |p, _| !p.ends_with('.'))); }
        if inside && use_sup {
            t = map(&t, |s| {
                let mut o = words(s, sup.0, sup.1, |_, n| n.starts_with("()."));
                let k = format!("{}().", sup.1);
                if let Some(i) = o.find(&k) { let j = i + k.len(); let m: String = o[j..].chars().take_while(|c| is_w(*c)).collect(); if let Some(v) = method(&m, up) { o.replace_range(j..j + m.len(), &v); } }
                o
            });
        }
        // Kata kendali: `else if`, `break`, `continue`; ejaan lama `orif`, `stop`, `skip` tetap diterima
        if !was_model {
            let body = t.trim_end();
            let tail = t[body.len()..].to_string();
            let (els, words) = if up { (("else if ", "orif "), [("break", "stop"), ("continue", "skip")]) } else { (("orif ", "else if "), [("stop", "break"), ("skip", "continue")]) };
            if let Some(r) = body.strip_prefix(els.0) { t = format!("{}{r}{tail}", els.1); }
            else if let Some(w) = words.iter().find(|w| w.0 == body) { t = format!("{}{tail}", w.1); }
        }
        if let Some(r) = t.strip_prefix("for ").filter(|_| !was_model) {
            let e = t.trim_end().len();
            let tail = t[e..].to_string();
            let old = r.split_once(" from ").filter(|(v, _)| v.trim().chars().all(is_w)).and_then(|(v, r)| top(r, " until ").map(|i| (v.trim().to_string(), r[..i].trim().to_string(), r[i + 7..].trim().to_string())));
            let dots = r.split_once(" in ").and_then(|(v, r)| top(r, "..").map(|i| (v.trim().to_string(), r[..i].trim().to_string(), r[i + 2..].trim().to_string())));
            if up { if let Some((v, a, b)) = old.or_else(|| bounds(r)) { t = format!("for {v} in {a}..{b}{tail}"); } }
            else if let (Some((v, a, b)), None) = (old.or_else(|| bounds(r)), dots) { t = format!("for {v} in {a}..{b}{tail}"); }
        }
        if use_last && !was_model { t = index(&t, last.0, last.1); }
        if !was_model { for (a, b) in &funcs { t = map(&t, |s| calls(s, a, b)); } }
        if !up && t.trim() == "look \"matlab\"" { t = t.replace("matlab", "classic"); }
        out.push(format!("{pad}{t}{rem}"));
    }
    let mut s = out.join("\n");
    if src.ends_with('\n') { s.push('\n'); }
    s
}
/// Ejaan apa pun menjadi bentuk inti.
pub fn core(src: &str) -> String {
    // Lambang di papan tulis dan padanannya di papan ketik
    if !src.is_ascii() { let s: Vec<String> = src.lines().map(|l| map(l, |t| SIGNS.iter().fold(t.to_string(), |t, (a, b)| t.replace(a, b)))).collect(); let mut s = s.join("\n"); if src.ends_with('\n') { s.push('\n'); } return turn(&s, true); }
    turn(src, true)
}
const SIGNS: &[(&str, &str)] = &[("≤", "<="), ("≥", ">="), ("≠", "!="), ("·", "*"), ("×", "*"), ("−", "-"), ("²", "^2"), ("³", "^3")];
/// Bentuk inti atau ejaan lama menjadi ejaan AXIRO.
pub fn modern(src: &str) -> String { turn(src, false) }

/// Kembalikan perbaikan pada bentuk inti ke ejaan yang dipakai penulisnya; baris yang tidak berubah tetap persis sama.
pub fn restore(orig: &str, fixed: &str) -> String {
    let c = core(orig);
    if c == orig { return fixed.to_string(); }
    let (o, c, f, m): (Vec<&str>, Vec<&str>, Vec<&str>, String) = (orig.lines().collect(), c.lines().collect(), fixed.lines().collect(), modern(fixed));
    let m: Vec<&str> = m.lines().collect();
    let (mut j, mut out) = (0, vec![]);
    for (i, l) in f.iter().enumerate() {
        if c.get(j) == Some(l) { out.push(o[j]); j += 1; }
        else { out.push(m[i]); if f.len() - i <= c.len().saturating_sub(j) || f.get(i + 1).is_some_and(|n| c.get(j + 1) == Some(n) && c.get(j) != Some(n)) { j += 1; } }
    }
    let mut s = out.join("\n");
    if fixed.ends_with('\n') { s.push('\n'); }
    s
}
