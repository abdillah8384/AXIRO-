//! Selisih baris (subbarisan bersama terpanjang) untuk panel sebelum/sesudah.
use serde::Serialize;

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct Row { pub kind: &'static str, pub a: Option<usize>, pub b: Option<usize>, pub old: String, pub new: String }

pub fn rows(a: &str, b: &str) -> Vec<Row> {
    let (a, b): (Vec<&str>, Vec<&str>) = (a.lines().collect(), b.lines().collect());
    let pre = a.iter().zip(&b).take_while(|(x, y)| x == y).count();
    let suf = a[pre..].iter().rev().zip(b[pre..].iter().rev()).take_while(|(x, y)| x == y).count();
    let (ma, mb) = (&a[pre..a.len() - suf], &b[pre..b.len() - suf]);
    let (n, m) = (ma.len(), mb.len());
    let mut t = vec![0u32; (n + 1) * (m + 1)];
    if n * m <= 25_000_000 { for i in (0..n).rev() { for j in (0..m).rev() { t[i * (m + 1) + j] = if ma[i] == mb[j] { t[(i + 1) * (m + 1) + j + 1] + 1 } else { t[(i + 1) * (m + 1) + j].max(t[i * (m + 1) + j + 1]) }; } } }
    let eq = |i: usize, j: usize| Row { kind: "same", a: Some(i + 1), b: Some(j + 1), old: a[i].into(), new: b[j].into() };
    let mut o: Vec<Row> = (0..pre).map(|i| eq(i, i)).collect();
    let (mut i, mut j) = (0, 0);
    let (mut del, mut ins): (Vec<usize>, Vec<usize>) = (vec![], vec![]);
    let flush = |del: &mut Vec<usize>, ins: &mut Vec<usize>, o: &mut Vec<Row>| {
        for k in 0..del.len().max(ins.len()) {
            let (p, q) = (del.get(k).copied(), ins.get(k).copied());
            o.push(Row { kind: match (p, q) { (Some(_), Some(_)) => "change", (Some(_), None) => "del", _ => "add" }, a: p.map(|v| v + 1), b: q.map(|v| v + 1), old: p.map(|v| a[v].to_string()).unwrap_or_default(), new: q.map(|v| b[v].to_string()).unwrap_or_default() });
        }
        del.clear(); ins.clear();
    };
    while i < n || j < m {
        if i < n && j < m && ma[i] == mb[j] { flush(&mut del, &mut ins, &mut o); o.push(eq(pre + i, pre + j)); i += 1; j += 1; }
        else if j >= m || (i < n && t[(i + 1) * (m + 1) + j] >= t[i * (m + 1) + j + 1]) { del.push(pre + i); i += 1; }
        else { ins.push(pre + j); j += 1; }
    }
    flush(&mut del, &mut ins, &mut o);
    for k in 0..suf { o.push(eq(a.len() - suf + k, b.len() - suf + k)); }
    o
}

pub fn unified(r: &[Row], ctx: usize) -> String {
    let hit: Vec<usize> = (0..r.len()).filter(|&i| r[i].kind != "same").collect();
    let mut o = String::new();
    let mut k = 0;
    while k < hit.len() {
        let st = hit[k].saturating_sub(ctx);
        let mut e = hit[k];
        while k < hit.len() && hit[k] <= e + 2 * ctx + 1 { e = hit[k]; k += 1; }
        let h = &r[st..(e + ctx + 1).min(r.len())];
        let (ca, cb) = (h.iter().filter(|x| x.a.is_some()).count(), h.iter().filter(|x| x.b.is_some()).count());
        let f = |g: fn(&Row) -> Option<usize>| h.iter().find_map(g).unwrap_or(0);
        o += &format!("@@ -{},{} +{},{} @@\n", f(|x| x.a), ca, f(|x| x.b), cb);
        let mut i = 0;
        while i < h.len() {
            if h[i].kind == "same" { o += &format!(" {}\n", h[i].old); i += 1; continue; }
            let j = (i..h.len()).find(|&j| h[j].kind == "same").unwrap_or(h.len());
            for x in &h[i..j] { if x.a.is_some() { o += &format!("-{}\n", x.old); } }
            for x in &h[i..j] { if x.b.is_some() { o += &format!("+{}\n", x.new); } }
            i = j;
        }
    }
    o
}
