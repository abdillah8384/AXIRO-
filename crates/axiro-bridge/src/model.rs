//! Model umum yang dikirim ke solver luar, dan penulis berkas MPS, LP, serta NL.
use std::fmt::Write;

/// Ekspresi nonlinear.
#[derive(Clone, Debug)]
pub enum Ex { Num(f64), Var(usize), Sum(Vec<Ex>), Mul(Box<Ex>, Box<Ex>), Div(Box<Ex>, Box<Ex>), Pow(Box<Ex>, Box<Ex>), Fun(&'static str, Box<Ex>) }

#[derive(Clone, Debug, Default)]
pub struct Row { pub lin: Vec<(usize, f64)>, /** suku kuadrat a * x_i * x_j */ pub quad: Vec<(usize, usize, f64)>, pub nl: Option<Ex>, pub lo: f64, pub hi: f64 }
/// min (atau max) c'x + c0 + kuadrat + nl
#[derive(Clone, Debug, Default)]
pub struct Model { pub lo: Vec<f64>, pub hi: Vec<f64>, pub int: Vec<bool>, pub obj: Row, pub c0: f64, pub rows: Vec<Row>, pub x0: Vec<f64>, /** kendala kuadratnya cembung */ pub convex: bool }

const INF: f64 = 1e20;
fn num(v: f64) -> String { if v.fract() == 0.0 && v.abs() < 1e15 { format!("{}", v as i64) } else { format!("{:e}", v) } }

impl Model {
    pub fn n(&self) -> usize { self.lo.len() }
    pub fn has_int(&self) -> bool { self.int.iter().any(|b| *b) }
    pub fn has_nl(&self) -> bool { self.obj.nl.is_some() || self.rows.iter().any(|r| r.nl.is_some()) }
    /// Buang variabel yang dikunci (lo == hi) dan baris yang menjadi kosong. Mengembalikan model kecil
    /// dan nomor asal tiap variabelnya; `None` bila ada baris kosong yang dilanggar.
    pub fn reduce(&self) -> Option<(Model, Vec<usize>)> {
        let keep: Vec<usize> = (0..self.n()).filter(|&j| self.lo[j] != self.hi[j]).collect();
        let mut pos = vec![usize::MAX; self.n()];
        for (k, &j) in keep.iter().enumerate() { pos[j] = k; }
        fn sub(e: &Ex, pos: &[usize], v: &[f64]) -> Ex {
            let b = |x: &Ex| Box::new(sub(x, pos, v));
            match e { Ex::Num(a) => Ex::Num(*a), Ex::Var(i) => if pos[*i] == usize::MAX { Ex::Num(v[*i]) } else { Ex::Var(pos[*i]) }, Ex::Sum(l) => Ex::Sum(l.iter().map(|x| sub(x, pos, v)).collect()), Ex::Mul(x, y) => Ex::Mul(b(x), b(y)), Ex::Div(x, y) => Ex::Div(b(x), b(y)), Ex::Pow(x, y) => Ex::Pow(b(x), b(y)), Ex::Fun(f, x) => Ex::Fun(f, b(x)) }
        }
        fn free(e: &Ex) -> bool { match e { Ex::Num(_) => false, Ex::Var(_) => true, Ex::Sum(l) => l.iter().any(free), Ex::Mul(x, y) | Ex::Div(x, y) | Ex::Pow(x, y) => free(x) || free(y), Ex::Fun(_, x) => free(x) } }
        // Baris baru dan konstanta yang pindah dari suku terkunci
        let row = |r: &Row| -> (Row, f64) {
            let (mut c, mut lin, mut quad) = (0.0, vec![], vec![]);
            for &(j, a) in &r.lin { if pos[j] == usize::MAX { c += a * self.lo[j]; } else { lin.push((pos[j], a)); } }
            for &(i, j, a) in &r.quad { match (pos[i], pos[j]) { (usize::MAX, usize::MAX) => c += a * self.lo[i] * self.lo[j], (usize::MAX, q) => lin.push((q, a * self.lo[i])), (p, usize::MAX) => lin.push((p, a * self.lo[j])), (p, q) => quad.push((p, q, a)) } }
            lin.sort_by_key(|t| t.0);
            let mut l: Vec<(usize, f64)> = Vec::with_capacity(lin.len());
            for (j, a) in lin { match l.last_mut() { Some(t) if t.0 == j => t.1 += a, _ => l.push((j, a)) } }
            (Row { lin: l, quad, nl: r.nl.as_ref().map(|e| sub(e, &pos, &self.lo)), lo: r.lo, hi: r.hi }, c)
        };
        let (obj, c) = row(&self.obj);
        let pick = |v: &[f64]| keep.iter().map(|&j| v[j]).collect::<Vec<f64>>();
        let mut m = Model { lo: pick(&self.lo), hi: pick(&self.hi), int: keep.iter().map(|&j| self.int[j]).collect(), obj, c0: self.c0 + c, rows: vec![], x0: if self.x0.len() == self.n() { pick(&self.x0) } else { vec![] }, convex: self.convex };
        for r in &self.rows {
            let (mut q, c) = row(r);
            if q.lo > -INF { q.lo -= c; }
            if q.hi < INF { q.hi -= c; }
            if q.lin.is_empty() && q.quad.is_empty() && !q.nl.as_ref().is_some_and(free) {
                if q.nl.is_none() { let t = 1e-6 * (1.0 + c.abs()); if q.lo > t || q.hi < -t { return None; } }
                continue;
            }
            m.rows.push(q);
        }
        Some((m, keep))
    }
    /// Huruf kelas yang dibutuhkan (lihat `catalog::Entry::can`).
    pub fn needs(&self) -> String {
        let mut s = String::from("L");
        if self.has_int() { s.push('I'); }
        if !self.obj.quad.is_empty() { s.push('Q'); }
        if self.rows.iter().any(|r| !r.quad.is_empty()) { s.push('C'); }
        if self.has_nl() { s.push('N'); }
        if !self.convex { s.push('G'); }
        s
    }

    /// MPS bebas (tanpa kuadrat). Tujuan selalu minimisasi; konstanta tujuan ditambahkan kembali oleh pemanggil.
    pub fn mps(&self) -> String {
        let mut o = String::from("NAME AXIRO\nROWS\n N obj\n");
        let ty = |r: &Row| if r.lo == r.hi { 'E' } else if r.hi < INF { 'L' } else { 'G' };
        for (i, r) in self.rows.iter().enumerate() { let _ = writeln!(o, " {} c{}", ty(r), i); }
        let mut col: Vec<Vec<(usize, f64)>> = vec![vec![]; self.n()];
        for (i, r) in self.rows.iter().enumerate() { for &(j, a) in &r.lin { if a != 0.0 { col[j].push((i, a)); } } }
        let mut c = vec![0.0; self.n()]; for &(j, a) in &self.obj.lin { c[j] += a; }
        o += "COLUMNS\n";
        let mut on = false; let mut mk = 0;
        for j in 0..self.n() {
            if self.int[j] != on { on = self.int[j]; let _ = writeln!(o, " M{} 'MARKER' '{}'", mk, if on { "INTORG" } else { "INTEND" }); mk += 1; }
            // Kolom kosong tetap harus muncul
            if c[j] != 0.0 || col[j].is_empty() { let _ = writeln!(o, " x{} obj {}", j, num(c[j])); }
            for (i, a) in &col[j] { let _ = writeln!(o, " x{} c{} {}", j, i, num(*a)); }
        }
        if on { let _ = writeln!(o, " M{} 'MARKER' 'INTEND'", mk); }
        o += "RHS\n";
        for (i, r) in self.rows.iter().enumerate() { let v = if ty(r) == 'G' { r.lo } else { r.hi }; if v != 0.0 { let _ = writeln!(o, " rhs c{} {}", i, num(v)); } }
        o += "RANGES\n";
        for (i, r) in self.rows.iter().enumerate() { if ty(r) == 'L' && r.lo > -INF { let _ = writeln!(o, " rng c{} {}", i, num(r.hi - r.lo)); } }
        o += "BOUNDS\n";
        for j in 0..self.n() {
            let (l, h) = (self.lo[j], self.hi[j]);
            if l == h { let _ = writeln!(o, " FX bnd x{} {}", j, num(l)); continue; }
            if l <= -INF && h >= INF { let _ = writeln!(o, " FR bnd x{}", j); continue; }
            if l <= -INF { let _ = writeln!(o, " MI bnd x{}", j); } else { let _ = writeln!(o, " LO bnd x{} {}", j, num(l)); }
            if h < INF { let _ = writeln!(o, " UP bnd x{} {}", j, num(h)); } else if self.int[j] { let _ = writeln!(o, " PL bnd x{}", j); }
        }
        o + "ENDATA\n"
    }

    /// Format LP gaya CPLEX, termasuk tujuan dan kendala kuadrat.
    pub fn lp(&self) -> String {
        let lin = |t: &[(usize, f64)], o: &mut String| { let mut k = 0; for &(j, a) in t { if a == 0.0 { continue; } let _ = write!(o, " {} {} x{}", if a < 0.0 { "-" } else { "+" }, num(a.abs()), j); k += 1; if k % 8 == 0 { o.push_str("\n   "); } } k };
        let quad = |t: &[(usize, usize, f64)], m: f64, o: &mut String| { o.push_str(" + ["); for (k, &(i, j, a)) in t.iter().enumerate() { let a = a * m; let _ = write!(o, " {} {} ", if a < 0.0 { "-" } else { "+" }, num(a.abs())); let _ = write!(o, "x{} * x{}", i, j); /* "x * x" dibaca sama oleh semua solver, sedangkan "x ^ 2" tidak */ if k % 6 == 5 { o.push_str("\n   "); } } o.push_str(" ]"); };
        let mut o = String::from("Minimize\n obj:");
        if lin(&self.obj.lin, &mut o) == 0 { o += " 0 x0"; }
        if !self.obj.quad.is_empty() { quad(&self.obj.quad, 2.0, &mut o); o += " / 2"; }
        o += "\nSubject To\n";
        for (i, r) in self.rows.iter().enumerate() {
            let sides: Vec<(&str, f64, &str)> = if r.lo == r.hi { vec![("=", r.hi, "")] } else { let mut v = vec![]; if r.hi < INF { v.push(("<=", r.hi, "")); } if r.lo > -INF { v.push((">=", r.lo, "l")); } v };
            for (s, b, t) in sides { let _ = write!(o, " c{}{}:", i, t); if lin(&r.lin, &mut o) == 0 && r.quad.is_empty() { o += " 0 x0"; } if !r.quad.is_empty() { quad(&r.quad, 1.0, &mut o); } let _ = writeln!(o, " {} {}", s, num(b)); }
        }
        o += "Bounds\n";
        for j in 0..self.n() { let f = |v: f64| if v <= -INF { "-inf".to_string() } else if v >= INF { "+inf".into() } else { num(v) }; if self.lo[j] <= -INF && self.hi[j] >= INF { let _ = writeln!(o, " x{} free", j); } else { let _ = writeln!(o, " {} <= x{} <= {}", f(self.lo[j]), j, f(self.hi[j])); } }
        if self.has_int() { o += "General\n"; for j in 0..self.n() { if self.int[j] { let _ = writeln!(o, " x{}", j); } } }
        o + "End\n"
    }

    /// Format NL teks (AMPL). Mengembalikan isi berkas dan urutan variabel: `ord[k]` = nomor variabel AXIRO.
    ///
    /// Rujukan: D. M. Gay, "Writing .nl Files" (2005).
    pub fn nl(&self) -> (String, Vec<usize>) {
        let n = self.n();
        let expr = |r: &Row| -> Option<Ex> { let mut t: Vec<Ex> = r.quad.iter().map(|&(i, j, a)| { let q = if i == j { Ex::Pow(Box::new(Ex::Var(i)), Box::new(Ex::Num(2.0))) } else { Ex::Mul(Box::new(Ex::Var(i)), Box::new(Ex::Var(j))) }; if a == 1.0 { q } else { Ex::Mul(Box::new(Ex::Num(a)), Box::new(q)) } }).collect(); t.extend(r.nl.clone()); match t.len() { 0 => None, 1 => t.pop(), _ => Some(Ex::Sum(t)) } };
        fn vars(e: &Ex, s: &mut Vec<bool>) { match e { Ex::Num(_) => {} Ex::Var(i) => s[*i] = true, Ex::Sum(v) => v.iter().for_each(|x| vars(x, s)), Ex::Mul(a, b) | Ex::Div(a, b) | Ex::Pow(a, b) => { vars(a, s); vars(b, s) } Ex::Fun(_, a) => vars(a, s) } }
        let oe = expr(&self.obj);
        let re: Vec<Option<Ex>> = self.rows.iter().map(expr).collect();
        let (mut vo, mut vc) = (vec![false; n], vec![false; n]);
        if let Some(e) = &oe { vars(e, &mut vo); }
        re.iter().flatten().for_each(|e| vars(e, &mut vc));
        // Urutan wajib: nonlinear di keduanya, di kendala saja, di tujuan saja, lalu linear; kontinu sebelum bulat
        let bin = |j: usize| self.int[j] && self.lo[j] >= 0.0 && self.hi[j] <= 1.0;
        let class = |j: usize| match (vc[j], vo[j]) { (true, true) => self.int[j] as usize, (true, false) => 2 + self.int[j] as usize, (false, true) => 4 + self.int[j] as usize, _ => if !self.int[j] { 6 } else if bin(j) { 7 } else { 8 } };
        let mut ord: Vec<usize> = (0..n).collect();
        ord.sort_by_key(|&j| class(j));
        let mut pos = vec![0; n]; for (k, &j) in ord.iter().enumerate() { pos[j] = k; }
        let cnt = |k: usize| (0..n).filter(|&j| class(j) == k).count();
        // Baris nonlinear lebih dulu
        let mut ro: Vec<usize> = (0..self.rows.len()).collect(); ro.sort_by_key(|&i| re[i].is_none());
        // Pola Jacobian: suku linear dan nonlinear
        let jac = |r: &Row, e: &Option<Ex>| -> Vec<(usize, f64)> { let mut s = vec![false; n]; if let Some(e) = e { vars(e, &mut s); } let mut c = vec![0.0; n]; let mut m = s.clone(); for &(j, a) in &r.lin { c[j] += a; m[j] = true; } let mut v: Vec<(usize, f64)> = (0..n).filter(|&j| m[j]).map(|j| (pos[j], c[j])).collect(); v.sort_by_key(|q| q.0); v };
        let small = n * self.rows.len() < 40_000_000;
        let js: Vec<Vec<(usize, f64)>> = ro.iter().map(|&i| if re[i].is_some() || small { jac(&self.rows[i], &re[i]) } else { let mut v: Vec<(usize, f64)> = self.rows[i].lin.iter().map(|&(j, a)| (pos[j], a)).collect(); v.sort_by_key(|q| q.0); v }).collect();
        let go = jac(&self.obj, &oe);
        let nlc = re.iter().flatten().count();
        let (both, conly, oonly) = (cnt(0) + cnt(1), cnt(2) + cnt(3), cnt(4) + cnt(5));
        let nlvc = both + conly;
        let nlvo = if oonly > 0 { both + conly + oonly } else { both };
        let ranges = self.rows.iter().filter(|r| r.lo > -INF && r.hi < INF && r.lo != r.hi).count();
        let eqs = self.rows.iter().filter(|r| r.lo == r.hi).count();
        let nz: usize = js.iter().map(|v| v.len()).sum();
        let mut o = String::from("g3 1 1 0\n");
        let _ = write!(o, " {} {} 1 {} {}\n {} {}\n 0 0\n {} {} {}\n 0 0 0 1\n {} {} {} {} {}\n {} {}\n 0 0\n 0 0 0 0 0\n", n, self.rows.len(), ranges, eqs, nlc, oe.is_some() as u8, nlvc, nlvo, both, cnt(7), cnt(8), cnt(1), cnt(3), cnt(5), nz, go.len());
        fn put(e: &Ex, pos: &[usize], o: &mut String) {
            match e {
                Ex::Num(v) => { let _ = writeln!(o, "n{}", num(*v)); }
                Ex::Var(i) => { let _ = writeln!(o, "v{}", pos[*i]); }
                Ex::Sum(v) => match v.len() { 0 => o.push_str("n0\n"), 1 => put(&v[0], pos, o), 2 => { o.push_str("o0\n"); put(&v[0], pos, o); put(&v[1], pos, o); } k => { let _ = write!(o, "o54\n{}\n", k); for x in v { put(x, pos, o); } } },
                Ex::Mul(a, b) => { o.push_str("o2\n"); put(a, pos, o); put(b, pos, o); }
                Ex::Div(a, b) => { o.push_str("o3\n"); put(a, pos, o); put(b, pos, o); }
                Ex::Pow(a, b) => { o.push_str("o5\n"); put(a, pos, o); put(b, pos, o); }
                Ex::Fun(f, a) => { let _ = writeln!(o, "o{}", op(f).unwrap_or(15)); put(a, pos, o); }
            }
        }
        for (k, &i) in ro.iter().enumerate() { let _ = writeln!(o, "C{}", k); match &re[i] { Some(e) => put(e, &pos, &mut o), None => o.push_str("n0\n") } }
        o += "O0 0\n"; match &oe { Some(e) => put(e, &pos, &mut o), None => o.push_str("n0\n") }
        if self.x0.len() == n { let _ = writeln!(o, "x{}", n); for (k, &j) in ord.iter().enumerate() { let _ = writeln!(o, "{} {}", k, num(self.x0[j])); } }
        let bd = |l: f64, h: f64| if l == h { format!("4 {}", num(l)) } else if l > -INF && h < INF { format!("0 {} {}", num(l), num(h)) } else if h < INF { format!("1 {}", num(h)) } else if l > -INF { format!("2 {}", num(l)) } else { "3".into() };
        if !self.rows.is_empty() { o += "r\n"; for &i in &ro { let _ = writeln!(o, "{}", bd(self.rows[i].lo, self.rows[i].hi)); } }
        o += "b\n"; for &j in &ord { let _ = writeln!(o, "{}", bd(self.lo[j], self.hi[j])); }
        if n > 1 { let mut c = vec![0usize; n]; for v in &js { for q in v { c[q.0] += 1; } } let _ = writeln!(o, "k{}", n - 1); let mut s = 0; for v in &c[..n - 1] { s += v; let _ = writeln!(o, "{}", s); } }
        for (k, v) in js.iter().enumerate() { if v.is_empty() { continue; } let _ = writeln!(o, "J{} {}", k, v.len()); for (j, a) in v { let _ = writeln!(o, "{} {}", j, num(*a)); } }
        if !go.is_empty() { let _ = writeln!(o, "G0 {}", go.len()); for (j, a) in &go { let _ = writeln!(o, "{} {}", j, num(*a)); } }
        (o, ord)
    }
}
/// Nomor operator NL sebuah fungsi.
pub fn op(f: &str) -> Option<u32> { Some(match f { "abs" => 15, "neg" => 16, "tanh" => 37, "tan" => 38, "sqrt" => 39, "sinh" => 40, "sin" => 41, "log10" => 42, "log" => 43, "exp" => 44, "cosh" => 45, "cos" => 46, "atan" => 49, "asin" => 51, "acos" => 53, _ => return None }) }
