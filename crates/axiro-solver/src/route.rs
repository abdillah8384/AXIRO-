//! Pemilih mesin deterministik. Masukannya hanya struktur masalah yang sudah dihitung, bukan tebakan.

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Signature {
    pub levels: usize,
    pub n: usize,
    pub n_int: usize,
    pub n_bin: usize,
    pub m: usize,
    pub nnz: usize,
    /// jumlah suku kuadrat pada tujuan / kerucut / pasangan komplementaritas / perkalian variabel
    pub quad: usize,
    pub cones: usize,
    pub pairs: usize,
    pub bilinear: usize,
    /// fungsi nonlinear (exp, sin, ...) dan kendala matriks
    pub nonlinear: usize,
    pub psd: usize,
    /// koefisien mutlak terbesar dan terkecil pada kendala
    pub cmax: f64,
    pub cmin: f64,
}

impl Signature {
    pub fn class(&self) -> &'static str {
        match self.levels { 2 => return "Bi-level", 3 => return "Tri-level", _ => {} }
        let disc = self.n_int > 0 || self.pairs > 0;
        if self.nonlinear > 0 { return if disc { "MINLP" } else { "NLP" }; }
        if self.psd > 0 { return "SDP (LMI)"; }
        if self.bilinear > 0 { return if disc { "MINLP bilinear" } else { "NLP bilinear (tak cembung)" }; }
        match (disc, self.cones > 0, self.quad > 0) {
            (false, false, false) => "LP", (false, false, true) => "QP cembung", (false, true, _) => "SOCP",
            (true, false, false) => "MILP", (true, false, true) => "MIQP", (true, true, _) => "MISOCP",
        }
    }
    pub fn sparsity(&self) -> f64 { if self.n * self.m == 0 { 1.0 } else { 1.0 - self.nnz as f64 / (self.n as f64 * self.m as f64) } }

    /// (mesin, alasan). Nama mesin dapat langsung dipakai pada `solve(model, "...")`.
    pub fn route(&self) -> (&'static str, String) {
        let sp = format!("{} variabel, {} kendala, {:.1}% nol", self.n, self.m, 100.0 * self.sparsity());
        match self.class() {
            "LP" if self.nnz > 5_000_000 => ("pdhg", format!("LP sangat besar ({sp}): faktorisasi matriks terlalu mahal, jadi dipakai metode orde pertama dengan akurasi sekitar 1e-6.")),
            "LP" if self.nnz > 100_000 || self.m > 5_000 => ("ipm", format!("LP besar ({sp}): titik-dalam butuh sedikit iterasi walau ukurannya besar.")),
            "LP" => ("simplex", format!("LP kecil-menengah ({sp}): simplex memberi solusi titik sudut yang tepat.")),
            "SDP (LMI)" => ("ipm", format!("Ada {} pertidaksamaan matriks ({sp}): titik-dalam dengan kerucut semidefinit menjamin optimum global.", self.psd)),
            "NLP" | "MINLP" => ("exact", format!("Ada {} fungsi nonlinear ({sp}): SQP mencari titik terbaik, branch-and-bound spasial membuktikan batas globalnya bila variabelnya berbatas.", self.nonlinear)),
            "QP cembung" | "SOCP" => ("ipm", format!("Masalah cembung dengan suku kuadrat atau kerucut ({sp}): titik-dalam menjamin optimum global.")),
            "MILP" if self.pairs == 0 => ("bnc", format!("MILP dengan {} variabel bulat ({sp}): branch-and-cut dengan dual simplex mulai-hangat.", self.n_int)),
            "Bi-level" => ("auto", "Dua level: syarat KKT level bawah dengan branch-and-bound bila level bawahnya LP/QP; selain itu gradien implisit (optimum lokal).".into()),
            "Tri-level" => ("auto", "Tiga level min-max-min: pembangkitan kolom dan kendala, dengan submasalah KKT.".into()),
            "NLP bilinear (tak cembung)" | "MINLP bilinear" => ("exact", format!("Ada {} perkalian dua variabel ({sp}): branch-and-bound spasial dengan amplop McCormick.", self.bilinear)),
            _ => ("exact", format!("Variabel bulat atau relu/abs tak cembung bersama suku kuadrat/kerucut ({sp}): branch-and-bound dengan relaksasi titik-dalam.")),
        }
    }
}
