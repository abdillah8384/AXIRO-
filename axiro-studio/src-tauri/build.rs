use std::{env, fs, path::Path};

/// Contoh disematkan langsung dari `axiro-lang/examples`, jadi daftar di Studio selalu sama dengan isi folder.
fn main() {
    let root = Path::new(&env::var("CARGO_MANIFEST_DIR").unwrap()).join("../../axiro-lang/examples").canonicalize().expect("folder examples tidak ada");
    println!("cargo:rerun-if-changed={}", root.display());
    let mut o = String::from("pub static EXAMPLES: &[(&str, &str, &str)] = &[\n");
    let mut dirs: Vec<_> = fs::read_dir(&root).unwrap().flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
    dirs.sort();
    for d in dirs {
        println!("cargo:rerun-if-changed={}", d.display());
        let mut fs_: Vec<_> = fs::read_dir(&d).unwrap().flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|e| e == "axr")).collect();
        fs_.sort();
        for f in fs_ {
            let n = |p: &Path| p.file_name().unwrap().to_string_lossy().to_string();
            o += &format!("    ({:?}, {:?}, include_str!({:?})),\n", n(&d), n(&f), f.display().to_string());
        }
    }
    o += "];\n";
    fs::write(Path::new(&env::var("OUT_DIR").unwrap()).join("examples.rs"), o).unwrap();
    tauri_build::build()
}
