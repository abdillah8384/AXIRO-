//! Pasang solver dari baris perintah: `cargo run --release --example pasang -- highs ipopt scip`
fn main() { for id in std::env::args().skip(1) { let t = std::time::Instant::now(); match axiro_bridge::install::install(&id) { Ok(m) => println!("{id}: {m} ({:.0}s)", t.elapsed().as_secs_f64()), Err(e) => println!("{id}: GAGAL {e}") } } }
