"""Susun THIRD_PARTY_LICENSES.txt dari pustaka yang benar-benar masuk ke aplikasi Windows.
Jalankan dari folder utama:  python tools/third_party.py   (perlu `cargo`)"""
import json, pathlib, subprocess, sys
root = pathlib.Path(__file__).resolve().parent.parent
meta = json.loads(subprocess.check_output(["cargo", "metadata", "--format-version", "1", "--locked", "--filter-platform", "x86_64-pc-windows-msvc", "--manifest-path", str(root / "axiro-studio/src-tauri/Cargo.toml")]))
pk = {p["id"]: p for p in meta["packages"]}
node = {n["id"]: n for n in meta["resolve"]["nodes"]}
seen, todo = set(), [meta["resolve"]["root"]]
while todo:
    i = todo.pop()
    if i in seen: continue
    seen.add(i)
    todo += [d["pkg"] for d in node[i]["deps"] if any(k["kind"] in (None, "build") for k in d["dep_kinds"])]
libs = sorted((pk[i] for i in seen if pk[i]["source"]), key=lambda p: (p["name"], p["version"]))
texts = {}
miss = []
for p in libs:
    d = pathlib.Path(p["manifest_path"]).parent
    fs = sorted(f for f in d.iterdir() if f.is_file() and f.name.upper().startswith(("LICENSE", "LICENCE", "COPYING", "NOTICE", "COPYRIGHT", "UNLICENSE")))
    if not fs: miss.append(p)
    for f in fs: texts.setdefault(f.read_text("utf-8", "replace").replace("\r", "").strip(), []).append(f"{p['name']} {p['version']}")
extra = [("Liberation Fonts 2 (teks gambar)", "crates/axiro-plot/fonts/LICENSE-Liberation.txt"), ("BEERS (asal presolve dan percabangan komplementaritas bi-level)", "crates/axiro-solver/LICENSE-BEERS.txt")]
o = ["PUSTAKA PIHAK KETIGA DI DALAM AXIRO 1.0.1", "", "Berkas ini wajib ikut setiap kali AXIRO dibagikan.", "Solver luar (Gurobi, CPLEX, HiGHS, SCIP, dan lainnya) TIDAK disertakan; pengguna memasangnya sendiri.",
     "Pustaka berlisensi MPL-2.0 dipakai tanpa perubahan; kode sumbernya ada di alamat pada daftar.", "Editor Monaco (MIT, Copyright (c) Microsoft Corporation) dimuat dari cdnjs saat aplikasi berjalan.", "", "DAFTAR", ""]
o += [f"{p['name']} {p['version']} | {p['license']} | {p['repository'] or 'https://crates.io/crates/' + p['name']}" for p in libs]
o += ["", "NASKAH LISENSI", ""]
for t, who in [(root.joinpath(f).read_text("utf-8").strip(), [n]) for n, f in extra] + sorted(texts.items(), key=lambda kv: kv[1][0]):
    o += ["=" * 78, "Berlaku untuk: " + ", ".join(sorted(set(who))), "=" * 78, "", t, ""]
if miss:
    o += ["=" * 78, "Pustaka tanpa berkas lisensi di paketnya (lisensi dinyatakan di Cargo.toml):", ""] + [f"{p['name']} {p['version']} | {p['license']} | {', '.join(p['authors'])}" for p in miss]
(root / "THIRD_PARTY_LICENSES.txt").write_text("\n".join(o) + "\n", "utf-8")
print(len(libs), "pustaka,", len(texts), "naskah,", len(miss), "tanpa berkas lisensi")
