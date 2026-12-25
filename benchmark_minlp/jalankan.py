"""Bandingkan solve(..., "auto") AXIRO dengan SCIP pada soal MINLP dari literatur.

  python jalankan.py <program axiro> <folder soal> <daftar.jsonl> <batas detik> <hasil.json>

Soal dibuat dengan konversi.py, misalnya:
  python konversi.py mindtpy:eight_process_problem soal >> daftar.jsonl
  python konversi.py gdplib:mod_hens.build_conventional soal >> daftar.jsonl
Butuh: pyomo, gdplib 20.6.2, pyscipopt. Soal linear dan soal di atas 2.000 variabel dilewati.
"""
import json, os, re, subprocess, sys, tempfile, time
from pyscipopt import Model
axiro, folder, daftar, T, keluar = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), sys.argv[5]
R = []
for l in open(daftar):
    d = json.loads(l)
    if d["nl"] == 0 or d["var"] > 2000: continue
    s = open(os.path.join(folder, d["nama"] + ".axr")).read() + f's = solve(S, "auto", {T})\nprint("HASIL", s.status, s.engine)\nprint("NILAI", s.obj, s.bound, s.viol)\n'
    with tempfile.TemporaryDirectory() as t:
        f = os.path.join(t, "t.axr"); open(f, "w").write(s); w = time.time()
        o = subprocess.run([axiro, "run", f], capture_output=True, text=True, timeout=3 * T + 30).stdout
    a, b = re.search(r"HASIL (\S+) (\S+)", o), re.search(r"NILAI (\S+) (\S+) (\S+)", o)
    d["axiro"] = dict(status=a and a[1], mesin=a and a[2], obj=b and float(b[1]), batas=b and float(b[2]), pelanggaran=b and float(b[3]), waktu=round(time.time() - w, 2))
    m = Model(); m.hideOutput(); m.readProblem(os.path.join(folder, d["nama"] + ".nl")); m.setParam("limits/time", T); m.setParam("limits/gap", 1e-4); m.optimize()
    d["scip"] = dict(status=m.getStatus(), obj=m.getObjVal() if m.getNSols() else None, batas=m.getDualbound(), waktu=round(m.getSolvingTime(), 2))
    R.append(d); json.dump(R, open(keluar, "w"), indent=1); print(d["nama"], d["axiro"], d["scip"], flush=True)
