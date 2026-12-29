"""All Case 1 timings (Tables 8 and 9), interleaved, medians of n runs.

Usage: AXIRO=... JULIA=... HIGHS=path/to/highs IPOPT=path/to/ipopt python run_case1.py [n] [out.csv]
All tools use the HiGHS and Ipopt programs installed by `axiro solver install`, except Pyomo,
which uses the highspy package (install the same HiGHS version).
Total time includes starting the program and building the model.
"""
import csv, os, re, statistics as st, subprocess, sys, tempfile, time
here = os.path.dirname(os.path.abspath(__file__)); ex = os.path.join(here, "..", "..", "examples_scuc_gas")
E = os.environ; n = int(sys.argv[1]) if len(sys.argv) > 1 else 5; out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(here, "results.csv")
tmp = tempfile.mkdtemp()
def sh(*c, cwd=None):
    t = time.perf_counter(); r = subprocess.run(c, capture_output=True, text=True, cwd=cwd); return time.perf_counter() - t, r.stdout + r.stderr
def f(p, s, k=1): m = re.search(p, s); return float(m[k]) if m else float("nan")
def ax(file, engine, gap, cut=False):
    s = open(os.path.join(ex, file), encoding="utf-8").read()
    if cut: s = re.sub(r"\n    cg[23]\[.*", "", s)
    s = s[:s.index("s = solve(")] + f's = solve(SCUC_Gas, "{engine}", 1500, {gap})\nprint("RESULT", s.obj, s.bound, s.viol)\n'
    p = os.path.join(tmp, f"{file[:-4]}_{engine}_{gap}_{cut}.axr"); open(p, "w", encoding="utf-8").write(s)
    def go():
        t, o = sh(E["AXIRO"], "run", p); m = re.search(r"RESULT (\S+) (\S+)", o); return float(m[1]), float(m[2]), t
    return go
def pyomo1():
    t, o = sh(sys.executable, os.path.join(here, "stage1_pyomo.py"), "1e-4", "corrected", os.path.join(tmp, "p.json"))
    return f(r"cost (\S+)", o), f(r"bound (\S+)", o), t
def jump1():
    mps, opt = os.path.join(tmp, "j.mps"), os.path.join(tmp, "o"); open(opt, "w").write("mip_rel_gap = 0.0001\n")
    t0, _ = sh(E["JULIA"], os.path.join(here, "stage1_jump.jl"), mps); t, o = sh(E["HIGHS"], "--options_file", opt, mps)
    return f(r"Primal bound\s+(\S+)", o), f(r"Dual bound\s+(\S+)", o), t
def pair(mode):
    def go():
        t, o = sh(sys.executable, "scuc_gas_pyomo_highs_ipopt.py", mode, E["IPOPT"], cwd=ex); return f(r"biaya=(\S+)", o), f(r"batas=(\S+)", o), t
    return go
jobs = {"stage 1 AXIRO": ax("scuc_gas_axiro_lama.axr", "highs", "1e-4", True), "stage 1 Pyomo": pyomo1, "stage 1 JuMP (HiGHS time only)": jump1,
        "one call AXIRO segmented": ax("scuc_gas_axiro_lama.axr", "auto", "1e-4"), "pair Pyomo segmented": pair("penuh"),
        "one call AXIRO compact": ax("scuc_gas_axiro.axr", "auto", "1e-4"), "pair Pyomo compact": pair("ringkas"),
        "one call AXIRO compact 1e-5": ax("scuc_gas_axiro.axr", "auto", "1e-5")}
R = {k: [] for k in jobs}
for i in range(n):
    for k, j in jobs.items(): R[k].append(j()); print(i + 1, k, *(round(x, 2) for x in R[k][-1]), flush=True)
    with open(os.path.join(os.path.dirname(os.path.abspath(out)), "runs.csv"), "w", newline="") as h:
        w = csv.writer(h); w.writerow(["round", "job", "cost_usd", "bound_usd", "seconds"])
        for k, v in R.items(): w.writerows([q + 1, k, *(round(x, 2) for x in z)] for q, z in enumerate(v))
    with open(out, "w", newline="") as h:
        w = csv.writer(h); w.writerow(["run", "cost_usd", "bound_usd", "gap", "median_s", "min_s", "max_s", "runs"])
        for k, v in R.items():
            t = [x[2] for x in v]; c, b = v[0][:2]; w.writerow([k, round(c, 2), round(b, 2), f"{(c-b)/c:.2e}", round(st.median(t), 2), round(min(t), 2), round(max(t), 2), len(v)])
