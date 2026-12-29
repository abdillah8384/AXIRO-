"""Figures 3 and 4 of the paper from construction/results.csv and case1/runs.csv.
Usage: python make_figures.py [output folder]"""
import csv, os, sys
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
here = os.path.dirname(os.path.abspath(__file__)); out = sys.argv[1] if len(sys.argv) > 1 else here
plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
R = list(csv.DictReader(open(os.path.join(here, "construction", "results.csv"))))
ST = {"AXIRO": ("AXIRO v1.0.1", "#1f4e79", "o", "-"), "AXIRO dense": ("AXIRO, dense product", "#1f4e79", "o", "-"), "AXIRO indexed": ("AXIRO, index sets", "#b8431f", "^", "-."),
      "JuMP": ("JuMP 1.33 (after warm-up)", "#2e7d4f", "s", "--"), "Pyomo": ("Pyomo 6.11 (quicksum)", "#6b4e8e", "D", ":")}
fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.2))
for a, k, title in zip(ax, "AB", ("(a) Structure A: 2 nonzeros per variable", "(b) Structure B: 4 nonzeros per variable")):
    for tool, (lab, c, m, ls) in ST.items():
        P = [r for r in R if r["structure"] == k and r["tool"] == tool]
        if P: a.errorbar([int(r["variables"]) / 1000 for r in P], [float(r["median_s"]) for r in P], yerr=[float(r["iqr_s"]) / 2 for r in P], label=lab, color=c, marker=m, ls=ls, ms=4.5, capsize=2, lw=1.5)
    a.set_title(title, fontsize=9); a.set_xlabel("Variables (thousands)"); a.set_ylabel("Median build time (s)"); a.set_ylim(0); a.set_xticks([10, 50, 150, 327]); a.grid(axis="y", color="#e3e3e3", lw=.7); a.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(out, "fig_benchmark_aml.pdf")); plt.close()
T = {}
for r in csv.DictReader(open(os.path.join(here, "case1", "runs.csv"))): T.setdefault(r["job"], []).append(float(r["seconds"]))
fig, (a, b) = plt.subplots(1, 2, figsize=(8.6, 3.2), gridspec_kw={"width_ratios": [1, 1.25]})
f = np.linspace(-3, 5, 401); F = lambda x: x * np.abs(x); q = 1 - np.sqrt(2)
tu = np.where(f <= q * 5, F(f), 2 * abs(q * 5) * (f - 5) + 25); tl = np.where(f >= q * -3, F(f), 2 * abs(q * -3) * (f + 3) - 9)
a.fill_between(f, tl, tu, color="#c8d6e6"); a.plot(f, tu, "--", color="#2f5b8f", lw=1); a.plot(f, tl, "--", color="#2f5b8f", lw=1); a.plot(f, F(f), color="#b8431f", lw=2)
a.set_xlabel("Pipe flow $f$ (example range)"); a.set_ylabel("$f|f|$"); a.set_title("(a)", loc="left", fontsize=9, weight="bold")
J = [("pair Pyomo segmented", "Pyomo loop, segmented", "s", "#444"), ("one call AXIRO segmented", "AXIRO, one call, segmented", "o", "#b8431f"), ("pair Pyomo compact", "Pyomo loop, compact", "s", "#444"), ("one call AXIRO compact", "AXIRO, one call, compact", "o", "#b8431f"), ("one call AXIRO compact 1e-5", "AXIRO, compact, gap $10^{-5}$", "o", "#b8431f")]
for i, (k, l, m, c) in enumerate(J):
    b.plot(T[k], i + np.linspace(-.18, .18, len(T[k])), m, mfc="none", color=c, ms=4.5); b.plot([np.median(T[k])] * 2, [i - .32, i + .32], color=c, lw=2)
b.set_yticks(range(5), [j[1] for j in J], fontsize=8); b.invert_yaxis(); b.set_xlim(0); b.set_xlabel("Wall-clock time per run (s)"); b.grid(axis="x", color="#e3e3e3", lw=.7); b.set_title("(b)", loc="left", fontsize=9, weight="bold")
fig.tight_layout(); fig.savefig(os.path.join(out, "fig_integrated_solve.pdf"))
