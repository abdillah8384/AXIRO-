"""Construction benchmark (Table 7, Figure 3): AXIRO, JuMP, and Pyomo on the same models.

Structure A: row-sum and column-sum constraints (2 nonzeros per variable).
Structure B: A plus x[i,j] - x[i+1,j] <= 4      (4 nonzeros per variable).
  B is written twice in AXIRO: as the dense product D @ x and with an index set.

Usage: AXIRO=path/to/axiro JULIA=path/to/julia python run_all.py [runs] [out.csv]
AXIRO time is the "Execute" time of a script that builds the model and does not solve it.
"""
import csv, os, re, statistics as st, subprocess, sys, tempfile
here = os.path.dirname(os.path.abspath(__file__))
AX, JL = os.environ.get("AXIRO", "axiro"), os.environ.get("JULIA", "julia")
N = int(sys.argv[1]) if len(sys.argv) > 1 else 10
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(here, "results.csv")
SIZES = [(100, 100), (200, 250), (300, 500), (545, 600)]
UNIT = {"ns": 1e-9, "µs": 1e-6, "ms": 1e-3, "s": 1.0}
BASE = open(os.path.join(here, "model.axr"), encoding="utf-8").read()
DENSE = "D = join_cols(eye(R - 1), fill(R - 1, 1, 0.0)) - join_cols(fill(R - 1, 1, 0.0), eye(R - 1))\nramp = fill(R - 1, C, 4.0)"

def run(cmd): return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout

def axiro(kind, R, C):
    s = BASE.replace("R = 100", f"R = {R}").replace("C = 100", f"C = {C}")
    if kind == "B dense": s = s.replace("//DATA", DENSE).replace("//COUPLING", "D @ x <= ramp")
    if kind == "B indexed": s = s.replace("//COUPLING", "ramp[i in 0..R-2, j in 0..C-1]: x[i, j] - x[i + 1, j] <= 4")
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "m.axr"); open(f, "w", encoding="utf-8").write(s)
        out = []
        for _ in range(N):
            a = re.search(r"Execute: ([\d.]+)(ns|µs|ms|s)\]", run([AX, "run", f]))
            out.append(float(a[1]) * UNIT[a[2]])
        return out

def lines(cmd): return [float(x) for x in run(cmd).split()]

rows = []
for kind in ("A", "B"):
    for R, C in SIZES:
        jobs = {"JuMP": lambda: lines([JL, os.path.join(here, "model_jump.jl"), kind, str(R), str(C), str(N)]),
                "Pyomo": lambda: lines([sys.executable, os.path.join(here, "model_pyomo.py"), kind, str(R), str(C), str(N)])}
        for k in (["A"] if kind == "A" else ["B dense", "B indexed"]):
            jobs["AXIRO" + k[1:]] = lambda k=k: axiro(k, R, C)
        for tool, job in jobs.items():
            t = job(); q = st.quantiles(t, n=4, method="inclusive")
            rows.append([kind, R * C, tool, round(st.median(t), 4), round(q[2] - q[0], 4)] + [round(x, 4) for x in t])
            print(rows[-1][:5], flush=True)
            with open(OUT, "w", newline="") as f:
                w = csv.writer(f); w.writerow(["structure", "variables", "tool", "median_s", "iqr_s"] + [f"run{i+1}" for i in range(N)]); w.writerows(rows)
