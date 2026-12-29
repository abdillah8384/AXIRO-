"""Stage 1 of Case 1 in AXIRO + HiGHS: scuc_gas_axiro_lama.axr without the Weymouth constraints.

Usage: AXIRO=path/to/axiro python stage1_axiro.py <gap> [runs] [corrected|initial]
  initial : the end-of-horizon constraints of the GAMS source model (Uptime2, Dntime2), one sum per unit
"""
import os, re, subprocess, sys, tempfile, statistics as st
gap, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1
tail = sys.argv[3] if len(sys.argv) > 3 else "corrected"
here = os.path.dirname(os.path.abspath(__file__))
s = open(os.path.join(here, "..", "..", "examples_scuc_gas", "scuc_gas_axiro_lama.axr"), encoding="utf-8").read()
s = re.sub(r"\n    cg[23]\[.*", "", s)
s = s[:s.index("s = solve(")]
if tail == "initial":
    for name, d, k0, start, on in (("uptime", "UT", "Lj", "y", "u[g, {}]"), ("dntime", "DT", "Fj", "za", "(1 - u[g, {}])")):
        new = (f"    {name}3[g in Gen, t in T | t > {k0}[g] and t < 26 - {d}[g] and {k0}[g] <= 24 - {d}[g] and {d}[g] > 0]: sum[h in T | h >= t and h < t + {d}[g]] {on.format('h')} >= {d}[g] * {start}[g, t]\n"
               f"    {name}2[g in Gen | {d}[g] > 1]: sum[t in T | t > 25 - {d}[g]] ({on.format('t')} - {start}[g, t]) >= 0")
        s, k = re.subn(rf"    {name}_ev\[.*", lambda m: new, s); assert k == 1
build = s
s += f's = solve(SCUC_Gas, "highs", 1500, {gap})\nprint("RESULT", s.status, s.obj, s.bound, s.viol, s.time_ms)\nfor g from 0 until 12\n  h = "UNIT g" + (g + 1) + " "\n  for t from 0 until 24\n    h = h + round(s.u[g, t])\n  end\n  print(h)\nend\n'
def run(code):
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "a.axr"); open(f, "w", encoding="utf-8").write(code)
        r = subprocess.run([os.environ.get("AXIRO", "axiro"), "run", f], capture_output=True, text=True); return r.stdout + r.stderr
print("build only:", re.search(r"Execute: \S+", run(build))[0])
for _ in range(n):
    print("\n".join(l for l in run(s).split("\n") if l.startswith(("RESULT", "UNIT", "Runtime", "Compile"))), flush=True)  # RESULT status cost bound violation ms
