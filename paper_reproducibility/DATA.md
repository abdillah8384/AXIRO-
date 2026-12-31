# Data dictionary

Measured on 29 December 2026 unless a file name gives another date. See `REPRODUCE.md` for the
machine, the software versions, and the commands. Times are wall-clock seconds unless stated otherwise.

| File | Content |
|---|---|
| `construction/results.csv` | Time to build a model without solving it (Table 7, Figure 3). `structure` A or B, `variables`, `tool`, `median_s`, `iqr_s`, and the ten single runs `run1` to `run10` |
| `case1/results.csv` | Case 1 summary (Tables 8 and 9): cost and lower bound in USD, relative gap, median, minimum, and maximum time, number of runs |
| `case1/runs.csv` | The single runs behind `case1/results.csv` |
| `case1/schedule/*.csv` | Complete AXIRO solution of Case 1, compact form, for 95%, 100%, and 103% of the electric load |
| `../benchmark_minlp/hasil_mindtpy_2026-12-29.json` | 15 MINLP problems from MindtPy, 60 s limit per solver |
| `../benchmark_minlp/hasil_2026-12-25.json` | Run of 25 December: the same 15 problems and six GDPlib heat-exchanger networks |

## `case1/schedule`

Every file except `ringkasan.csv` has the columns `scenario` (`beban_95`, `beban_100`, `beban_103`), one column
per index (`indeks1`, ...), and the value (`nilai`). The last index is the hour, 1 to 24.

| File | Indices | Meaning |
|---|---|---|
| `u`, `y`, `za` | generator, hour | on/off state, startup, shutdown (binary) |
| `Pg` | generator, hour | generation, per unit on 100 MVA |
| `pu` | generator, hour | available maximum power, per unit |
| `StC`, `SDC` | generator, hour | startup and shutdown cost, USD |
| `Pij` | from bus, to bus, hour | line flow, per unit |
| `delta` | bus, hour | voltage angle, rad |
| `lsh` | bus, hour | load shedding, per unit |
| `sg` | gas node, hour | gas supply, 10^6 m3 |
| `f` | pipe, from node, to node, hour | gas flow, 10^6 m3 |
| `pressure` | gas node, hour | squared pressure, bar^2 |

`ringkasan.csv` (summary) lists for each scenario the status, cost and bound in USD, relative gap, largest
constraint violation, engine, number of nodes, and solution time in milliseconds.

Terms in the MINLP files: `nama` name, `asal` source, `var` variables, `bulat` integer variables, `baris` rows,
`nl` nonlinear rows, `acuan` reference value, `arah` direction, `mesin` engine, `waktu` time in seconds.

## Input data

The input data of Case 1 are inside the scripts in `examples_scuc_gas/`. They combine the IEEE 24-bus system with
the Belgian 20-node gas network; the sources are cited in the paper. The random models are generated from fixed
seeds and need no data files. The MINLP problems come from the Python packages Pyomo (MindtPy) and GDPlib and are
not copied here.
