# Reproducing the results of the AXIRO paper

Unless a date is given, the outputs below were obtained on 29 December 2026 on one two-core Linux machine
(Intel Xeon 2.1 GHz, Ubuntu 24.04). Times will differ on other machines.

```bash
cd axiro-lang && cargo build --release && cargo test --release && cd ..      # 92 tests pass
export AXIRO=$PWD/axiro-lang/target/release/axiro
pip install numpy scipy matplotlib pyomo==6.11.0 highspy==1.16.1 pyscipopt
$AXIRO solver install highs && $AXIRO solver install ipopt                   # HiGHS 1.16.1, Ipopt 3.14.20
export HIGHS=~/.config/axiro/solvers/highs/bin/highs IPOPT=~/.config/axiro/solvers/ipopt/bin/ipopt
export JULIA=julia                                                           # Julia 1.13.4 with JuMP 1.33.0
```

| Paper | Command (from the repository root) | Output obtained |
|---|---|---|
| Table 5, literature bi-level | `$AXIRO run paper_reproducibility/bilevel_literature.axr` | -12, -16, -18, -29.2 |
| Table 5, 40 bi-level and 25 tri-level | `cargo test --release aml` in `axiro-lang` | pass |
| Table 5, Case Study 1a | `$AXIRO run axiro-lang/examples/04_ai_ml_bilevel/20_ml_bilevel_hyperparameter.axr` | MSE 0.541119 -> 0.454741 |
| Table 5, Case Study 1b | `cd paper_reproducibility; $AXIRO run bpn_poisson_1d.axr` | theta = (-0.00282, 1.01006) |
| Table 5, Case Study 2 | `$AXIRO run axiro-lang/examples/04_ai_ml_bilevel/23_ml_trilevel_data_poisoning.axr` | cost 7.627584 |
| Case Studies 1a and 2 without AXIRO | `python paper_reproducibility/check_case_studies.py` | same values |
| Table 6, LP/MILP | `python tools/validasi/model_himpunan_vs_scipy.py 0 3600` | 3600 / 3600, 131 infeasible |
| Table 6, random NLP | `python paper_reproducibility/nlp_random_vs_grid.py 60` | 60 / 60 |
| Table 6, Laplace diagrams | `python tools/validasi/diagram_laplace_vs_numpy.py 0 1200` | 1,016 and 604 match; 2 loop cuts refused; 59 without a transfer function |
| Table 6, Kundur | `$AXIRO run paper_reproducibility/kundur_two_area.axr` | 0.545 Hz, damping 0.036 |
| Table 6, 9-bus, SMIB, CCT, HS71, H-infinity | `cargo test --release` in `axiro-lang` | pass |
| Table 7 | `python paper_reproducibility/construction/run_all.py 10` | `construction/results.csv` |
| Tables 8 and 9 | `python paper_reproducibility/case1/run_case1.py 5` | `case1/results.csv`, `case1/runs.csv` |
| Table 9, SCIP | `python paper_reproducibility/case1/scip_complete_model.py 300` | cost 570,676,134; bound 59,852,009 |
| Table 10 | `case1/stage1_axiro.py 1e-4 1 initial`, `case1/stage1_pyomo.py 1e-5 initial out.json`, and the same with `corrected` | see the paper |
| Stage 2, Weymouth equations | `python case1/weymouth_check.py ../examples_scuc_gas/scuc_gas_pyomo.py out.json` | same gas cost, residual 2.4e-7 |
| AXIRO schedule checked in Pyomo | `$AXIRO run scuc_gas_skenario.axr` in `examples_scuc_gas`, then `case1/check_solution_in_pyomo.py` | 12,097 constraints, violation 4.4e-8 |
| Section 7.5, 15 MindtPy problems | `benchmark_minlp/konversi.py`, then `jalankan.py` (keep only the lines that start with `{` in the .jsonl file) | `benchmark_minlp/hasil_mindtpy_2026-12-29.json`: 15 of 15 values, 13 proved |
| Section 7.5, 6 heat-exchanger networks | same scripts, 120 s limit | `benchmark_minlp/hasil_2026-12-25.json` (run of 25 December) |
| Section 7.4, three load scenarios | `$AXIRO run scuc_gas_skenario.axr` in `examples_scuc_gas` | 27.9, 29.9, and 28.1 s |
| Columns and units of the result files | see `paper_reproducibility/DATA.md` | |
| Figures 3 and 4 | `python paper_reproducibility/make_figures.py` | PDF files |
