# Operator inference for nonlinear well tests

Code and data of the paper by N. Deb and M. M. Rahman, *Polynomial lifting and re-projected operator inference for parametric reduced-order models of nonlinear well tests in stress-sensitive and real-gas reservoirs*.

`code/` holds the liquid and gas simulators, the two lifts, the reduced models and every study of the paper. The docstring at the top of each script says what it computes, what it writes and where the result is used in the paper. The stored results are in `data/results/` and the figures in `figures/`.

The figures are rebuilt from the stored results with

```bash
cd code
python make_figures.py
```

This needs Python 3.11 with NumPy and SciPy (`environment.yml`) and pdflatex with pgfplots.

`run_all.sh` and `run_all.bat` rerun every study in the required order. Simulator runs and fitted operators go to `data/runs/`, which takes about 1.3 GB and is not tracked. The liquid inversion, the parametric gas model and the field buildup take the longest.

The field buildup in `data/field/` is transcribed from Table 3 of Kikani and Pedrosa (1991), Perturbation analysis of stress-sensitive reservoirs, SPE Formation Evaluation 6(3), 379–386.

Released under the MIT License.
