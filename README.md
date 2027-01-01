### Operator inference for nonlinear well tests

Code and data of the paper by N. Deb and M. M. Rahman, *Polynomial lifting and re-projected operator inference for parametric reduced-order models of nonlinear well tests in stress-sensitive and real-gas reservoirs*.

Well tests in stress-sensitive formations and gas reservoirs follow nonlinear diffusion. The paper builds reduced-order models for these tests by operator inference, after a lift that makes the reservoir equations polynomial. The lifted liquid model is exactly quadratic. For the gas the mass per unit pore volume makes the accumulation linear, and a cubic fits the flow potential. The well term and the wellbore equation are kept exact. One parametric model is then used as the forward model for least-squares and Bayesian interpretation of synthetic tests and a published gas buildup.

### Files

- `code/` liquid and gas simulators, lifts, reduced models and the script of each study
- `data/results/` results of the paper
- `data/field/` field buildup of Kikani and Pedrosa (1991)
- `figures/` Figs. 1 to 14 and the graphical abstract
- `run_all.sh`, `run_all.bat` rerun of all studies in order
- `environment.yml` Python environment

The top of each script states what it computes, which file it writes and where the result is used in the paper.

### Reproduction

The figures are rebuilt from the stored results with

```bash
cd code
python make_figures.py
```

This needs Python 3.11 with NumPy and SciPy and pdflatex with pgfplots. The full rerun writes simulator runs and fitted operators to `data/runs/`, which takes about 1.3 GB and is not tracked. The liquid inversion, the parametric gas model and the field buildup take the longest.

### Field data

The buildup in `data/field/` is transcribed from Table 3 of Kikani and Pedrosa (1991), Perturbation analysis of stress-sensitive reservoirs, SPE Formation Evaluation 6(3), 379–386.

### License

MIT
