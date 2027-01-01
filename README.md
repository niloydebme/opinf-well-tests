# Operator inference for nonlinear well tests

Code and data of the paper by N. Deb and M. M. Rahman, *Polynomial lifting and re-projected operator inference for parametric reduced-order models of nonlinear well tests in stress-sensitive and real-gas reservoirs*.

Well tests in stress-sensitive formations and gas reservoirs follow nonlinear diffusion. The paper builds reduced-order models for these tests by operator inference, after a lift that makes the reservoir equations polynomial. The lifted liquid model is exactly quadratic. For the gas the mass per unit pore volume makes the accumulation linear, and a cubic fits the flow potential. The well term and the wellbore equation are kept exact. One parametric model is then used as the forward model for least-squares and Bayesian interpretation of synthetic tests and a published gas buildup.

`code/` contains the liquid and gas simulators, the lifts, the reduced models and the script of each study. The top of each script states what it computes, which file it writes and where the result is used in the paper. The results of the paper are in `data/results/` and the figures in `figures/`.

The figures are rebuilt from the stored results with

```bash
cd code
python make_figures.py
```

This needs Python 3.11 with NumPy and SciPy (`environment.yml`) and pdflatex with pgfplots.

`run_all.sh` and `run_all.bat` rerun every study in the required order. Simulator runs and fitted operators go to `data/runs/`, which takes about 1.3 GB and is not tracked. The liquid inversion, the parametric gas model and the field buildup take the longest.

The field buildup in `data/field/` is transcribed from Table 3 of Kikani and Pedrosa (1991), Perturbation analysis of stress-sensitive reservoirs, SPE Formation Evaluation 6(3), 379–386.

Released under the MIT License.
