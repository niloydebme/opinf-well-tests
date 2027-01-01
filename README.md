## opinf-well-tests

Reduced-order models of nonlinear well tests by polynomial lifting and re-projected operator inference.

Code and data for N. Deb and M. M. Rahman, *Polynomial lifting and re-projected operator inference for parametric reduced-order models of nonlinear well tests in stress-sensitive and real-gas reservoirs*.

### Overview

Stress-sensitive permeability and real-gas properties make the well-test equations nonlinear. A change of variables turns the reservoir equations into a polynomial system, quadratic for the liquid and cubic for the gas, while the well term and the wellbore equation stay exact. The polynomial operators are fitted to the simulator right-hand side at projected, perturbed, and scaled states. One parametric model, with permeability acting as a time scale and the other parameters as known factors, is then the forward model for least-squares and Bayesian inversion of synthetic tests and a field buildup.

### Layout

```text
code/            simulators, lifts, reduced models, studies, and figure script
data/results/    stored results of the paper
data/field/      field buildup of Kikani and Pedrosa (1991)
figures/         fig01.pdf to fig14.pdf
```

Core modules in `code/`:

- `fom.py`, `gasfom.py`: finite-volume simulators for the liquid and the gas
- `gaspvt.py`: gas deviation factor, viscosity, and pseudo-pressure
- `lifted.py`, `gaslift.py`: the two lifts and the gas reduced models
- `opinf.py`: operator inference for the liquid, fixed and parametric
- `liquid_rom.py`: forward model of the liquid inversion
- `analytic.py`: classical solutions used for verification and comparison
- `tikzfig.py`: pgfplots figure frame

### Requirements

Python 3.11 or later with NumPy and SciPy (`environment.yml`), and `pdflatex` with `pgfplots` and `standalone` for the figures. Scripts are run from `code/`.

### Reproduction

The figures are built from the stored results in a few seconds each.

```bash
cd code
python make_figures.py
```

A full rerun follows the tables below, top to bottom, and is scripted in `run_all.sh` and `run_all.bat`. Simulator runs and fitted operators are written to `data/runs/` (about 1.3 GB, not tracked) and reused when a script is restarted. The liquid runs, the classical fits, the liquid inversion, the parametric gas model, and the field buildup take the longest.

**Liquid**

| Script | Result | Paper |
| --- | --- | --- |
| `liquid_verify.py` | `liquid_verify.json` | Sec. 4.4 |
| `liquid_runs.py` | `data/runs/` | Sec. 4.1 |
| `liquid_param_runs.py` | `data/runs/` | Sec. 4.1 |
| `liquid_classical.py` | `liquid_classical.json`, `liquid_classical_control.json` | Figs. 5, 8 |
| `liquid_first_order.py` | `liquid_first_order.json` | Fig. 5 |
| `liquid_param_study.py` | `liquid_param_study.json` | Figs. 6, 7, Table 1 |
| `liquid_no_lift.py` | `liquid_no_lift.json` | Fig. 6 |
| `reprojection_checks.py` | `reprojection_checks.json` | Sec. 5.2 |
| `closure_residual.py` | `closure_residual.json` | Sec. 5.2 |
| `liquid_rom.py` | `data/runs/param_rom_r14.npz` | forward model |
| `liquid_inversion.py` | `liquid_inversion_*.json`, `liquid_inversion_posteriors.npz` | Figs. 8, 9 |
| `liquid_heterogeneous.py` | `liquid_heterogeneous.json`, `liquid_heterogeneous_field.npz` | Fig. 10, Table 1 |
| `liquid_timing_fom.py` | `liquid_fom_timing.json` | Fig. 7, Table 1 |
| `liquid_timing_rom.py` | `liquid_rom_timing.json` | Fig. 7, Table 1 |

**Gas**

| Script | Result | Paper |
| --- | --- | --- |
| `zfactor_check.py` | `zfactor_check.json` | Sec. 4.2 |
| `gas_verify.py` | `gas_verify.json` | Fig. 4 |
| `gas_classical.py` | `gas_classical.json` | Fig. 5, Table 2 |
| `gas_single_case.py` | `gas_single_case.json`, `gas_single_case_curves.npz` | Fig. 11 |
| `gas_param.py` | `gas_param.json` | Fig. 12, Table 1 |
| `gas_fresh_tests.py` | `gas_fresh_tests.json` | Sec. 5.3 |
| `gas_inversion.py` | `gas_inversion.json` | Fig. 13, Table 2 |
| `lift_checks.py` | `lift_checks.json` | Secs. 4.2, 4.4 |
| `abs_errors.py` | `abs_errors.json` | Secs. 5.2, 5.3 |
| `offline_timing.py` | `offline_timing.json` | Sec. 5.3 |

**Field and figures**

| Script | Result | Paper |
| --- | --- | --- |
| `field_buildup.py` | `field_buildup.json` | Fig. 14 |
| `field_late_fit.py` | `field_late_fit.json` | Fig. 14 |
| `field_viscosity.py` | `field_viscosity.json` | Sec. 6 |
| `gas_figdata.py` | `gas_figdata.npz` | Figs. 4, 12–14 |
| `make_figures.py` | `figures/` | Figs. 1–14 |

### Field record

`data/field/kikani1991_table3_buildup.csv` holds the gas-well buildup of Table 3 in Kikani, J., and Pedrosa, O. A., Jr. (1991), Perturbation analysis of stress-sensitive reservoirs, *SPE Formation Evaluation* 6(3), 379–386. Its header lines give the well, rock, and fluid data.

### License

MIT, see `LICENSE`.
