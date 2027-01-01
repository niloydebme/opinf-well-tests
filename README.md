### Operator Inference for Nonlinear Well Tests

**Paper**

> N. Deb and M. M. Rahman, *Polynomial lifting and re-projected operator inference for parametric reduced-order models of nonlinear well tests in stress-sensitive and real-gas reservoirs*.

This repository contains the code, data, and figures for the paper above. The code builds non-intrusive reduced-order models of single-well tests by operator inference after a change of variables that makes the reservoir equations polynomial. For a liquid with exponential permeability loss the lifted model is exactly quadratic. For a real gas the mass per unit pore volume makes the accumulation linear, and a cubic represents the flow potential. The well term and the wellbore equation are kept exact. The operators are learned from the right-hand side of the simulator evaluated at projected, perturbed, and scaled states. One parametric model covers the permeability through a time scale and the other parameters through known scalars, and it serves as the forward model of least-squares and Bayesian interpretation. The repository also includes the finite-volume simulators, the classical interpretation used for comparison, and the scripts that reproduce every table and figure in the paper.

### Contents

| Folder | Contents |
| --- | --- |
| `code/` | simulators, reduced models, studies, and figure scripts |
| `data/results/` | results of every study, as read by the figure scripts |
| `data/field/` | transcribed field table of Kikani and Pedrosa (1991) |
| `figures/` | Figs. 1–14 |

The main modules in `code/` are

| Module | Contents |
| --- | --- |
| `fom.py` | finite-volume simulator for a slightly compressible liquid with stress-sensitive permeability |
| `gasfom.py` | finite-volume simulator for a real gas with stress sensitivity, non-Darcy flow, and wellbore storage |
| `gaspvt.py` | deviation factor, viscosity, and pseudo-pressure tables |
| `lifted.py` | exact quadratic lift of the liquid model |
| `opinf.py` | operator inference and POD-Galerkin for the lifted liquid model, fixed and parametric |
| `gaslift.py` | mass lift of the gas model, polynomial potential, and the gas reduced models |
| `liquid_rom.py` | parametric liquid model as the forward model of the inversion (`ForwardROM`) |
| `analytic.py` | solutions with storage and skin, Stehfest inversion, and the solutions of Pedrosa (1986) and Kikani and Pedrosa (1991) |
| `tikzfig.py` | figure frame in pgfplots |

### Setup

```bash
conda env create -f environment.yml
conda activate opinf-well-tests
```

The figures need `pdflatex` with the `pgfplots` and `standalone` packages (TeX Live or MiKTeX). All scripts are run from `code/`.

### Reproducing the paper

Every study writes its results to `data/results/`. The stored results are those of the paper, so the figures can be rebuilt without rerunning any study.

```bash
cd code
python make_figures.py
```

The studies are run in the order below. Simulator runs, training states, and fitted operators go to `data/runs/`, which takes about 1.3 GB and is not stored in the repository. The gas and field studies keep each finished simulator run there and skip it when restarted.

| Step | Script | Output | Used in |
| ---: | --- | --- | --- |
| 1 | `liquid_verify.py` | `liquid_verify.json` | liquid simulator against analytical solutions (Sec. 4.4) |
| 2 | `liquid_runs.py` | `data/runs/` | training, validation, and reference tests (Sec. 4.1) |
| 3 | `liquid_param_runs.py` | `data/runs/` | design and off-design runs over skin and storage (Sec. 4.1) |
| 4 | `liquid_classical.py` | `liquid_classical.json`, `liquid_classical_control.json` | Figs. 5 and 8 |
| 5 | `liquid_first_order.py` | `liquid_first_order.json` | Fig. 5 |
| 6 | `liquid_param_study.py` | `liquid_param_study.json` | Figs. 6 and 7, Table 1 |
| 7 | `liquid_no_lift.py` | `liquid_no_lift.json` | Fig. 6 |
| 8 | `reprojection_checks.py` | `reprojection_checks.json` | operators and time discretization (Sec. 5.2) |
| 9 | `closure_residual.py` | `closure_residual.json` | closure term of snapshot inference (Sec. 5.2) |
| 10 | `liquid_rom.py` | `data/runs/param_rom_r14.npz` | forward model of steps 11 and 12 |
| 11 | `liquid_inversion.py` | `liquid_inversion_lm.json`, `liquid_inversion_mcmc.json`, `liquid_inversion_posteriors.npz`, `liquid_inversion_reweight.json` | Figs. 8 and 9 |
| 12 | `liquid_heterogeneous.py` | `liquid_heterogeneous.json`, `liquid_heterogeneous_field.npz` | Fig. 10, Table 1 |
| 13 | `liquid_timing_fom.py` | `liquid_fom_timing.json` | Fig. 7, Table 1 |
| 14 | `liquid_timing_rom.py` | `liquid_rom_timing.json` | Fig. 7, Table 1 |
| 15 | `zfactor_check.py` | `zfactor_check.json` | deviation factor against Hall and Yarborough (Sec. 4.2) |
| 16 | `gas_verify.py` | `gas_verify.json` | Fig. 4 |
| 17 | `gas_classical.py` | `gas_classical.json` | Fig. 5, Table 2 |
| 18 | `gas_single_case.py` | `gas_single_case.json`, `gas_single_case_curves.npz` | Fig. 11 |
| 19 | `gas_param.py` | `gas_param.json` | Fig. 12, Table 1 |
| 20 | `gas_fresh_tests.py` | `gas_fresh_tests.json` | second test set (Sec. 5.3) |
| 21 | `lift_checks.py` | `lift_checks.json` | cubic potential and scaled time (Secs. 4.2 and 4.4) |
| 22 | `abs_errors.py` | `abs_errors.json` | errors in psi (Secs. 5.2 and 5.3) |
| 23 | `offline_timing.py` | `offline_timing.json` | training cost (Sec. 5.3) |
| 24 | `gas_inversion.py` | `gas_inversion.json` | Fig. 13, Table 2 |
| 25 | `field_buildup.py` | `field_buildup.json` | Fig. 14 |
| 26 | `field_late_fit.py` | `field_late_fit.json` | Fig. 14 |
| 27 | `field_viscosity.py` | `field_viscosity.json` | gas viscosity of the field model (Sec. 6) |
| 28 | `gas_figdata.py` | `gas_figdata.npz` | Figs. 4 and 12–14 |
| 29 | `make_figures.py` | `figures/*.pdf` | Figs. 1–14 |

`run_all.sh` and `run_all.bat` run all steps in this order. Steps 2–4, 11, 19, and 25 are the longest. Step 11 runs the Markov chains and the full-model check in parallel processes.

### Field data

`data/field/kikani1991_table3_buildup.csv` is the buildup of the geopressured gas well in Table 3 of J. Kikani and O. A. Pedrosa Jr. (1991), *Perturbation analysis of stress-sensitive reservoirs*, SPE Formation Evaluation 6(3), 379–386, transcribed from the printed table. The comment lines give the rock and fluid data of the paper.

### License

The code is released under the MIT License (`LICENSE`).
