#!/bin/sh
# Runs every study of the paper in order and rebuilds the figures.
set -e
cd "$(dirname "$0")/code"
python liquid_verify.py
python liquid_runs.py
python liquid_param_runs.py
python liquid_classical.py
python liquid_first_order.py
python liquid_param_study.py
python liquid_no_lift.py
python reprojection_checks.py
python closure_residual.py
python liquid_rom.py
python liquid_inversion.py
python liquid_heterogeneous.py
python liquid_timing_fom.py
python liquid_timing_rom.py
python zfactor_check.py
python gas_verify.py
python gas_classical.py
python gas_single_case.py
python gas_param.py
python gas_fresh_tests.py
python lift_checks.py
python abs_errors.py
python offline_timing.py
python gas_inversion.py
python field_buildup.py
python field_late_fit.py
python field_viscosity.py
python gas_figdata.py
python make_figures.py
