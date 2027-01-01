@echo off
rem Runs every study of the paper in order and rebuilds the figures.
cd /d "%~dp0code"
python liquid_verify.py || exit /b 1
python liquid_runs.py || exit /b 1
python liquid_param_runs.py || exit /b 1
python liquid_classical.py || exit /b 1
python liquid_first_order.py || exit /b 1
python liquid_param_study.py || exit /b 1
python liquid_no_lift.py || exit /b 1
python reprojection_checks.py || exit /b 1
python closure_residual.py || exit /b 1
python liquid_rom.py || exit /b 1
python liquid_inversion.py || exit /b 1
python liquid_heterogeneous.py || exit /b 1
python liquid_timing_fom.py || exit /b 1
python liquid_timing_rom.py || exit /b 1
python zfactor_check.py || exit /b 1
python gas_verify.py || exit /b 1
python gas_classical.py || exit /b 1
python gas_single_case.py || exit /b 1
python gas_param.py || exit /b 1
python gas_fresh_tests.py || exit /b 1
python lift_checks.py || exit /b 1
python abs_errors.py || exit /b 1
python offline_timing.py || exit /b 1
python gas_inversion.py || exit /b 1
python field_buildup.py || exit /b 1
python field_late_fit.py || exit /b 1
python field_viscosity.py || exit /b 1
python gas_figdata.py || exit /b 1
python make_figures.py || exit /b 1
