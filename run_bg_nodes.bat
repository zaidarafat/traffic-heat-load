@echo off
REM Paper 2: node background heat load (13-day node CPU, 5 min, daily period) through the Paper 1 pipeline
python 22_export_nodes.py
if errorlevel 1 exit /b 1
python 02_generate.py --data data/p2_bg_nodes.npz --mode full
python 12_real_test.py --data data/p2_bg_nodes.npz
python 06_defect_benchmark.py --data data/p2_bg_nodes.npz --mode full --published 5
python 13_horizon_check.py data/p2_bg_nodes.npz
echo.
echo BACKGROUND NODES DONE
pause
