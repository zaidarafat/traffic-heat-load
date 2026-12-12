@echo off
REM Paper 2: confirmation half with all methods frozen (16 Nov 2026)
python 21_coupling.py --split 1
python 23_service_generate.py --mode full --split 1
python 24_service_eval.py --split 1
python 22_export_nodes.py --split 1
python 02_generate.py --data data/p2_bg_nodes_conf.npz --mode full
python 12_real_test.py --data data/p2_bg_nodes_conf.npz
python 06_defect_benchmark.py --data data/p2_bg_nodes_conf.npz --mode full --published 5
python 13_horizon_check.py data/p2_bg_nodes_conf.npz
echo.
echo PAPER2 CONFIRMATION DONE
pause
