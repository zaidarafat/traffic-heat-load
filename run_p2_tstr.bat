@echo off
REM Paper 2, revision for the dissertation topic (pre-specified 17 Dec 2026): train on generated CPU, test on real CPU.
REM CPU only (scikit-learn), about 30 minutes per test day and half. Every step can be restarted.
pip install scikit-learn >nul 2>&1
python 33_tstr_services.py --tag services         --data data/p2_services.npz    --split 0 --workers 3
python 33_tstr_services.py --tag services_conf    --data data/p2_services.npz    --split 1 --workers 3
python 33_tstr_services.py --tag services_o2      --data data/p2_services_o2.npz --split 0 --workers 3
python 33_tstr_services.py --tag services_conf_o2 --data data/p2_services_o2.npz --split 1 --workers 3
python 33_tstr_services.py --tag services_o3      --data data/p2_services_o3.npz --split 0 --workers 3
python 33_tstr_services.py --tag services_conf_o3 --data data/p2_services_o3.npz --split 1 --workers 3
python 33_tstr_services.py --all
echo.
echo PAPER 2 TSTR DONE (send results\tstr_services\summary_tstr_all.txt)
echo.
pause
