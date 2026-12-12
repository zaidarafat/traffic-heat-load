@echo off
REM Paper 2, revision after the review of Paper 1 (pre-specified 10 Dec 2026).
REM   31_csdi.py             CSDI (official code, settings of its paper) as an additional conditional generator (GPU)
REM   30_revision_analysis.py baselines under the same null, estimator sensitivity, thermal downstream link (AUC),
REM                          exchangeability diagnostic; reuses the stored synthetic series (CPU, several workers)
REM Every step can be restarted: finished parts are skipped.
pip install linear_attention_transformer pyyaml scikit-learn >nul 2>&1

REM --- part 1: CSDI on the main origin (development and confirmation halves)
python 31_csdi.py --tag services      --data data/p2_services.npz --split 0
python 31_csdi.py --tag services_conf --data data/p2_services.npz --split 1

REM --- part 2: revision analysis on every test day and half
python 30_revision_analysis.py --tag services         --data data/p2_services.npz    --split 0
python 30_revision_analysis.py --tag services_conf    --data data/p2_services.npz    --split 1
python 30_revision_analysis.py --tag services_o2      --data data/p2_services_o2.npz --split 0
python 30_revision_analysis.py --tag services_conf_o2 --data data/p2_services_o2.npz --split 1
python 30_revision_analysis.py --tag services_o3      --data data/p2_services_o3.npz --split 0
python 30_revision_analysis.py --tag services_conf_o3 --data data/p2_services_o3.npz --split 1
python 30_revision_analysis.py --all
echo.
echo REVISION PART 1-2 DONE (send results\revision_combined\summary_combined.txt)
echo.

REM --- part 3: CSDI on the two further test days, then their analysis again
python 31_csdi.py --tag services_o2      --data data/p2_services_o2.npz --split 0
python 31_csdi.py --tag services_conf_o2 --data data/p2_services_o2.npz --split 1
python 31_csdi.py --tag services_o3      --data data/p2_services_o3.npz --split 0
python 31_csdi.py --tag services_conf_o3 --data data/p2_services_o3.npz --split 1
python 30_revision_analysis.py --tag services_o2      --data data/p2_services_o2.npz --split 0 --recompute
python 30_revision_analysis.py --tag services_conf_o2 --data data/p2_services_o2.npz --split 1 --recompute
python 30_revision_analysis.py --tag services_o3      --data data/p2_services_o3.npz --split 0 --recompute
python 30_revision_analysis.py --tag services_conf_o3 --data data/p2_services_o3.npz --split 1 --recompute
python 30_revision_analysis.py --all
echo.
echo ALL PAPER 2 REVISION RUNS DONE
pause
