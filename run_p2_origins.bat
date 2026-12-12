@echo off
REM Paper 2 revision: rolling-origin replication (test days hours 72-96 and 96-120), all methods frozen.
REM Run after run_p2_extend_download.bat has finished. About 12 hours on the GPU.
python 28_prepare_origins.py
for %%O in (2 3) do (
  python 23_service_generate.py --mode full --data data/p2_services_o%%O.npz --split 0 --tag services_o%%O
  python 24_service_eval.py --data data/p2_services_o%%O.npz --split 0 --tag services_o%%O
  python 25_thermal.py --data data/p2_services_o%%O.npz --split 0 --tag services_o%%O
  python 26_chain.py --data data/p2_services_o%%O.npz --split 0 --tag services_o%%O
  python 23_service_generate.py --mode full --data data/p2_services_o%%O.npz --split 1 --tag services_conf_o%%O
  python 24_service_eval.py --data data/p2_services_o%%O.npz --split 1 --tag services_conf_o%%O
  python 25_thermal.py --data data/p2_services_o%%O.npz --split 1 --tag services_conf_o%%O
  python 26_chain.py --data data/p2_services_o%%O.npz --split 1 --tag services_conf_o%%O
)
echo.
echo ORIGINS DONE
pause
