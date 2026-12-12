@echo off
REM Paper 2, RQ2: traffic-conditioned service CPU generators and their adequacy test (development services)
python 23_service_generate.py --mode full
python 24_service_eval.py
echo.
echo SERVICES DONE
pause
