@echo off
REM Paper 2, RQ3: thermal consequence of generator errors (both halves)
python 25_thermal.py
python 25_thermal.py --split 1
echo.
echo THERMAL DONE
pause
