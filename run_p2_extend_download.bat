@echo off
REM Paper 2 revision (17 Nov 2026): two more days of the v2022 trace (hours 72-120) for rolling-origin replication.
REM Resumes the 72-hour download (only the new archives are fetched). Keeps the 72-hour file untouched.
python 10_get_ms2022.py --hours 120 --ids data/p2_services.npz --out data/alibaba_ms2022_120h.npz
echo.
echo MS2022 120H DONE
pause
