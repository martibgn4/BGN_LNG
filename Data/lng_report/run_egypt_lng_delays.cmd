@echo off
:: Daily Egypt LNG delay monitor -- run by the Windows scheduled task
:: "Egypt LNG delays" (daily 10:00). Records the day in the local history
:: (output\egypt_lng\history) and writes the report next to it, including
:: egypt_lng_delays_latest.html. Every run is appended to logs\egypt_lng_delays.log.
::
:: Needs the Bloomberg Terminal logged in on this machine, which is why the task
:: runs only while the user is logged on.

setlocal
set REPO=%~dp0..\..
pushd "%REPO%"
set PYTHONPATH=%CD%
set PYTHONIOENCODING=utf-8
set LOGDIR=%CD%\output\egypt_lng\logs
if not exist "%LOGDIR%" mkdir "%LOGDIR%"

echo ===== %DATE% %TIME% ===== >> "%LOGDIR%\egypt_lng_delays.log"
"C:\Marti\python_tests_2\env_local\Scripts\python.exe" -m Data.lng_report.egypt_lng_delays >> "%LOGDIR%\egypt_lng_delays.log" 2>&1
set RC=%ERRORLEVEL%
echo ===== exit %RC% ===== >> "%LOGDIR%\egypt_lng_delays.log"
popd
exit /b %RC%
