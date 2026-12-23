@echo off
:: Daily global oil tanker snapshot -- for a Windows scheduled task.
:: Pulls the fleet from Bloomberg, rebuilds port calls and voyages, writes the
:: report to output\oil_tankers\reports (oil_tankers_latest.html is the newest).
:: Every run is appended to output\oil_tankers\logs\oil_tankers.log.
::
:: Needs the Bloomberg Terminal logged in on this machine, so the task must run
:: only while the user is logged on. Runs closer than 3 h apart are skipped.

setlocal
set REPO=%~dp0..
pushd "%REPO%"
set PYTHONPATH=%CD%
set PYTHONIOENCODING=utf-8
set LOGDIR=%CD%\output\oil_tankers\logs
if not exist "%LOGDIR%" mkdir "%LOGDIR%"

echo ===== %DATE% %TIME% ===== >> "%LOGDIR%\oil_tankers.log"
"C:\Marti\python_tests_2\env_local\Scripts\python.exe" -m OilTankerTracker.run_daily >> "%LOGDIR%\oil_tankers.log" 2>&1
set RC=%ERRORLEVEL%
echo ===== exit %RC% ===== >> "%LOGDIR%\oil_tankers.log"
popd
exit /b %RC%
