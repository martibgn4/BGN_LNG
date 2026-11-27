@echo off
rem Morning brief: refresh Bloomberg market data, then build outputs\brief\lng_brief_<date>.html.
rem All output is appended to data\live\logs\morning_brief.log (git-ignored); the end of this run is shown at the end.
rem Double-click it or schedule it. Exit codes: 0 ok, 1 brief built on stale data (refresh failed), 2/3 nothing built.
setlocal
set ROOT=%~dp0..
if not exist "%ROOT%\data\live\logs" mkdir "%ROOT%\data\live\logs"
set LOG=%ROOT%\data\live\logs\morning_brief.log
echo Building the LNG morning brief (about 7 minutes); log: %LOG%
echo ===== %DATE% %TIME% start >> "%LOG%"
"%ROOT%\..\..\env_local\Scripts\python.exe" "%ROOT%\scripts\run_morning_brief.py" %* >> "%LOG%" 2>&1
set RC=%ERRORLEVEL%
echo ===== %DATE% %TIME% end, exit code %RC% >> "%LOG%"
powershell -NoProfile -Command "Get-Content -Path '%LOG%' -Tail 12 | Select-String -NotMatch '\"level\": \"INFO\"'"
exit /b %RC%
