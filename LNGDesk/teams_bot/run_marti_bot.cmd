@echo off
rem Start the Marti Teams bot worker. Leave this window open; Ctrl+C stops it.
rem Needs the Bloomberg Terminal logged in on this PC, and ANTHROPIC_API_KEY set
rem (user environment variable) unless the Claude login is used.
cd /d C:\Marti\BGN_LNG
title Marti Teams bot
C:\Marti\env_local\Scripts\python.exe -m LNGDesk.teams_bot run
pause
