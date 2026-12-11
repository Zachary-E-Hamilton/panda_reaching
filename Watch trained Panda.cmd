@echo off
setlocal
wsl.exe -d Ubuntu-22.04 --cd "%~dp0." -- bash reach/watch.sh %*
if errorlevel 1 pause

