@echo off
setlocal
cd /d "%~dp0"
set "MAAPETIT_ROOT=%~dp0"
set "MAAFW_BINARY_PATH=%~dp0maafw"
"%~dp0python\python.exe" -B -X utf8 -m maapetit.agent.action.pond_compare --open
if errorlevel 1 pause
