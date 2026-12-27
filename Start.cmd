@echo off
setlocal EnableExtensions DisableDelayedExpansion
set "ROOT=%~dp0"
set "PYTHONUTF8=1"
set "PYTHONNOUSERSITE=1"
set "PYTHONPATH="
set "PYTHONHOME="
if exist "%ROOT%runtime\python.exe" goto portable
if exist "%ROOT%.venv\Scripts\python.exe" goto source
echo Silverlay needs the runtime folder, or a local environment. 1>&2
echo Run Install.cmd once. Source with CPython 3.12: Setup.cmd. 1>&2
pause
exit /b 2
:portable
"%ROOT%runtime\python.exe" -I -B -X utf8 "%ROOT%app\main.py" %*
goto result
:source
"%ROOT%.venv\Scripts\python.exe" -B -X utf8 "%ROOT%app\main.py" %*
:result
set "RC=%ERRORLEVEL%"
if "%RC%"=="0" exit /b 0
echo Silverlay stopped with code %RC%. See Diagnose.cmd. 1>&2
pause
exit /b %RC%
