@echo off
setlocal EnableExtensions DisableDelayedExpansion
set "ROOT=%~dp0"
set "PYTHONUTF8=1"
set "PYTHONNOUSERSITE=1"
set "PYTHONPATH="
set "PYTHONHOME="
if exist "%ROOT%runtime\python.exe" goto portable
if exist "%ROOT%.venv\Scripts\python.exe" goto source
echo Please extract the complete Silverlay folder before running Benchmark.cmd. 1>&2
echo Run Install.cmd once, or Setup.cmd with CPython 3.12. 1>&2
if not defined SILVERLAY_UNATTENDED pause
exit /b 2
:portable
"%ROOT%runtime\python.exe" -I -B -X utf8 -u "%ROOT%app\tools\benchmark_device.py" %*
goto result
:source
"%ROOT%.venv\Scripts\python.exe" -I -B -X utf8 -u "%ROOT%app\tools\benchmark_device.py" %*
:result
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" echo Some checks could not finish. See the local report or run Diagnose.cmd. 1>&2
if not defined SILVERLAY_UNATTENDED pause
exit /b %RC%
