@echo off
setlocal EnableExtensions DisableDelayedExpansion
set "ROOT=%~dp0"
set "PYTHONUTF8=1"
set "PYTHONNOUSERSITE=1"
set "PYTHONHOME="
set "PYTHONPATH="
if exist "%ROOT%runtime\python.exe" goto portable
if exist "%ROOT%.venv\Scripts\python.exe" goto source
echo Missing portable runtime or source .venv. 1>&2
exit /b 2
:portable
"%ROOT%runtime\python.exe" -I -B -X utf8 "%ROOT%app\tools\studio_batch.py" %*
exit /b %ERRORLEVEL%
:source
"%ROOT%.venv\Scripts\python.exe" -B -X utf8 "%ROOT%app\tools\studio_batch.py" %*
exit /b %ERRORLEVEL%
