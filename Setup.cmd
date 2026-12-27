@echo off
setlocal EnableExtensions DisableDelayedExpansion
set "ROOT=%~dp0"
set "PYTHONUTF8=1"
set "PYTHONNOUSERSITE=1"
set "PYTHONPATH="
set "PYTHONHOME="
if exist "%ROOT%runtime\python.exe" goto checkinstalled
if exist "%ROOT%.venv\Scripts\python.exe" goto install
py -3.12 -c "import sys; assert sys.maxsize > 2**32" >nul 2>&1
if errorlevel 1 goto fallback
py -3.12 -m venv "%ROOT%.venv"
if errorlevel 1 goto failed
goto install
:fallback
python -c "import sys; assert sys.version_info[:2] == (3,12) and sys.maxsize > 2**32" >nul 2>&1
if errorlevel 1 goto missing
python -m venv "%ROOT%.venv"
if errorlevel 1 goto failed
:install
set "VENV=%ROOT%.venv\Scripts\python.exe"
"%VENV%" -c "import sys; assert sys.version_info[:2] == (3,12) and sys.maxsize > 2**32"
if errorlevel 1 goto missing
"%VENV%" -m pip install --disable-pip-version-check --require-hashes --only-binary=:all: -r "%ROOT%app\requirements-win-amd64.txt"
if errorlevel 1 goto failed
"%VENV%" -m pip check
if errorlevel 1 goto failed
goto ready
:checkinstalled
"%ROOT%runtime\python.exe" -I -B -X utf8 "%ROOT%app\tools\verify_windows_runtime.py"
if errorlevel 1 goto failed
:ready
echo Silverlay is ready. Run Start.cmd.
if not defined SILVERLAY_UNATTENDED pause
exit /b 0
:missing
echo Source setup requires CPython 3.12 x64. 1>&2
echo https://www.python.org/downloads/windows/ 1>&2
goto failed
:failed
echo Setup did not complete. Review the error above or try Install.cmd in a new directory. 1>&2
if not defined SILVERLAY_UNATTENDED pause
exit /b 1
