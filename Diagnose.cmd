@echo off
setlocal EnableExtensions DisableDelayedExpansion
set "ROOT=%~dp0"
set "PYTHONUTF8=1"
set "PYTHONNOUSERSITE=1"
set "PYTHONPATH="
set "PYTHONHOME="
set "OUT=%LOCALAPPDATA%\Silverlay\Diagnostics"
if not defined LOCALAPPDATA set "OUT=%TEMP%\Silverlay\Diagnostics"
if not exist "%OUT%" mkdir "%OUT%"
set "REPORT=%OUT%\DeviceCheck-%RANDOM%-%RANDOM%.json"
if exist "%ROOT%runtime\python.exe" goto portable
if exist "%ROOT%.venv\Scripts\python.exe" goto source
echo Please extract the entire ZIP before launching Silverlay. 1>&2
echo Run Install.cmd once, or Setup.cmd with CPython 3.12. 1>&2
if not defined SILVERLAY_UNATTENDED pause
exit /b 2
:portable
"%ROOT%runtime\python.exe" -I -B -X utf8 "%ROOT%app\tools\verify_windows_runtime.py" --report "%REPORT%" %*
goto result
:source
"%ROOT%.venv\Scripts\python.exe" -B -X utf8 "%ROOT%app\tools\doctor.py" --report "%REPORT%" %*
:result
set "RC=%ERRORLEVEL%"
echo.
echo Report: "%REPORT%"
if not "%RC%"=="0" echo Some checks did not pass. 1>&2
if not defined SILVERLAY_UNATTENDED pause
exit /b %RC%
