@echo off
setlocal EnableExtensions DisableDelayedExpansion
set "SILVERLAY_INSTALL_ROOT=%~dp0"
set "SILVERLAY_OFFLINE=0"
if /I "%~1"=="--offline" set "SILVERLAY_OFFLINE=1"
if exist "%~dp0runtime\python.exe" goto verify
if /I "%PROCESSOR_ARCHITECTURE%"=="AMD64" goto setup
if /I "%PROCESSOR_ARCHITEW6432%"=="AMD64" goto setup
echo Silverlay needs Windows x64. 1>&2
goto failed
:setup
echo Silverlay 0.7.1 Beta 1 - Windows x64
echo First install checks the SHA-256 of all runtime downloads. No admin rights needed.
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoLogo -NoProfile -NonInteractive -Command ^
 ";" ^
 "$ErrorActionPreference = 'Stop';" ^
 "$ProgressPreference = 'SilentlyContinue';" ^
 "$root = $env:SILVERLAY_INSTALL_ROOT;" ^
 "$cache = Join-Path $root '.install-cache';" ^
 "$downloads = Join-Path $cache 'downloads';" ^
 "$dest = Join-Path $root 'runtime';" ^
 "$builder = Join-Path $root 'app/tools/build_windows_runtime.py';" ^
 "$archive = Join-Path $downloads 'python-3.12.10-embed-amd64.zip';" ^
 "$digest = '4acbed6dd1c744b0376e3b1cf57ce906f9dc9e95e68824584c8099a63025a3c3';" ^
 "$source = 'https://www.python.org/ftp/python/3.12.10/python-3.12.10-embed-amd64.zip';" ^
 "if (Test-Path -LiteralPath $dest) { throw 'Existing runtime folder. Use Diagnose.cmd or a fresh directory.' };" ^
 "if (!(Test-Path -LiteralPath $builder -PathType Leaf)) { throw 'Extract the entire ZIP first.' };" ^
 "[void][IO.Directory]::CreateDirectory($downloads);" ^
 "$temp = Join-Path $cache ([Guid]::NewGuid().ToString('N'));" ^
 "[void][IO.Directory]::CreateDirectory($temp);" ^
 "try {" ^
 "    $opts = @();" ^
 "    if ($env:SILVERLAY_OFFLINE -eq '1') { $opts += '--offline' };" ^
 "    if (!(Test-Path -LiteralPath $archive -PathType Leaf)) {" ^
 "        if ($env:SILVERLAY_OFFLINE -eq '1') { throw 'Missing CPython ZIP in the offline cache.' };" ^
 "        [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12;" ^
 "        $incoming = Join-Path $temp 'python.zip';" ^
 "        Write-Host 'Downloading CPython 3.12.10 x64 from python.org...';" ^
 "        Invoke-WebRequest -UseBasicParsing -Uri $source -OutFile $incoming -TimeoutSec 180;" ^
 "        if ((Get-FileHash -LiteralPath $incoming -Algorithm SHA256).Hash -ne $digest) { throw 'CPython download did not match the lock.' };" ^
 "        [IO.File]::Move($incoming, $archive);" ^
 "    };" ^
 "    if ((Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash -ne $digest) { throw 'Incorrect CPython ZIP. Check .install-cache/downloads.' };" ^
 "    Add-Type -AssemblyName System.IO.Compression.FileSystem;" ^
 "    [IO.Compression.ZipFile]::ExtractToDirectory($archive,$temp);" ^
 "    $exe = Join-Path $temp 'python.exe';" ^
 "    & $exe -I -B -X utf8 -u $builder --dest $dest --cache $cache @opts;" ^
 "    if ($LASTEXITCODE -ne 0) { throw 'Runtime setup failed. Check the error above.' };" ^
 "} finally {" ^
 "    Remove-Item -LiteralPath $temp -Recurse -Force;" ^
 "};"
if errorlevel 1 goto failed
:verify
echo Checking the local runtime, imaging libraries and models...
"%~dp0runtime\python.exe" -I -B -X utf8 "%~dp0app\tools\verify_windows_runtime.py"
if errorlevel 1 goto failed
echo Silverlay is ready. Run Silverlay.exe or Start.cmd.
if not defined SILVERLAY_UNATTENDED pause
exit /b 0
:failed
echo Setup was not completed. See the message above and docs\INSTALL.md. 1>&2
if not defined SILVERLAY_UNATTENDED pause
exit /b 1
