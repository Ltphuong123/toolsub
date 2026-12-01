param([ValidateSet('Stop','Start')][string]$Action)
$ErrorActionPreference = 'Stop'
$projectDir = Split-Path -Parent $PSScriptRoot
if ($Action -eq 'Start') {
    & (Join-Path $projectDir 'start-voxcpm.ps1')
    exit
}
$pidFile = Join-Path $projectDir '.runtime\server.pid'
$expectedPython = Join-Path $projectDir '.venv\Scripts\python.exe'
$listener = Get-NetTCPConnection -LocalPort 8808 -State Listen -ErrorAction SilentlyContinue
if (-not (Test-Path -LiteralPath $pidFile)) {
    if ($listener) { throw 'Cannot identify the backend on port 8808; leaving it running.' }
    exit
}
$backendProcessId = [int](Get-Content -LiteralPath $pidFile)
$owned = Get-Process -Id $backendProcessId -ErrorAction SilentlyContinue
if (-not $owned -or $owned.Path -ne $expectedPython) {
    if ($listener) { throw 'Unexpected backend process; leaving it running.' }
    exit
}
& taskkill /PID $backendProcessId /T /F
if ($LASTEXITCODE -ne 0) { throw 'Could not stop the project backend.' }
