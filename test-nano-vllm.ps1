param([switch]$Eager, [ValidateRange(1,50)][int]$Cues = 10, [string]$Srt = '', [string]$VoiceId = '', [ValidateRange(0.1,0.9)][double]$GpuMemoryUtilization = 0.9, [ValidateRange(512,8192)][int]$MaxModelLen = 1024, [ValidateRange(1,2000)][int]$MaxGenerateLength = 512)
$ErrorActionPreference = 'Stop'
$projectDir = $PSScriptRoot
Set-Location -LiteralPath $projectDir
$nanoPython = Join-Path $projectDir '.venv-nano\Scripts\python.exe'
$mainPython = Join-Path $projectDir '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $nanoPython)) { throw 'Run install-nano-vllm.ps1 first.' }
if (-not $Srt) { $Srt = Join-Path $projectDir 'nano_trial\sample.srt' }
if (-not (Test-Path -LiteralPath $Srt)) { throw "SRT file not found: $Srt" }
$Srt = (Resolve-Path -LiteralPath $Srt).Path
$env:PYTHONUTF8 = '1'
$env:HF_HUB_OFFLINE = '1'
$env:TRITON_CACHE_DIR = Join-Path $projectDir '.runtime\nano-triton'
$env:TORCHINDUCTOR_CACHE_DIR = Join-Path $projectDir '.runtime\nano-inductor'
$env:TORCH_COMPILE_DISABLE = '0'

function Stop-OwnedPython([string]$PidFile, [string]$ExpectedPython) {
    if (-not (Test-Path -LiteralPath $PidFile)) { return }
    $ownedProcessId = [int](Get-Content -LiteralPath $PidFile)
    $ownedProcess = Get-Process -Id $ownedProcessId -ErrorAction SilentlyContinue
    if (-not $ownedProcess) { return }
    if ($ownedProcess.Path -ne $ExpectedPython) {
        $port = if ($PidFile.EndsWith('server.pid')) { 8808 } else { 8809 }
        $listener = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue
        if (-not $listener) {
            Write-Output "Skipping stale PID $ownedProcessId; it is not this project's Python service."
            return
        }
        throw "Unexpected process in $PidFile; leaving it alone."
    }
    & taskkill /PID $ownedProcessId /T /F
    if ($LASTEXITCODE -ne 0) { throw "Could not stop process $ownedProcessId" }
}

# Check dependencies before taking the main tool offline.
& $nanoPython -u (Join-Path $projectDir 'nano_trial\check.py')
if ($LASTEXITCODE -ne 0) { throw 'Nano GPU dependency check failed; main tool was not stopped.' }
try {
    $health = Invoke-RestMethod -Uri 'http://127.0.0.1:8809/api/health' -TimeoutSec 3
    if ($health.active_jobs -ne 0) { throw 'The main tool is busy. Finish its jobs before testing Nano.' }
} catch [System.Net.WebException] {
    $uiListener = Get-NetTCPConnection -LocalPort 8809 -State Listen -ErrorAction SilentlyContinue
    if ($uiListener) { throw 'Cannot verify whether the main tool is idle.' }
}
$trialProcess = $null
try {
    Stop-OwnedPython (Join-Path $projectDir '.runtime\voice-studio.pid') $mainPython
    Stop-OwnedPython (Join-Path $projectDir '.runtime\server.pid') $mainPython
    $arguments = @('-u', ('"' + (Join-Path $projectDir 'nano_trial\run.py') + '"'), '--cues', "$Cues", '--srt', ('"' + $Srt + '"'), '--gpu-memory-utilization', $GpuMemoryUtilization.ToString([Globalization.CultureInfo]::InvariantCulture), '--max-model-len', "$MaxModelLen", '--max-generate-length', "$MaxGenerateLength")
    if ($VoiceId) { $arguments += @('--voice-id', $VoiceId) }
    if ($Eager) { $arguments += '--eager' }
    $trialProcess = Start-Process -FilePath $nanoPython -ArgumentList $arguments -WorkingDirectory $projectDir -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput (Join-Path $projectDir '.runtime\nano-trial.log') `
        -RedirectStandardError (Join-Path $projectDir '.runtime\nano-trial-error.log')
    # Keep the native handle open: Windows PowerShell's Wait-Process can leave
    # ExitCode null after a successful process exits.
    $null = $trialProcess.Handle
    Set-Content -LiteralPath (Join-Path $projectDir '.runtime\nano-trial.pid') -Value $trialProcess.Id
    if (-not $trialProcess.WaitForExit(900000)) { throw 'Nano trial timed out after 15 minutes.' }
    if ($trialProcess.ExitCode -ne 0) { throw 'Nano trial failed. See .runtime\nano-trial-error.log.' }
    Write-Output 'Nano trial completed successfully.'
} finally {
    if ($trialProcess) {
        $trialProcess.Refresh()
        if (-not $trialProcess.HasExited) {
            Stop-OwnedPython (Join-Path $projectDir '.runtime\nano-trial.pid') $nanoPython
        }
    }
    # Restore the normal UI/backend even if loading or benchmarking Nano fails.
    powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $projectDir 'start-voice-studio.ps1')
}
