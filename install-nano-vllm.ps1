$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$projectDir = $PSScriptRoot
Set-Location -LiteralPath $projectDir
$env:PYTHONUTF8 = '1'
$env:UV_HTTP_TIMEOUT = '300'
$nanoPython = Join-Path $projectDir '.venv-nano\Scripts\python.exe'
$mainPython = Join-Path $projectDir '.venv\Scripts\python.exe'
$sourceDir = Join-Path $projectDir 'tools\nanovllm-voxcpm'
$sourceCommit = '5fa1d74d7ad6072661d3c3da02ac734a752a993b'
$wheelName = 'flash_attn-2.8.2+cu128torch2.8-cp311-cp311-win_amd64.whl'
$wheelDir = Join-Path $projectDir '.downloads\nano'
$wheelPath = Join-Path $wheelDir $wheelName
$wheelHash = 'FE9B1B901EA3B60C10DAC362A86D490D6385BDCE0714B1BE7311DF7708C5E16F'

function Invoke-CheckedUv {
    & uv @args
    if ($LASTEXITCODE -ne 0) { throw "uv failed with exit code $LASTEXITCODE" }
}

Get-Command uv -ErrorAction Stop | Out-Null
if (-not (Test-Path -LiteralPath $mainPython)) { throw 'Missing main Python environment.' }
if (-not (Test-Path -LiteralPath $nanoPython)) {
    Invoke-CheckedUv venv --python $mainPython (Join-Path $projectDir '.venv-nano')
}
if (-not (Test-Path -LiteralPath (Join-Path $sourceDir '.git'))) {
    & git clone --no-checkout https://github.com/a710128/nanovllm-voxcpm.git $sourceDir
    if ($LASTEXITCODE -ne 0) { throw 'Cannot clone Nano-vLLM source.' }
    & git -C $sourceDir checkout --detach $sourceCommit
    if ($LASTEXITCODE -ne 0) { throw 'Cannot check out the pinned Nano-vLLM revision.' }
}
$actualCommit = (& git -C $sourceDir rev-parse HEAD).Trim()
if ($actualCommit -ne $sourceCommit) { throw "Unexpected source revision: $actualCommit. Preserve local edits and check the source first." }
New-Item -ItemType Directory -Force -Path $wheelDir | Out-Null
if (-not (Test-Path -LiteralPath $wheelPath)) {
    Write-Output 'Downloading matching FlashAttention Windows wheel...'
    $wheelUrl = 'https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/v0.4.10/flash_attn-2.8.2%2Bcu128torch2.8-cp311-cp311-win_amd64.whl'
    Invoke-WebRequest -UseBasicParsing -Uri $wheelUrl -OutFile $wheelPath -TimeoutSec 900
}
if ((Get-FileHash -Algorithm SHA256 -LiteralPath $wheelPath).Hash -ne $wheelHash) {
    throw 'FlashAttention SHA256 mismatch. Nothing was installed from this wheel.'
}
Write-Output 'Installing PyTorch 2.8 + CUDA 12.8 into .venv-nano...'
Invoke-CheckedUv pip install --python $nanoPython torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
Write-Output 'Installing Nano-vLLM, Triton and FlashAttention...'
Invoke-CheckedUv pip install --python $nanoPython --constraint (Join-Path $projectDir 'nano_trial\constraints.txt') --editable $sourceDir $wheelPath
& $nanoPython -u (Join-Path $projectDir 'nano_trial\check.py') --imports-only
if ($LASTEXITCODE -ne 0) { throw 'Nano-vLLM import check failed. See the traceback above.' }
Write-Output 'Nano-vLLM installed. Run test-nano-vllm.ps1 for the GPU/model trial.'
