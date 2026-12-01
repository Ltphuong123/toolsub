$ErrorActionPreference = 'Stop'
$toolsDirectory = Join-Path $PSScriptRoot 'tools'
$targetDirectory = Join-Path $toolsDirectory 'rubberband-4.0.0'
$executable = Join-Path $targetDirectory 'rubberband-4.0.0-gpl-executable-windows\rubberband.exe'
if (Test-Path -LiteralPath $executable -PathType Leaf) {
    Write-Output "Rubber Band R3 is ready: $executable"
    exit 0
}
New-Item -ItemType Directory -Force -Path $toolsDirectory | Out-Null
$archivePath = Join-Path $toolsDirectory ('rubberband-4.0.0-' + [guid]::NewGuid().ToString('N') + '.zip')
try {
    Invoke-WebRequest -UseBasicParsing -Uri 'https://breakfastquay.com/files/releases/rubberband-4.0.0-gpl-executable-windows.zip' -OutFile $archivePath
    $archiveHash = (Get-FileHash -LiteralPath $archivePath -Algorithm SHA256).Hash
    if ($archiveHash -ne 'F2D47FC64DBB42F6CC62EDF7933AC4FA89D8F0EF8B9CF97B6AFC263A7FE05644') {
        throw 'Rubber Band archive checksum does not match the official 4.0.0 download.'
    }
    Expand-Archive -LiteralPath $archivePath -DestinationPath $targetDirectory -Force
    if (-not (Test-Path -LiteralPath $executable -PathType Leaf)) { throw 'Rubber Band executable is missing after extraction.' }
    Write-Output "Installed Rubber Band R3: $executable"
} finally {
    Remove-Item -LiteralPath $archivePath -Force -ErrorAction SilentlyContinue
}
