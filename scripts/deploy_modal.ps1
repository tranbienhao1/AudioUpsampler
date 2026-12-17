param(
    [string]$ApiKey = "",
    [string]$GpuType = "L4"
)

$ErrorActionPreference = "Stop"

if ([string]::IsNullOrWhiteSpace($ApiKey)) {
    $bytes = New-Object byte[] 24
    [System.Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($bytes)
    $ApiKey = ([System.Convert]::ToBase64String($bytes) -replace '[+/=]', '')
}

Write-Host "[1/5] Installing modal CLI..."
py -m pip install -U modal
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "[2/5] Authenticating Modal account (browser login if not signed in)..."
py -m modal setup
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "[3/5] Creating Modal Secret 'audio-upsampler-api-key'..."
py -m modal secret create audio-upsampler-api-key "AUDIO_UPSAMPLER_API_KEY=$ApiKey" --force
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "[4/5] Creating Modal Volume 'audio-upsampler-models' and uploading models/..."
py -m modal volume create audio-upsampler-models
if ($LASTEXITCODE -ne 0) {
    Write-Host "Volume may already exist; continuing upload..."
}
py -m modal volume put audio-upsampler-models ".\models" "/" --force
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "[5/5] Deploying Modal Serverless GPU ($GpuType)..."
$env:MODAL_GPU_TYPE = $GpuType
py -m modal deploy core/modal_server.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host ""
Write-Host "============================================================"
Write-Host "DEPLOY COMPLETE! Copy URL printed above + this API Key:"
Write-Host "API Key (X-API-Key): $ApiKey"
Write-Host "============================================================"
