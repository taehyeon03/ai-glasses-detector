param(
    [string]$AssetRoot = 'C:\workspace\ai-glasses-assets'
)

$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
$AssetRoot = [IO.Path]::GetFullPath($AssetRoot)
$envRoot = Join-Path $AssetRoot 'envs\mobileclip-cu128'
$python = Join-Path $envRoot 'Scripts\python.exe'
$revision = '48faa0fea4b08d74188b3841771aca6ff2c92852'
$logDir = Join-Path $AssetRoot 'logs'
$logPath = Join-Path $logDir ("mobileclip-setup-{0}-{1}.log" -f (Get-Date -Format 'yyyyMMdd-HHmmss'), $PID)

function Invoke-ProjectPython {
    & $python @args
    if ($LASTEXITCODE -ne 0) {
        throw "Python failed with exit code $LASTEXITCODE."
    }
}

New-Item -ItemType Directory -Path $logDir -Force | Out-Null
Start-Transcript -LiteralPath $logPath | Out-Null
Write-Host "Log: $logPath"
Push-Location -LiteralPath $repoRoot
try {
    Write-Host '[1/4] Checking the dedicated Python environment.'
    if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
        & python -m venv $envRoot
        if ($LASTEXITCODE -ne 0) { throw 'Python environment creation failed.' }
    }

    Write-Host '[2/4] Fetching and verifying the official model weights.'
    Invoke-ProjectPython -m scripts.fetch_assets --root $AssetRoot --only models

    Write-Host '[3/4] Installing CUDA PyTorch and the pinned MobileCLIP implementation.'
    Invoke-ProjectPython -m pip install 'torch==2.8.0+cu128' 'torchvision==0.23.0+cu128' --index-url https://download.pytorch.org/whl/cu128
    Invoke-ProjectPython -m pip install "git+https://github.com/apple-aiml-research/ml-mobileclip.git@$revision"
    Invoke-ProjectPython -m pip check

    Write-Host '[4/4] Verifying one MobileCLIP training step on CUDA.'
    Invoke-ProjectPython -m scripts.smoke_mobileclip --root $AssetRoot
}
catch {
    Write-Host $_.Exception.Message
    throw
}
finally {
    Pop-Location
    Stop-Transcript | Out-Null
}
