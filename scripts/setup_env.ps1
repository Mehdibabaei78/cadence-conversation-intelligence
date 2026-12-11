$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

if (-not (Test-Path "backend\.venv\Scripts\python.exe")) {
    py -3.12 -m venv backend\.venv
}

.\backend\.venv\Scripts\python -m pip install --upgrade pip
.\backend\.venv\Scripts\pip install -r backend\requirements.txt
.\backend\.venv\Scripts\python backend\cli.py preload-models

Set-Location "$root\frontend"
npm install
Set-Location $root
Write-Host "Setup complete!" -ForegroundColor Green
