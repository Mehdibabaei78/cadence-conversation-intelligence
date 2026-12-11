$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

Write-Host "Starting Cadence Backend on http://127.0.0.1:8000 ..." -ForegroundColor Cyan
$backendProc = Start-Process -FilePath "$root\backend\.venv\Scripts\python.exe" `
    -ArgumentList "backend\cli.py", "serve", "--host", "127.0.0.1", "--port", "8000" `
    -WorkingDirectory $root -PassThru

Write-Host "Starting Cadence Frontend on http://127.0.0.1:5173 ..." -ForegroundColor Cyan
$frontendProc = Start-Process -FilePath "npm.cmd" `
    -ArgumentList "run", "dev" `
    -WorkingDirectory "$root\frontend" -PassThru

Write-Host "Cadence is running! Open http://localhost:5173 in your browser." -ForegroundColor Green
Write-Host "Press Enter to stop both servers..."
Read-Host | Out-Null

Stop-Process -Id $backendProc.Id -ErrorAction SilentlyContinue
Stop-Process -Id $frontendProc.Id -ErrorAction SilentlyContinue
