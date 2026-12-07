# Launch VoltMetric AI Backend (FastAPI :8000) and Frontend (Next.js :3000) in separate PowerShell windows
$root = Split-Path -Parent $MyInvocation.MyCommand.Path

Write-Host "Starting VoltMetric AI Backend (FastAPI on http://127.0.0.1:8000)..." -ForegroundColor Cyan
Start-Process powershell -ArgumentList "-NoExit", "-Command", "Set-Location '$root'; .\ml_pipeline\.venv\Scripts\uvicorn.exe backend.app.main:app --reload --port 8000"

Write-Host "Starting VoltMetric AI Frontend (Next.js on http://localhost:3000)..." -ForegroundColor Green
Start-Process powershell -ArgumentList "-NoExit", "-Command", "Set-Location '$root\frontend'; npm run dev"
