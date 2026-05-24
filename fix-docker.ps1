# Quick Docker Desktop Recovery Script
# Run this whenever you get the "named pipe" error

Write-Host "🔧 Fixing Docker Desktop connection..." -ForegroundColor Yellow

# Kill Docker Desktop
Write-Host "Stopping Docker Desktop..." -ForegroundColor Cyan
Get-Process | Where-Object {$_.ProcessName -like "*Docker*"} | Stop-Process -Force 2>$null

# Shutdown WSL2
Write-Host "Shutting down WSL2..." -ForegroundColor Cyan
wsl --shutdown

# Wait a moment
Start-Sleep -Seconds 3

# Restart Docker Desktop
Write-Host "Starting Docker Desktop..." -ForegroundColor Cyan
Start-Process "C:\Program Files\Docker\Docker\Docker Desktop.exe"

# Wait for it to be ready
Write-Host "Waiting for Docker to initialize (45 seconds)..." -ForegroundColor Cyan
Start-Sleep -Seconds 45

# Test connection
Write-Host "Testing Docker connection..." -ForegroundColor Cyan
$result = docker version 2>&1
if ($LASTEXITCODE -eq 0) {
    Write-Host "✅ Docker is ready!" -ForegroundColor Green
    
    # Restart containers
    Write-Host "Starting containers..." -ForegroundColor Cyan
    docker-compose up postgres mlflow -d
    
    Write-Host "✅ All services restored!" -ForegroundColor Green
    Write-Host "PostgreSQL: localhost:5432" -ForegroundColor White
    Write-Host "MLflow: http://localhost:5000" -ForegroundColor White
} else {
    Write-Host "❌ Docker failed to start. Try restarting manually." -ForegroundColor Red
}
