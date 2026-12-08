<#
.SYNOPSIS
  Cleanly stop llama-server and free 100% of VRAM and RAM (ready for gaming).
#>
$ErrorActionPreference = "SilentlyContinue"
$procs = Get-Process -Name "llama-server" -ErrorAction SilentlyContinue

if (-not $procs) {
    Write-Host "Qwen4 llama-server is not running. GPU is already free." -ForegroundColor Green
    nvidia-smi --query-gpu=name,memory.used,memory.free,temperature.gpu --format=csv
    exit 0
}

foreach ($p in $procs) {
    Write-Host "Stopping llama-server (PID $($p.Id))..." -ForegroundColor Cyan
    $null = $p.CloseMainWindow()
    if (-not $p.WaitForExit(5000)) {
        Stop-Process -Id $p.Id -Force
        $null = $p.WaitForExit(5000)
    }
}

Start-Sleep -Seconds 1
$still = Get-Process -Name "llama-server" -ErrorAction SilentlyContinue
if ($still) {
    Write-Host "Warning: llama-server still running (PID $($still.Id -join ', '))" -ForegroundColor Red
    exit 1
}

Write-Host "Stopped cleanly. VRAM and RAM freed — good to game!" -ForegroundColor Green
nvidia-smi --query-gpu=name,memory.used,memory.free,temperature.gpu --format=csv
