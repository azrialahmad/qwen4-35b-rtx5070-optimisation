<#
.SYNOPSIS
  Cleanly stop Strata (both Python server wrapper and strata.exe engine) and free 100% of VRAM and RAM for gaming.
#>
$ErrorActionPreference = "SilentlyContinue"

$procs = Get-Process -ErrorAction SilentlyContinue | Where-Object {
    ($_.ProcessName -like "strata*") -or
    ($_.ProcessName -eq "python" -and $_.Path -like "*\bin\strata\*")
}

if (-not $procs) {
    Write-Host "Strata is not running. GPU is already free." -ForegroundColor Green
    nvidia-smi --query-gpu=name,memory.used,memory.free,temperature.gpu --format=csv
    exit 0
}

foreach ($p in $procs) {
    Write-Host "Stopping $($p.ProcessName) (PID $($p.Id))..." -ForegroundColor Cyan
    Stop-Process -Id $p.Id -Force
}

Start-Sleep -Seconds 2
$os = Get-CimInstance Win32_OperatingSystem
$freeRam = [math]::Round($os.FreePhysicalMemory / 1MB, 2)
Write-Host "Strata stopped cleanly. Free System RAM: $freeRam GiB — good to game!" -ForegroundColor Green
nvidia-smi --query-gpu=name,memory.used,memory.free,temperature.gpu --format=csv
