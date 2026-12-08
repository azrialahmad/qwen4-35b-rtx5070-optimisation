<#
.SYNOPSIS
  Show Qwen4 inference status (llama.cpp or Strata), RAM headroom, and RTX 5070 VRAM.
#>
$llama = Get-Process -Name "llama-server" -ErrorAction SilentlyContinue
$strata = Get-Process -Name "strata*" -ErrorAction SilentlyContinue
$os = Get-CimInstance Win32_OperatingSystem
$freeRam = [math]::Round($os.FreePhysicalMemory / 1MB, 2)
$totRam = [math]::Round($os.TotalVisibleMemorySize / 1MB, 2)

if ($strata) {
    Write-Host "Engine: Strata RUNNING (PID: $($strata.Id -join ', '))" -ForegroundColor Green
} elseif ($llama) {
    Write-Host "Engine: llama.cpp RUNNING (PID: $($llama.Id -join ', '))" -ForegroundColor Green
} else {
    Write-Host "Engine: STOPPED (ready for gaming)" -ForegroundColor DarkGray
}

Write-Host "RAM:    $freeRam GiB free / $totRam GiB total" -ForegroundColor Cyan
try {
    $m = Invoke-RestMethod -Uri "http://127.0.0.1:8080/v1/models" -TimeoutSec 2
    Write-Host "API:    http://127.0.0.1:8080/v1 (model: $($m.data[0].id))" -ForegroundColor Cyan
} catch {
    if ($strata -or $llama) {
        Write-Host "API:    not responding on :8080 yet (still loading or different port)" -ForegroundColor Yellow
    }
}
nvidia-smi --query-gpu=name,memory.used,memory.free,memory.total,temperature.gpu,utilization.gpu --format=csv
