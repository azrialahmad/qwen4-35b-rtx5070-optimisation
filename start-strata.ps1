<#
.SYNOPSIS
  Start Qwen4-35B-A3B (UD-IQ4_XS) using the Strata CUDA 13 engine in the background.
.PARAMETER Port
  HTTP port (default: 8080). OpenAI API at http://127.0.0.1:<Port>/v1, Anthropic API at /v1/messages, Web UI at http://127.0.0.1:<Port>.
.PARAMETER Foreground
  Run in the current terminal with live logs instead of backgrounding.
#>
param(
    [int]$Port = 8080,
    [switch]$Foreground
)

$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot
$Py = Join-Path $Root "bin\strata\python\python.exe"
$ServerPy = Join-Path $Root "bin\strata\serve\server.py"
$Cfg = Join-Path $Root "configs\strata-profiles\best-strata.json"
$LogDir = Join-Path $Root "logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

# Refuse if either llama-server or Strata is already using the GPU
$llama = Get-Process -Name "llama-server" -ErrorAction SilentlyContinue
if ($llama) {
    Write-Host "llama-server is currently running (PID: $($llama.Id -join ', ')). Run .\stop-qwen4.ps1 first!" -ForegroundColor Yellow
    exit 1
}
$strata = Get-Process -Name "strata*" -ErrorAction SilentlyContinue
if ($strata) {
    Write-Host "Strata is already running (PID: $($strata.Id -join ', ')). Run .\stop-strata.ps1 first to restart." -ForegroundColor Yellow
    exit 0
}

$ArgsList = @(
    $ServerPy,
    "--engine", "strata",
    "--config", $Cfg,
    "--host", "127.0.0.1",
    "--port", "$Port",
    "--shutdown-timeout", "30",
    "--offline"
)

if ($Foreground) {
    Write-Host "Starting Strata (Qwen4-35B-A3B UD-IQ4_XS) in foreground on http://127.0.0.1:$Port (Ctrl+C to stop)..." -ForegroundColor Cyan
    & $Py @ArgsList
    exit $LASTEXITCODE
}

$OutLog = Join-Path $LogDir "strata-live-out.log"
$ErrLog = Join-Path $LogDir "strata-live-err.log"
$proc = Start-Process -FilePath $Py -ArgumentList $ArgsList -WorkingDirectory (Join-Path $Root "bin\strata") -RedirectStandardOutput $OutLog -RedirectStandardError $ErrLog -WindowStyle Hidden -PassThru
Write-Host "Starting Strata (PID $($proc.Id)) on http://127.0.0.1:$Port (takes ~35-40 s to load expert arena)..." -ForegroundColor Cyan

$ready = $false
for ($i = 0; $i -lt 120; $i++) {
    if ($proc.HasExited) {
        Write-Host "Strata exited unexpectedly (code $($proc.ExitCode)). Check $ErrLog and $OutLog" -ForegroundColor Red
        exit 1
    }
    try {
        $resp = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/v1/models" -TimeoutSec 2
        if ($resp.data) { $ready = $true; break }
    } catch {}
    Start-Sleep -Seconds 1
}

if ($ready) {
    $os = Get-CimInstance Win32_OperatingSystem
    $freeRam = [math]::Round($os.FreePhysicalMemory / 1MB, 2)
    Write-Host "READY! Web UI: http://127.0.0.1:$Port  |  OpenAI: /v1  |  Anthropic: /v1/messages" -ForegroundColor Green
    Write-Host "Model ID: qwen4-35b-a3b-ud-iq4_xs  |  Free System RAM: $freeRam GiB" -ForegroundColor Cyan
    Write-Host "Run .\stop-strata.ps1 anytime before gaming to free 100% of VRAM and RAM." -ForegroundColor DarkGray
    nvidia-smi --query-gpu=name,memory.used,memory.free,temperature.gpu --format=csv
} else {
    Write-Host "Timed out waiting for Strata health. Check $OutLog / $ErrLog" -ForegroundColor Yellow
}
