<#
.SYNOPSIS
  Start the tuned Qwen4-35B-A3B (UD-IQ4_XS) llama-server in the background.
.PARAMETER SleepIdleSeconds
  Auto-unload VRAM/RAM after N seconds of idleness (default: 600 = 10 min; pass -1 to disable).
.PARAMETER Port
  HTTP port (default: 8080). OpenAI API at http://127.0.0.1:<Port>/v1 and Web UI at http://127.0.0.1:<Port>.
.PARAMETER Foreground
  Run in the current terminal with live logs instead of backgrounding.
#>
param(
    [int]$SleepIdleSeconds = 600,
    [int]$Port = 8080,
    [int]$Ctx = 32768,
    [switch]$Foreground
)

$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot
$Exe = Join-Path $Root "bin\llama-b13045\llama-server.exe"
$Model = Join-Path $Root "models\Qwen4-35B-A3B-UD-IQ4_XS\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
$LogDir = Join-Path $Root "logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

$existing = Get-Process -Name "llama-server" -ErrorAction SilentlyContinue
if ($existing) {
    Write-Host "llama-server is already running (PID: $($existing.Id -join ', ')). Run .\stop-qwen4.ps1 first to restart." -ForegroundColor Yellow
    exit 0
}

$ServerArgs = @(
    "-m", $Model,
    "--alias", "qwen4-35b-a3b",
    "--host", "127.0.0.1",
    "--port", "$Port",
    "-c", "$Ctx",
    "--fit", "off",
    "-ngl", "99",
    "--n-cpu-moe", "23",
    "-ctk", "q8_0",
    "-ctv", "q8_0",
    "-ctkd", "q8_0",
    "-ctvd", "q8_0",
    "--spec-draft-n-ubatch", "64",
    "-ub", "1024",
    "-b", "4096",
    "-t", "7",
    "-tb", "7",
    "--load-mode", "mmap",
    "--lazy-mode", "on",
    "-np", "1",
    "--spec-type", "draft-mtp",
    "--spec-draft-n-max", "2"
)

if ($SleepIdleSeconds -ge 0) {
    $ServerArgs += @("--sleep-idle-seconds", "$SleepIdleSeconds")
}

if ($Foreground) {
    Write-Host "Starting Qwen4-35B-A3B in foreground on http://127.0.0.1:$Port (Ctrl+C to stop)..." -ForegroundColor Cyan
    & $Exe @ServerArgs
    exit $LASTEXITCODE
}

$OutLog = Join-Path $LogDir "server-live-out.log"
$ErrLog = Join-Path $LogDir "server-live-err.log"
$proc = Start-Process -FilePath $Exe -ArgumentList $ServerArgs -RedirectStandardOutput $OutLog -RedirectStandardError $ErrLog -WindowStyle Hidden -PassThru
Write-Host "Starting Qwen4-35B-A3B (PID $($proc.Id)) on http://127.0.0.1:$Port ..." -ForegroundColor Cyan

$ready = $false
for ($i = 0; $i -lt 60; $i++) {
    if ($proc.HasExited) {
        Write-Host "Server exited unexpectedly (code $($proc.ExitCode)). Check $ErrLog" -ForegroundColor Red
        exit 1
    }
    try {
        $resp = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/v1/models" -TimeoutSec 2
        if ($resp.data) { $ready = $true; break }
    } catch {}
    Start-Sleep -Seconds 1
}

if ($ready) {
    Write-Host "READY! Web UI: http://127.0.0.1:$Port  |  OpenAI API: http://127.0.0.1:$Port/v1" -ForegroundColor Green
    if ($SleepIdleSeconds -ge 0) {
        Write-Host "Auto-sleep enabled: unloads VRAM after $SleepIdleSeconds s idle. Run .\stop-qwen4.ps1 anytime before gaming." -ForegroundColor DarkGray
    }
    nvidia-smi --query-gpu=name,memory.used,memory.free,temperature.gpu --format=csv
} else {
    Write-Host "Timed out waiting for server health. Check $ErrLog" -ForegroundColor Yellow
}
