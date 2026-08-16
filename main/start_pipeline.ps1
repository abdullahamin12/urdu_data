$ErrorActionPreference = 'Stop'

# -------- Paths (edit these if your folders change) --------
$root         = "C:\Users\dawood\Desktop\Urdu LLM Reasoning\main"
$venvScripts  = "C:\Users\dawood\Desktop\Urdu LLM Reasoning\venv\Scripts"
$python       = Join-Path $venvScripts "python.exe"
$launcherLog  = Join-Path $root "launcher.log"
$stdoutLog    = Join-Path $root "run_stdout.log"
$stderrLog    = Join-Path $root "run_stderr.log"
$lockFile     = Join-Path $root "pipeline.lock"

# -------- Environment variables (same as your batch file) --------
$env:PIPELINE_PC_ID       = '0'
$env:PIPELINE_PC_COUNT    = '1'
$env:DOWNLOAD_WORKERS     = '10'
$env:PAGE_SLICE_THREADS   = '6'

$env:PATH = "$venvScripts;$env:PATH"
Set-Location $root

function Log($msg) {
    $line = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') [LAUNCHER] $msg"
    Add-Content -Path $launcherLog -Value $line -Encoding utf8
}

# -------- Single-instance lock (NTFS file lock) --------
try {
    $lockStream = [System.IO.File]::Open(
        $lockFile,
        [System.IO.FileMode]::OpenOrCreate,
        [System.IO.FileAccess]::ReadWrite,
        [System.IO.FileShare]::None
    )
}
catch {
    Log "Another launcher instance already holds pipeline.lock - not starting a duplicate."
    exit 0
}

try {
    Log "Launcher started (PID $PID)"

    $consecutiveFastFailures = 0

    while ($true) {
        $start = Get-Date
        Log "Starting run.py with arguments: --start-from module1 --mode full"

        # Run python with full automated pipeline arguments
        $proc = Start-Process -FilePath $python -ArgumentList "run.py --start-from module1 --mode full" `
            -WorkingDirectory $root -NoNewWindow -PassThru -Wait `
            -RedirectStandardOutput $stdoutLog -RedirectStandardError $stderrLog
        $exitCode = $proc.ExitCode

        $durationMin = [math]::Round(((Get-Date) - $start).TotalMinutes, 1)
        Log "run.py exited with code $exitCode after $durationMin min"

        if ($exitCode -ne 0) {
            $lastErr = Get-Content $stderrLog -Tail 15 -ErrorAction SilentlyContinue
            if ($lastErr) {
                Log "Last stderr lines:`n$($lastErr -join "`n")"
            }
        }

        if ($exitCode -eq 0) {
            Log "Pipeline cycle finished cleanly (exit 0). Starting next automatic cycle in 30 seconds..."
            $consecutiveFastFailures = 0
            Start-Sleep -Seconds 30
            continue
        }

        if ($durationMin -lt 2) {
            $consecutiveFastFailures++
        } else {
            $consecutiveFastFailures = 0
        }

        if ($consecutiveFastFailures -ge 5) {
            Log "5 crashes within 2 minutes each - stopping auto-restart to avoid a crash loop. Check pipeline.log for the traceback."
            break
        }

        Log "Restarting in 30 seconds..."
        Start-Sleep -Seconds 30
    }

    Log "Launcher exiting."
}
finally {
    $lockStream.Close()
}