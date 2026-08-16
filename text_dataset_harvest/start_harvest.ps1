$ErrorActionPreference = 'Stop'

$root         = "C:\Users\dawood\Desktop\Urdu LLM Reasoning\text_dataset_harvest"
$venvScripts  = "C:\Users\dawood\Desktop\Urdu LLM Reasoning\venv\Scripts"
$python       = Join-Path $venvScripts "python.exe"
$launcherLog  = Join-Path $root "launcher.log"
$stdoutLog    = Join-Path $root "run_stdout.log"
$stderrLog    = Join-Path $root "run_stderr.log"
$lockFile     = Join-Path $root "harvest.lock"

$env:PATH = "$venvScripts;$env:PATH"
Set-Location $root

function Log($msg) {
    $line = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') [LAUNCHER] $msg"
    Add-Content -Path $launcherLog -Value $line -Encoding utf8
}

# Plain NTFS exclusive file lock as the single-instance guard - proven
# reliable for the OCR pipeline's launcher after both a process-list-scan
# guard and a Global\ named Mutex guard failed under real double-launch
# testing. No special privilege needed, releases automatically on exit.
try {
    $lockStream = [System.IO.File]::Open(
        $lockFile,
        [System.IO.FileMode]::OpenOrCreate,
        [System.IO.FileAccess]::ReadWrite,
        [System.IO.FileShare]::None
    )
}
catch {
    Log "Another launcher instance already holds harvest.lock - not starting a duplicate."
    exit 0
}

try {
    Log "Launcher started (PID $PID)"

    $consecutiveFastFailures = 0

    while ($true) {
        $start = Get-Date
        Log "Starting run.py"

        # Start-Process with explicit OS-level stdio redirection - a
        # hidden/windowless parent can otherwise leave python.exe with
        # broken stdout/stderr, silently killing it before any Python-level
        # exception handling ever runs (root-caused for the OCR pipeline).
        $proc = Start-Process -FilePath $python -ArgumentList "run.py" `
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

        if ($durationMin -lt 2) {
            $consecutiveFastFailures++
        } else {
            $consecutiveFastFailures = 0
        }

        if ($consecutiveFastFailures -ge 5) {
            Log "5 crashes within 2 minutes each - stopping auto-restart to avoid a crash loop. Check harvest.log for the traceback."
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
