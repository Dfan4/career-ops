# Windows Task Scheduler launcher for career-ops daily pipeline.
# Compatible with Windows PowerShell 5.1+ without reading or printing .env.
# Usage examples:
#   powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_daily.ps1
#   .\scripts\run_daily.ps1 --dry-run --no-ai --no-telegram

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

# Capture any additional CLI flags passed to this script (e.g. --dry-run, --no-ai)
$ExtraArgs = @($args)

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$LogsDir = Join-Path $RepoRoot "outputs\logs"

if (-not (Test-Path -LiteralPath $VenvPython -PathType Leaf)) {
    Write-Error "Python del entorno virtual no encontrado en: $VenvPython"
    exit 1
}

if (-not (Test-Path -LiteralPath $LogsDir -PathType Container)) {
    New-Item -ItemType Directory -Path $LogsDir -Force | Out-Null
}

$Timestamp = Get-Date -Format "yyyy-MM-dd_HHmmss"
$LogFile = Join-Path $LogsDir "run_daily_$Timestamp.log"

$Utf8NoBom = New-Object System.Text.UTF8Encoding($false)
function Write-LogLine {
    param([string]$Line)
    [System.IO.File]::AppendAllText($LogFile, ($Line + [Environment]::NewLine), $Utf8NoBom)
}

$StartIso = Get-Date -Format "yyyy-MM-ddTHH:mm:ssK"
$ArgsPreview = if ($ExtraArgs.Count -gt 0) { $ExtraArgs -join " " } else { "(default)" }
Write-LogLine "[$StartIso] === career-ops run-daily START | args: $ArgsPreview ==="

$SrcDir = Join-Path $RepoRoot "src"
if ($env:PYTHONPATH) {
    $env:PYTHONPATH = "$SrcDir;$($env:PYTHONPATH)"
} else {
    $env:PYTHONPATH = $SrcDir
}
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"

$ExitCode = 1
Push-Location -LiteralPath $RepoRoot
try {
    # Keep Continue so Python logging/JobSpy WARNINGs on stderr never raise NativeCommandError in PS 5.1
    $ErrorActionPreference = "Continue"
    $global:LASTEXITCODE = 0

    & $VenvPython -m career_ops.cli run-daily @ExtraArgs 2>&1 |
        ForEach-Object {
            if ($_ -is [System.Management.Automation.ErrorRecord]) {
                Write-LogLine $_.ToString()
            } else {
                Write-LogLine ([string]$_)
            }
        }

    $ExitCode = if ($null -ne $LASTEXITCODE) { [int]$LASTEXITCODE } else { 0 }
}
finally {
    Pop-Location
    $EndIso = Get-Date -Format "yyyy-MM-ddTHH:mm:ssK"
    Write-LogLine "[$EndIso] === career-ops run-daily END | exit_code: $ExitCode ==="
}

exit $ExitCode
