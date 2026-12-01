Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$repoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $repoRoot

if (-not (Test-Path "$repoRoot\.venv\Scripts\python.exe")) {
    Write-Host "[!] Virtual environment not found at $repoRoot\.venv" -ForegroundColor Yellow
    Write-Host "    Run setup_env.ps1 first to create it." -ForegroundColor Yellow
    exit 1
}

$logDir = "$repoRoot\data\alt_data\logs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$logFile = Join-Path $logDir ("refresh_{0}.log" -f (Get-Date -Format "yyyyMMdd_HHmmss"))

& "$repoRoot\.venv\Scripts\python.exe" "$repoRoot\python\src\data_manager\alt_data\run_alt_data_refresh.py" 2>&1 |
    Tee-Object -FilePath $logFile

exit $LASTEXITCODE
