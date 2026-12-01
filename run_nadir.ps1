Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$repoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $repoRoot

# setup_env.ps1 creates .venv; some machines have an older env named venv.
$python = $null
foreach ($envDir in '.venv', 'venv') {
    if (Test-Path "$repoRoot\$envDir\Scripts\python.exe") {
        $python = "$repoRoot\$envDir\Scripts\python.exe"
        break
    }
}

if (-not $python) {
    Write-Host "[!] Virtual environment not found (looked for .venv and venv in $repoRoot)" -ForegroundColor Yellow
    Write-Host "    Run setup_env.ps1 first to create it." -ForegroundColor Yellow
    exit 1
}

& $python "$repoRoot\python\src\data_manager\nadir_orchestrator.py"
