Write-Host "--- The DAI: NADIR Final Setup (Comprehensive) ---" -ForegroundColor Cyan

# 1. Clean Start
if (Test-Path ".venv") { Remove-Item -Recurse -Force .venv }

# 2. Build Environment
Write-Host "[1/3] Creating Virtual Environment..." -ForegroundColor Yellow
python -m venv .venv

# 3. Install Stable Stack
Write-Host "[2/3] Installing Stable Stack & Support Tools..." -ForegroundColor Yellow
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt --no-cache-dir

# 4. Final Verification
Write-Host "------------------------------------------------" -ForegroundColor Cyan
Write-Host "Verifying System Components..." -ForegroundColor Yellow
$check = .\.venv\Scripts\python.exe -c "import MetaTrader5; import numba; import tqdm; import numpy; print('SUCCESS') if numpy.__version__.startswith('1.26') else print('FAILED')"

if ($check -eq "SUCCESS") {
    Write-Host " SUCCESS: Environment is locked, stable, and complete. " -ForegroundColor Green
    Write-Host " Start NADIR any time with: .\run_nadir.ps1 " -ForegroundColor Green
    Write-Host "------------------------------------------------" -ForegroundColor Green
} else {
    Write-Host " FAILED: $check " -ForegroundColor Red
}
