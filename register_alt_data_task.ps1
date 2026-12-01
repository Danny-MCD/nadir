# Registers (or re-registers) the daily Windows Task Scheduler job that keeps
# every alt-data source in data/alt_data/ current without any manual step --
# this is what "always up to date" actually means in practice: an unattended
# job, not "remember to re-run the fetcher."
#
# Safe to re-run: unregisters any existing task of the same name first, so
# this can be re-run after editing the schedule/command without leaving a
# stale duplicate behind.

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$repoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$taskName = "NADIR_AltData_DailyRefresh"
$scriptPath = Join-Path $repoRoot "run_alt_data_refresh.ps1"

if (-not (Test-Path $scriptPath)) {
    throw "Expected $scriptPath to exist -- run this from the repo root."
}

$existing = Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue
if ($existing) {
    Write-Host "[i] Existing task '$taskName' found -- unregistering before re-creating." -ForegroundColor Yellow
    Unregister-ScheduledTask -TaskName $taskName -Confirm:$false
}

$action = New-ScheduledTaskAction -Execute "powershell.exe" `
    -Argument "-NoProfile -ExecutionPolicy Bypass -File `"$scriptPath`""

# Daily at 06:00 local time -- well after GDELT/NOAA/USGS/Open-Meteo have all
# published the prior day's data, well before a typical trading-day session.
$trigger = New-ScheduledTaskTrigger -Daily -At "06:00"

$settings = New-ScheduledTaskSettingsSet `
    -StartWhenAvailable `
    -DontStopOnIdleEnd `
    -ExecutionTimeLimit (New-TimeSpan -Hours 2) `
    -RestartCount 2 -RestartInterval (New-TimeSpan -Minutes 15)

Register-ScheduledTask -TaskName $taskName -Action $action -Trigger $trigger -Settings $settings `
    -Description "NADIR: daily free-data refresh (USGS earthquakes, NOAA hurricanes, GDELT conflict events, Open-Meteo weather anomalies) + rebuild of the event-vs-commodity-price correlated spreadsheets." `
    | Out-Null

Write-Host "[OK] Scheduled task '$taskName' registered: daily at 06:00, runs $scriptPath" -ForegroundColor Green
Get-ScheduledTask -TaskName $taskName | Select-Object TaskName, State
