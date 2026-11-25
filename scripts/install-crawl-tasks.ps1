param(
    [string]$ProjectRoot = (Split-Path -Parent $PSScriptRoot)
)

$resolvedRoot = (Resolve-Path -LiteralPath $ProjectRoot).Path
$pythonPath = Join-Path $resolvedRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $pythonPath)) {
    throw "Python virtual environment not found: $pythonPath"
}

$discoveryAction = New-ScheduledTaskAction `
    -Execute $pythonPath `
    -Argument "-m product_advisor retail run discovery --retailer all" `
    -WorkingDirectory $resolvedRoot
$refreshAction = New-ScheduledTaskAction `
    -Execute $pythonPath `
    -Argument "-m product_advisor retail run refresh --retailer all --rebuild-index" `
    -WorkingDirectory $resolvedRoot

$discoveryTrigger = New-ScheduledTaskTrigger -Daily -At "02:00"
$refreshTriggers = @(
    (New-ScheduledTaskTrigger -Daily -At "08:00"),
    (New-ScheduledTaskTrigger -Daily -At "20:00")
)
$settings = New-ScheduledTaskSettingsSet `
    -StartWhenAvailable `
    -MultipleInstances IgnoreNew `
    -ExecutionTimeLimit (New-TimeSpan -Hours 4)

Register-ScheduledTask `
    -TaskName "ProductAdvisor-Discovery" `
    -Action $discoveryAction `
    -Trigger $discoveryTrigger `
    -Settings $settings `
    -Description "Discover product candidates into staging at 02:00" `
    -Force
Register-ScheduledTask `
    -TaskName "ProductAdvisor-Refresh" `
    -Action $refreshAction `
    -Trigger $refreshTriggers `
    -Settings $settings `
    -Description "Refresh product price and stock at 08:00 and 20:00" `
    -Force

Write-Host "Installed ProductAdvisor-Discovery and ProductAdvisor-Refresh."
