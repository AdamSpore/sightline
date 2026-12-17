$ErrorActionPreference = "Stop"
$DesktopDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$PythonW = Join-Path $DesktopDir ".venv\Scripts\pythonw.exe"
$PythonExe = Join-Path $DesktopDir ".venv\Scripts\python.exe"

if (-not (Test-Path $PythonExe)) {
    Write-Host "Sightline is not set up yet. Running setup_windows.ps1 first..." -ForegroundColor Yellow
    & (Join-Path $DesktopDir "setup_windows.ps1")
}

if (Test-Path $PythonW) {
    Start-Process -FilePath $PythonW -ArgumentList "-m", "sightline_desktop" -WorkingDirectory $DesktopDir
} else {
    & $PythonExe -m sightline_desktop
}
