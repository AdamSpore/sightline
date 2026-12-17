<#
.SYNOPSIS
    Builds a standalone portable Windows executable bundle (desktop\dist\Sightline\Sightline.exe)
    with bundled ONNX gaze models, MediaPipe FaceLandmarker, DirectML GPU runtime, and app icon.
#>
$ErrorActionPreference = "Stop"
$DesktopDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$VenvPython = Join-Path $DesktopDir ".venv\Scripts\python.exe"
$VenvPip = Join-Path $DesktopDir ".venv\Scripts\pip.exe"

if (-not (Test-Path $VenvPython)) {
    & (Join-Path $DesktopDir "setup_windows.ps1") -SkipShortcut
}

Write-Host "==> Installing PyInstaller..." -ForegroundColor Cyan
& $VenvPip install "pyinstaller>=6.6.0"

$ModelsDir = Join-Path $DesktopDir "models"
Write-Host "==> Ensuring verified models are staged in $ModelsDir..." -ForegroundColor Cyan
& $VenvPython -m sightline_desktop --download-models --models-dir $ModelsDir

$AssetsDir = Join-Path $DesktopDir "assets"
& $VenvPython -m sightline_desktop --export-icons $AssetsDir

Push-Location $DesktopDir
try {
    Write-Host "==> Building Sightline.exe via PyInstaller..." -ForegroundColor Cyan
    & $VenvPython -m PyInstaller --noconfirm --clean sightline.spec
} finally {
    Pop-Location
}

$OutExe = Join-Path $DesktopDir "dist\Sightline\Sightline.exe"
if (Test-Path $OutExe) {
    Write-Host "Built portable Windows app -> $OutExe" -ForegroundColor Green
} else {
    throw "PyInstaller build did not produce $OutExe"
}
