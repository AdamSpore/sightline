<#
.SYNOPSIS
    Installs Sightline for Windows 10/11 (Python venv, DirectML GPU ONNX Runtime, MediaPipe, Qt6, neural models, and Start Menu shortcut).
.PARAMETER CpuOnly
    Install CPU-only onnxruntime instead of onnxruntime-directml.
.PARAMETER SkipShortcut
    Do not create a Desktop/Start Menu shortcut.
#>
param(
    [switch]$CpuOnly,
    [switch]$SkipShortcut
)

$ErrorActionPreference = "Stop"
$DesktopDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$VenvDir = Join-Path $DesktopDir ".venv"

function Resolve-Python {
    foreach ($cmd in @("py -3.12", "py -3.11", "py -3.10", "py -3", "python")) {
        $parts = $cmd.Split(" ")
        $exe = $parts[0]
        $extra = if ($parts.Length -gt 1) { $parts[1..($parts.Length - 1)] } else { @() }
        if (Get-Command $exe -ErrorAction SilentlyContinue) {
            try {
                $ver = & $exe @extra -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')" 2>$null
                if ($ver -match "^3\.(1[0-9]|[2-9][0-9])") {
                    return @{ Exe = $exe; Args = $extra; Version = $ver.Trim() }
                }
            } catch {}
        }
    }
    throw "Python 3.10+ was not found. Install Python 3.11 or 3.12 from https://www.python.org/downloads/windows/ (check 'Add python.exe to PATH') and re-run this script."
}

$py = Resolve-Python
Write-Host "==> Using Python $($py.Version) ($($py.Exe) $($py.Args -join ' '))" -ForegroundColor Cyan

if (-not (Test-Path $VenvDir)) {
    Write-Host "==> Creating virtual environment at $VenvDir..." -ForegroundColor Cyan
    & $py.Exe @($py.Args) -m venv $VenvDir
}

$VenvPython = Join-Path $VenvDir "Scripts\python.exe"
$VenvPythonW = Join-Path $VenvDir "Scripts\pythonw.exe"
$VenvPip = Join-Path $VenvDir "Scripts\pip.exe"

Write-Host "==> Upgrading pip..." -ForegroundColor Cyan
& $VenvPython -m pip install --upgrade pip

Write-Host "==> Installing Sightline Windows dependencies..." -ForegroundColor Cyan
if ($CpuOnly) {
    & $VenvPip install -r (Join-Path $DesktopDir "requirements-linux.txt")
    & $VenvPip install "comtypes>=1.4.0"
} else {
    try {
        & $VenvPip install -r (Join-Path $DesktopDir "requirements-windows.txt")
    } catch {
        Write-Warning "onnxruntime-directml wheel unavailable for this Python build; falling back to CPU onnxruntime..."
        & $VenvPip install PySide6-Essentials onnxruntime mediapipe opencv-python-headless numpy mss comtypes websockets Pillow
    }
}

Write-Host "==> Installing sightline-desktop package..." -ForegroundColor Cyan
& $VenvPip install --no-deps -e $DesktopDir

Write-Host "==> Downloading & verifying Sightline ONNX gaze ensemble + MediaPipe FaceLandmarker..." -ForegroundColor Cyan
& $VenvPython -m sightline_desktop --download-models

$AssetsDir = Join-Path $DesktopDir "assets"
& $VenvPython -m sightline_desktop --export-icons $AssetsDir
$IconPath = Join-Path $AssetsDir "sightline.ico"

if (-not $SkipShortcut) {
    try {
        $WshShell = New-Object -ComObject WScript.Shell
        $StartMenuDir = Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs"
        $ShortcutPath = Join-Path $StartMenuDir "Sightline.lnk"
        $sc = $WshShell.CreateShortcut($ShortcutPath)
        $sc.TargetPath = $VenvPythonW
        $sc.Arguments = "-m sightline_desktop"
        $sc.WorkingDirectory = $DesktopDir
        if (Test-Path $IconPath) { $sc.IconLocation = $IconPath }
        $sc.Description = "Sightline Webcam Eye Tracker"
        $sc.Save()
        Write-Host "==> Created Start Menu shortcut: $ShortcutPath" -ForegroundColor Green
    } catch {
        Write-Warning "Could not create Start Menu shortcut: $_"
    }
}

Write-Host ""
Write-Host "Sightline for Windows is ready!" -ForegroundColor Green
Write-Host "Launch anytime via Start Menu ('Sightline') or run: .\desktop\run_windows.ps1" -ForegroundColor Cyan
