# -*- mode: python ; coding: utf-8 -*-
"""Cross-platform PyInstaller spec for Sightline Desktop (Windows .exe & Linux standalone bundle)."""

from pathlib import Path
import sys
from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules

root = Path(SPECPATH)
models_dir = root / "models"
assets_dir = root / "assets"

datas = []
if models_dir.is_dir():
    for f in models_dir.iterdir():
        if f.suffix in (".onnx", ".task", ".json"):
            datas.append((str(f), "models"))

datas += collect_data_files("mediapipe") + collect_data_files("sightline_desktop")
binaries = collect_dynamic_libs("onnxruntime") + collect_dynamic_libs("mediapipe")
hiddenimports = (
    collect_submodules("sightline_desktop")
    + ["websockets", "mss", "cv2", "PIL"]
    + (["comtypes", "comtypes.client", "comtypes.gen"] if sys.platform == "win32" else ["pynput.keyboard._xorg", "pynput.mouse._xorg"])
)

icon_path = None
if sys.platform == "win32" and (assets_dir / "sightline.ico").is_file():
    icon_path = str(assets_dir / "sightline.ico")
elif (assets_dir / "sightline.png").is_file():
    icon_path = str(assets_dir / "sightline.png")

a = Analysis(
    [str(root / "sightline_desktop" / "__main__.py")],
    pathex=[str(root)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["torch", "torchvision", "matplotlib", "scipy", "tkinter", "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets"],
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="Sightline",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    icon=icon_path,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="Sightline",
)
