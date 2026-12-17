"""CLI and GUI entry point for Sightline Desktop (Windows & Linux)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="sightline",
        description="Sightline — Webcam Eye Tracker for Windows & Linux",
    )
    parser.add_argument(
        "--download-models",
        action="store_true",
        help="Download & SHA-256 verify ONNX gaze ensemble + MediaPipe FaceLandmarker models, then exit.",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=None,
        help="Target directory for --download-models (defaults to user cache directory).",
    )
    parser.add_argument(
        "--export-icons",
        type=Path,
        default=None,
        help="Export sightline.png and sightline.ico into the specified directory, then exit.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Run a quick non-GUI environment & ONNX Runtime provider check, then exit.",
    )
    args = parser.parse_args(argv)

    if args.download_models:
        from .model_manager import ensure_models_downloaded

        def _prog(name: str, done: int, total: int) -> None:
            if total > 0:
                pct = int(min(100, (done * 100) // total))
                print(f"\rDownloading {name}: {done / 1e6:.1f} / {total / 1e6:.1f} MB ({pct}%)", end="", flush=True)
            else:
                print(f"\rDownloading {name}: {done / 1e6:.1f} MB", end="", flush=True)

        paths = ensure_models_downloaded(target_dir=args.models_dir, verify_checksum=True, progress_callback=_prog)
        print()
        for name, p in paths.items():
            print(f"OK: {name} -> {p}")
        return 0

    if args.export_icons is not None:
        from PySide6.QtGui import QGuiApplication

        from .ui.icon import export_icon_files

        _app = QGuiApplication(sys.argv)
        png_path, ico_path = export_icon_files(args.export_icons)
        print(f"Exported icons: {png_path}, {ico_path}")
        return 0

    if args.check:
        from . import display_utils
        from .model_manager import MODEL_SPECS, resolve_model_path
        from .onnx_gaze_runner import select_execution_providers

        provs, label = select_execution_providers()
        print(f"Platform: {sys.platform}")
        print(f"ONNX Runtime Providers: {provs} ({label})")
        if sys.platform.startswith("linux"):
            from .atspi_scanner import is_atspi_available

            print(f"Linux Session: {display_utils.detect_linux_session_type()} | AT-SPI2 available: {is_atspi_available()}")
        for spec in MODEL_SPECS:
            p = resolve_model_path(spec.filename)
            print(f"Model {spec.filename}: {'FOUND -> ' + str(p) if p else 'MISSING'}")
        return 0

    from .ui.app import run_gui

    return run_gui()


if __name__ == "__main__":
    raise SystemExit(main())
