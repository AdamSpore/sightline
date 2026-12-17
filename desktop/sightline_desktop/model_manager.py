"""Manages local & downloadable ONNX gaze models and MediaPipe FaceLandmarker model."""

from __future__ import annotations

import hashlib
import os
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional


RELEASE_TAG = "desktop-models-v1"
GITHUB_RELEASE_BASE = f"https://github.com/AdamSpore/sightline/releases/download/{RELEASE_TAG}"


@dataclass(frozen=True)
class ModelSpec:
    filename: str
    url: str
    sha256: str
    required: bool = True
    description: str = ""


MODEL_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec(
        filename="SightlineLaptopGaze.onnx",
        url=f"{GITHUB_RELEASE_BASE}/SightlineLaptopGaze.onnx",
        sha256="1eb7451a19d6a57cfd3dc574d60c7d9fc563112aebbe22b661c2c3e82b7a5435",
        required=True,
        description="MPIIFaceGaze resnet_simple + Flip-TTA (11.5 MB)",
    ),
    ModelSpec(
        filename="SightlineGazeTR.onnx",
        url=f"{GITHUB_RELEASE_BASE}/SightlineGazeTR.onnx",
        sha256="6861f997a22874bb3aa73bb88317219ee130aca9b6c133a83e9aea0c6f22ad55",
        required=False,
        description="GazeTR-Hybrid ResNet-18 + 6-layer Transformer + Flip-TTA (45.7 MB)",
    ),
    ModelSpec(
        filename="SightlineEyeGaze.onnx",
        url=f"{GITHUB_RELEASE_BASE}/SightlineEyeGaze.onnx",
        sha256="d4215d21f2c9c00eb2840ae5c645c903f24ceb9c40c526de0b61199768b601e6",
        required=False,
        description="MPIIGaze binocular 36x60 eye-crop CNN (0.32 MB)",
    ),
    ModelSpec(
        filename="face_landmarker.task",
        url="https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        sha256="64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
        required=True,
        description="MediaPipe FaceLandmarker 478-pt + Iris + 6DoF (3.8 MB)",
    ),
)


def default_model_cache_dir() -> Path:
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    d = base / "Sightline" / "models"
    d.mkdir(parents=True, exist_ok=True)
    return d


def candidate_model_dirs(extra_dir: Optional[Path] = None) -> list[Path]:
    dirs: list[Path] = []
    if extra_dir is not None:
        dirs.append(Path(extra_dir))
    env_dir = os.environ.get("SIGHTLINE_MODELS_DIR")
    if env_dir:
        dirs.append(Path(env_dir))
    # PyInstaller frozen bundle
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        dirs.append(Path(meipass) / "models")
    # Adjacent to executable (portable mode)
    exe_dir = Path(sys.executable).resolve().parent
    dirs.append(exe_dir / "models")
    # Source checkout (`desktop/models`)
    pkg_root = Path(__file__).resolve().parent.parent
    dirs.append(pkg_root / "models")
    dirs.append(Path.cwd() / "desktop" / "models")
    dirs.append(Path.cwd() / "models")
    # User local cache (`%LOCALAPPDATA%\Sightline\models`)
    dirs.append(default_model_cache_dir())
    # Deduplicate preserving priority order
    seen: set[str] = set()
    unique: list[Path] = []
    for p in dirs:
        key = str(p.resolve()) if p.exists() else str(p)
        if key not in seen:
            seen.add(key)
            unique.append(p)
    return unique


def resolve_model_path(filename: str, extra_dir: Optional[Path] = None) -> Optional[Path]:
    for d in candidate_model_dirs(extra_dir):
        candidate = d / filename
        if candidate.is_file() and candidate.stat().st_size > 10_000:
            return candidate
    return None


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_models_downloaded(
    target_dir: Optional[Path] = None,
    verify_checksum: bool = True,
    progress_callback: Optional[Callable[[str, int, int], None]] = None,
) -> dict[str, Path]:
    """Ensures all Sightline ONNX + MediaPipe models are present locally, downloading missing ones."""
    dest_dir = Path(target_dir) if target_dir is not None else default_model_cache_dir()
    dest_dir.mkdir(parents=True, exist_ok=True)
    resolved: dict[str, Path] = {}

    for spec in MODEL_SPECS:
        existing = resolve_model_path(spec.filename, extra_dir=dest_dir)
        if existing is not None:
            if not verify_checksum or not spec.sha256 or sha256_file(existing) == spec.sha256:
                resolved[spec.filename] = existing
                continue

        dst = dest_dir / spec.filename
        tmp = dest_dir / f"{spec.filename}.part"
        req = urllib.request.Request(spec.url, headers={"User-Agent": "Sightline-Desktop/0.2"})
        with urllib.request.urlopen(req, timeout=180) as resp, open(tmp, "wb") as out:
            total = int(resp.headers.get("Content-Length", "0") or "0")
            downloaded = 0
            while True:
                chunk = resp.read(1 << 18)
                if not chunk:
                    break
                out.write(chunk)
                downloaded += len(chunk)
                if progress_callback is not None:
                    progress_callback(spec.filename, downloaded, total)

        if verify_checksum and spec.sha256:
            got = sha256_file(tmp)
            if got != spec.sha256:
                tmp.unlink(missing_ok=True)
                raise ValueError(
                    f"SHA-256 mismatch for {spec.filename}: expected {spec.sha256}, got {got}"
                )
        os.replace(tmp, dst)
        resolved[spec.filename] = dst

    return resolved
