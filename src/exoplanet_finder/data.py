from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_manifest(
    path: Path,
    targets: list[str],
    host_count: int,
    control_count: int,
    downloaded_files: list[Path],
) -> dict:
    manifest = {
        "data_source": "NASA Exoplanet Archive (confirmed planets) and MAST/Kepler",
        "license": "Public-domain US government data; see NASA and MAST terms",
        "targets": targets,
        "confirmed_host_count": host_count,
        "control_count": control_count,
        "files": [
            {"path": str(file).replace("\\", "/"), "sha256": sha256(file)}
            for file in sorted(downloaded_files)
            if file.exists()
        ],
    }
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def load_processed(processed_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    archive = processed_dir / "windows.npz"
    if not archive.exists():
        raise FileNotFoundError(f"Missing processed artifact: {archive}")
    with np.load(archive, allow_pickle=True) as data:
        x = data["x"]
        y = data["y"]
        target = data["target"]
    metadata = json.loads((processed_dir / "metadata.json").read_text(encoding="utf-8"))
    return x, y, target, metadata
