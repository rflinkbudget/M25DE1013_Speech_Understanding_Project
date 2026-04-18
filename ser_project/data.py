from __future__ import annotations

import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

from ser_project.config import DATASET_URL, EMOTION_MAP
from ser_project.utils import ensure_dir


def download_ravdess(dataset_dir: Path, force: bool = False) -> Path:
    dataset_dir = ensure_dir(dataset_dir)
    actor_dirs = list(dataset_dir.glob("Actor_*"))
    if actor_dirs and not force:
        return dataset_dir

    zip_path = dataset_dir / "Audio_Speech_Actors_01-24.zip"
    if force or not zip_path.exists():
        urllib.request.urlretrieve(DATASET_URL, zip_path)

    with zipfile.ZipFile(zip_path, "r") as archive:
        archive.extractall(dataset_dir)

    return dataset_dir


def build_metadata(dataset_dir: Path) -> pd.DataFrame:
    dataset_dir = Path(dataset_dir)
    if not dataset_dir.exists():
        raise FileNotFoundError(
            f"Dataset directory '{dataset_dir}' was not found. "
            "Use --download or place the extracted RAVDESS folders there first."
        )

    records: list[dict[str, str]] = []
    for audio_path in sorted(dataset_dir.rglob("*.wav")):
        parts = audio_path.stem.split("-")
        if len(parts) < 3:
            continue
        emotion_code = parts[2]
        emotion = EMOTION_MAP.get(emotion_code)
        if emotion is None:
            continue
        records.append({"path": str(audio_path.resolve()), "emotion": emotion})

    if not records:
        raise FileNotFoundError(
            f"No WAV files were found under '{dataset_dir}'. "
            "Make sure the RAVDESS archive has been extracted correctly."
        )

    return pd.DataFrame(records).sort_values("path").reset_index(drop=True)
