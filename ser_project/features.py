from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np
import pandas as pd

from ser_project.config import ExperimentConfig


def extract_mel_spectrogram(file_path: str | Path, config: ExperimentConfig) -> np.ndarray | None:
    try:
        audio, _ = librosa.load(
            str(file_path),
            sr=config.sample_rate,
            mono=True,
            duration=config.clip_duration,
        )

        if len(audio) < config.target_length:
            audio = np.pad(audio, (0, config.target_length - len(audio)))
        else:
            audio = audio[: config.target_length]

        mel_spec = librosa.feature.melspectrogram(
            y=audio,
            sr=config.sample_rate,
            n_mels=config.n_mels,
            hop_length=config.hop_length,
        )
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        return mel_spec_db.astype(np.float32)
    except Exception as exc:  # pragma: no cover - defensive logging
        print(f"Feature extraction failed for {file_path}: {exc}")
        return None


def build_feature_matrix(
    metadata: pd.DataFrame,
    config: ExperimentConfig,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    features: list[np.ndarray] = []
    labels: list[str] = []
    valid_rows: list[dict[str, str]] = []

    for row in metadata.itertuples(index=False):
        feature = extract_mel_spectrogram(row.path, config)
        if feature is None:
            continue
        features.append(feature)
        labels.append(row.emotion)
        valid_rows.append({"path": row.path, "emotion": row.emotion})

    if not features:
        raise RuntimeError("Feature extraction failed for all input files.")

    X = np.asarray(features, dtype=np.float32)[..., np.newaxis]
    y = np.asarray(labels)
    valid_metadata = pd.DataFrame(valid_rows)
    return X, y, valid_metadata
