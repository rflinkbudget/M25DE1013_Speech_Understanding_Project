from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path


DATASET_URL = "https://zenodo.org/records/1188976/files/Audio_Speech_Actors_01-24.zip?download=1"

EMOTION_MAP = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised",
}


@dataclass(slots=True)
class ExperimentConfig:
    sample_rate: int = 22050
    clip_duration: float = 3.0
    n_mels: int = 128
    hop_length: int = 512
    test_size: float = 0.2
    random_state: int = 42
    batch_size: int = 32
    epochs: int = 20

    @property
    def target_length(self) -> int:
        return int(self.sample_rate * self.clip_duration)

    def to_dict(self) -> dict[str, int | float]:
        payload = asdict(self)
        payload["target_length"] = self.target_length
        return payload


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def default_dataset_dir() -> Path:
    return repo_root() / "data" / "ravdess"


def default_artifacts_dir() -> Path:
    return repo_root() / "artifacts"
