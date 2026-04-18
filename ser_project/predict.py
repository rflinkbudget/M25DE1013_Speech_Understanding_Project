from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from ser_project.config import ExperimentConfig, default_artifacts_dir
from ser_project.features import extract_mel_spectrogram
from ser_project.utils import load_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict the emotion for a single WAV file.")
    parser.add_argument("--audio-file", type=Path, required=True, help="Path to the WAV file to classify.")
    parser.add_argument(
        "--model-path",
        type=Path,
        default=default_artifacts_dir() / "models" / "speech_emotion_cnn.keras",
        help="Path to the trained Keras model.",
    )
    parser.add_argument(
        "--config-path",
        type=Path,
        default=default_artifacts_dir() / "metrics" / "experiment_config.json",
        help="Path to the saved experiment configuration.",
    )
    parser.add_argument(
        "--labels-path",
        type=Path,
        default=default_artifacts_dir() / "metrics" / "label_classes.json",
        help="Path to the saved label class list.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not args.audio_file.exists():
        raise FileNotFoundError(f"Audio file '{args.audio_file}' was not found.")

    config_payload = load_json(args.config_path)
    config = ExperimentConfig(
        sample_rate=int(config_payload["sample_rate"]),
        clip_duration=float(config_payload["clip_duration"]),
        n_mels=int(config_payload["n_mels"]),
        hop_length=int(config_payload["hop_length"]),
        test_size=float(config_payload["test_size"]),
        random_state=int(config_payload["random_state"]),
        batch_size=int(config_payload["batch_size"]),
        epochs=int(config_payload["epochs"]),
    )
    class_names = load_json(args.labels_path)

    feature = extract_mel_spectrogram(args.audio_file, config)
    if feature is None:
        raise RuntimeError(f"Feature extraction failed for '{args.audio_file}'.")

    model = tf.keras.models.load_model(args.model_path)
    logits = model.predict(np.expand_dims(feature, axis=(0, -1)), verbose=0)[0]
    predicted_index = int(np.argmax(logits))

    result = {
        "audio_file": str(args.audio_file.resolve()),
        "predicted_emotion": class_names[predicted_index],
        "confidence": float(logits[predicted_index]),
        "class_probabilities": {label: float(score) for label, score in zip(class_names, logits, strict=True)},
    }

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
