from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.utils import to_categorical

from ser_project.config import ExperimentConfig, default_artifacts_dir, default_dataset_dir
from ser_project.data import build_metadata, download_ravdess
from ser_project.features import build_feature_matrix
from ser_project.model import build_cnn
from ser_project.reporting import save_evaluation_artifacts, save_history_artifacts
from ser_project.utils import ensure_dir, save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the speech emotion recognition CNN baseline.")
    parser.add_argument("--dataset-dir", type=Path, default=default_dataset_dir(), help="Path to the extracted RAVDESS dataset.")
    parser.add_argument("--artifacts-dir", type=Path, default=default_artifacts_dir(), help="Directory used for saved models, metrics, and plots.")
    parser.add_argument("--download", action="store_true", help="Download and extract the RAVDESS speech dataset before training.")
    parser.add_argument("--force-download", action="store_true", help="Re-download and re-extract the dataset even if files are already present.")
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=32, help="Training batch size.")
    parser.add_argument("--sample-rate", type=int, default=22050, help="Audio sample rate used for feature extraction.")
    parser.add_argument("--clip-duration", type=float, default=3.0, help="Audio duration in seconds used per sample.")
    parser.add_argument("--n-mels", type=int, default=128, help="Number of mel bins.")
    parser.add_argument("--hop-length", type=int, default=512, help="Hop length used for mel-spectrogram extraction.")
    parser.add_argument("--test-size", type=float, default=0.2, help="Fraction of data reserved for testing.")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed for train/test splitting and TensorFlow.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = ExperimentConfig(
        sample_rate=args.sample_rate,
        clip_duration=args.clip_duration,
        n_mels=args.n_mels,
        hop_length=args.hop_length,
        test_size=args.test_size,
        random_state=args.random_state,
        batch_size=args.batch_size,
        epochs=args.epochs,
    )

    if args.download:
        print(f"Downloading RAVDESS into {args.dataset_dir} ...")
        download_ravdess(args.dataset_dir, force=args.force_download)

    metrics_dir = ensure_dir(args.artifacts_dir / "metrics")
    plots_dir = ensure_dir(args.artifacts_dir / "plots")
    models_dir = ensure_dir(args.artifacts_dir / "models")

    tf.keras.utils.set_random_seed(config.random_state)
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        pass

    metadata = build_metadata(args.dataset_dir)
    metadata.to_csv(metrics_dir / "dataset_index.csv", index=False)

    X, y, filtered_metadata = build_feature_matrix(metadata, config)
    filtered_metadata.to_csv(metrics_dir / "feature_ready_index.csv", index=False)

    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    y_cat = to_categorical(y_encoded)

    sample_indices = np.arange(len(filtered_metadata))
    train_idx, test_idx = train_test_split(
        sample_indices,
        test_size=config.test_size,
        random_state=config.random_state,
        stratify=y_encoded,
    )

    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y_cat[train_idx], y_cat[test_idx]
    y_true = y_encoded[test_idx]

    filtered_metadata.iloc[train_idx].to_csv(metrics_dir / "train_split.csv", index=False)
    filtered_metadata.iloc[test_idx].to_csv(metrics_dir / "test_split.csv", index=False)

    model = build_cnn(input_shape=X_train.shape[1:], num_classes=y_cat.shape[1])
    model.summary()

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_test, y_test),
        epochs=config.epochs,
        batch_size=config.batch_size,
        verbose=1,
    )

    test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
    y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)

    model_path = models_dir / "speech_emotion_cnn.keras"
    model.save(model_path)

    history_dict = {key: [float(value) for value in values] for key, values in history.history.items()}
    save_history_artifacts(history_dict, metrics_dir=metrics_dir, plots_dir=plots_dir)
    evaluation_summary = save_evaluation_artifacts(
        y_true=y_true,
        y_pred=y_pred,
        class_names=label_encoder.classes_.tolist(),
        metrics_dir=metrics_dir,
        plots_dir=plots_dir,
    )

    experiment_summary = {
        "model_path": str(model_path.resolve()),
        "dataset_dir": str(args.dataset_dir.resolve()),
        "num_examples": int(len(filtered_metadata)),
        "num_classes": int(len(label_encoder.classes_)),
        "input_shape": list(X_train.shape[1:]),
        "classes": label_encoder.classes_.tolist(),
        "test_loss": float(test_loss),
        "test_accuracy": float(test_accuracy),
        "best_val_accuracy": float(max(history_dict["val_accuracy"])),
        "final_train_accuracy": float(history_dict["accuracy"][-1]),
        "final_val_accuracy": float(history_dict["val_accuracy"][-1]),
        **evaluation_summary,
    }

    save_json(metrics_dir / "experiment_config.json", config.to_dict())
    save_json(metrics_dir / "label_classes.json", label_encoder.classes_.tolist())
    save_json(metrics_dir / "experiment_summary.json", experiment_summary)

    dataset_summary = {
        "emotion_distribution": filtered_metadata["emotion"].value_counts().sort_index().to_dict(),
        "num_audio_files": int(len(filtered_metadata)),
    }
    save_json(metrics_dir / "dataset_summary.json", dataset_summary)

    print("\nTraining complete.")
    print(f"Model saved to: {model_path}")
    print(f"Test accuracy: {test_accuracy:.4f}")
    print(f"Macro F1: {evaluation_summary['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
