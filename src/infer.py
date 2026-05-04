from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from features import CLASS_NAMES, MAIN_CLASS_BY_CLASS, load_scalers, transform_for_model, wav_to_sequences
from model import SmallGRUConfig, load_model


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run frame-level inference with the small output-WAV-only GRU.")
    parser.add_argument("--input", type=Path, required=True, help="WAV file or directory containing WAV files.")
    parser.add_argument("--output-dir", type=Path, default=Path("predictions"))
    parser.add_argument("--candidate-dir", type=Path, default=PACKAGE_ROOT / "candidate")
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    return parser.parse_args()


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "cuda":
        return torch.device("cuda")
    if device_arg == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_config(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def wav_paths(input_path: Path) -> list[Path]:
    if input_path.is_file():
        if input_path.suffix.lower() != ".wav":
            raise ValueError(f"Input file is not a WAV: {input_path}")
        return [input_path]
    if input_path.is_dir():
        paths = sorted(input_path.glob("*.wav"))
        if not paths:
            raise FileNotFoundError(f"No WAV files found in {input_path}")
        return paths
    raise FileNotFoundError(input_path)


def predict_probabilities(
    model: torch.nn.Module,
    temporal: np.ndarray,
    spectral: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    probabilities = []
    with torch.no_grad():
        for start in range(0, temporal.shape[0], batch_size):
            end = start + batch_size
            x_temporal = torch.from_numpy(temporal[start:end]).to(device)
            x_spectral = torch.from_numpy(spectral[start:end]).to(device)
            logits = model(x_temporal, x_spectral)
            probabilities.append(torch.softmax(logits, dim=1).cpu().numpy())
    return np.concatenate(probabilities, axis=0).astype(np.float32)


def frame_rows(wav_path: Path, metadata: dict, probabilities: np.ndarray) -> list[dict]:
    prediction_ids = np.argmax(probabilities, axis=1)
    confidences = np.max(probabilities, axis=1)
    rows = []
    for frame_index, class_id in enumerate(prediction_ids):
        class_name = CLASS_NAMES[int(class_id)]
        row = {
            "file": wav_path.name,
            "frame_index": frame_index,
            "start_ms": round(frame_index * metadata["frame_ms"], 3),
            "end_ms": round((frame_index + 1) * metadata["frame_ms"], 3),
            "predicted_class": class_name,
            "predicted_main_class": MAIN_CLASS_BY_CLASS[class_name],
            "confidence": float(confidences[frame_index]),
        }
        for name, probability in zip(CLASS_NAMES, probabilities[frame_index]):
            row[f"prob_{name}"] = float(probability)
        rows.append(row)
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def summarize(wav_path: Path, metadata: dict, probabilities: np.ndarray, prediction_csv: Path) -> dict:
    prediction_ids = np.argmax(probabilities, axis=1)
    predicted_classes = [CLASS_NAMES[int(class_id)] for class_id in prediction_ids]
    predicted_main_classes = [MAIN_CLASS_BY_CLASS[name] for name in predicted_classes]
    class_counts = Counter(predicted_classes)
    main_class_counts = Counter(predicted_main_classes)
    total_frames = len(predicted_classes)
    dominant_class, dominant_class_count = class_counts.most_common(1)[0]
    dominant_main_class, dominant_main_count = main_class_counts.most_common(1)[0]

    return {
        "file": wav_path.name,
        "input_sample_rate": metadata["input_sample_rate"],
        "feature_sample_rate": metadata["feature_sample_rate"],
        "total_frames": total_frames,
        "duration_seconds": metadata["duration_seconds"],
        "mean_confidence": float(np.max(probabilities, axis=1).mean()),
        "dominant_class": dominant_class,
        "dominant_class_fraction": dominant_class_count / total_frames,
        "dominant_main_class": dominant_main_class,
        "dominant_main_class_fraction": dominant_main_count / total_frames,
        "prediction_csv": str(prediction_csv),
        **{f"class_count_{name}": int(class_counts.get(name, 0)) for name in CLASS_NAMES},
        **{
            f"main_count_{name}": int(main_class_counts.get(name, 0))
            for name in ["normal", "packet_loss_plc", "packet_loss_no_plc", "repeated_packet", "encryption_noise"]
        },
    }


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    config = load_config(args.candidate_dir / "config.json")
    model = load_model(args.candidate_dir / "model.pt", device, SmallGRUConfig())
    scalers = load_scalers(args.candidate_dir / "scalers.npz")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    for wav_path in wav_paths(args.input):
        sequences, metadata = wav_to_sequences(
            wav_path,
            target_sample_rate=int(config["sample_rate"]),
            frame_ms=float(config["frame_ms"]),
            sequence_length=int(config["sequence_length"]),
        )
        temporal, spectral = transform_for_model(sequences, scalers)
        probabilities = predict_probabilities(model, temporal, spectral, device, args.batch_size)

        prediction_csv = args.output_dir / f"{wav_path.stem}_frame_predictions.csv"
        write_csv(prediction_csv, frame_rows(wav_path, metadata, probabilities))
        summary_rows.append(summarize(wav_path, metadata, probabilities, prediction_csv))

    write_csv(args.output_dir / "summary.csv", summary_rows)


if __name__ == "__main__":
    main()
