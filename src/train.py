from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from features import CLASS_NAMES, FEATURE_NAMES, SPECTRAL_INDICES, TEMPORAL_INDICES, transform_branch
from model import FusionGRUModel, SmallGRUConfig, parameter_count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the small output-WAV-only fusion GRU.")
    parser.add_argument("--sequence-npz", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("runs") / "small_fusion_gru")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--scheduler-patience", type=int, default=7)
    parser.add_argument("--scheduler-factor", type=float, default=0.5)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--early-stopping-patience", type=int, default=35)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "cuda":
        return torch.device("cuda")
    if device_arg == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_sequence_data(path: Path) -> tuple[dict[str, np.ndarray], list[str]]:
    data = np.load(path, allow_pickle=True)
    class_names = [str(value) for value in data["class_names"].tolist()]
    if class_names != CLASS_NAMES:
        raise ValueError(f"Unexpected class names in {path}: {class_names}")

    feature_names = [str(value) for value in data["feature_names"].tolist()]
    if feature_names != FEATURE_NAMES:
        raise ValueError(f"Unexpected feature names in {path}: {feature_names}")

    arrays = {
        "x_train": data["x_train"].astype(np.float32),
        "y_train": data["y_train"].astype(np.int64),
        "x_val": data["x_val"].astype(np.float32),
        "y_val": data["y_val"].astype(np.int64),
        "x_test": data["x_test"].astype(np.float32),
        "y_test": data["y_test"].astype(np.int64),
    }
    return arrays, feature_names


def fit_sequence_scaler(x_train: np.ndarray, indices: list[int]) -> StandardScaler:
    scaler = StandardScaler()
    flattened = x_train[:, :, indices].reshape(-1, len(indices))
    scaler.fit(flattened)
    return scaler


def make_split(
    arrays: dict[str, np.ndarray],
    split: str,
    temporal_scaler: StandardScaler,
    spectral_scaler: StandardScaler,
) -> TensorDataset:
    x = arrays[f"x_{split}"]
    temporal = transform_branch(x, TEMPORAL_INDICES, temporal_scaler.mean_, temporal_scaler.scale_)
    spectral = transform_branch(x, SPECTRAL_INDICES, spectral_scaler.mean_, spectral_scaler.scale_)
    y = arrays[f"y_{split}"]
    return TensorDataset(
        torch.tensor(temporal, dtype=torch.float32),
        torch.tensor(spectral, dtype=torch.float32),
        torch.tensor(y, dtype=torch.long),
    )


def prepare_datasets(arrays: dict[str, np.ndarray]) -> tuple[dict[str, TensorDataset], StandardScaler, StandardScaler]:
    temporal_scaler = fit_sequence_scaler(arrays["x_train"], TEMPORAL_INDICES)
    spectral_scaler = fit_sequence_scaler(arrays["x_train"], SPECTRAL_INDICES)
    datasets = {
        split: make_split(arrays, split, temporal_scaler, spectral_scaler)
        for split in ("train", "val", "test")
    }
    return datasets, temporal_scaler, spectral_scaler


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, criterion: nn.Module) -> dict:
    model.eval()
    targets = []
    predictions = []
    total_loss = 0.0
    total_count = 0
    with torch.no_grad():
        for x_temporal, x_spectral, y in loader:
            x_temporal = x_temporal.to(device)
            x_spectral = x_spectral.to(device)
            y = y.to(device)
            logits = model(x_temporal, x_spectral)
            loss = criterion(logits, y)
            pred = torch.argmax(logits, dim=1)
            total_loss += float(loss.item()) * y.size(0)
            total_count += y.size(0)
            targets.append(y.cpu().numpy())
            predictions.append(pred.cpu().numpy())

    y_true = np.concatenate(targets)
    y_pred = np.concatenate(predictions)
    return {
        "loss": total_loss / max(total_count, 1),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted")),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=list(range(len(CLASS_NAMES)))).tolist(),
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=list(range(len(CLASS_NAMES))),
            target_names=CLASS_NAMES,
            output_dict=True,
            zero_division=0,
        ),
    }


def class_weights(y_train: np.ndarray, device: torch.device) -> torch.Tensor:
    counts = np.bincount(y_train, minlength=len(CLASS_NAMES)).astype(np.float32)
    if np.any(counts <= 0):
        raise ValueError(f"Training data is missing at least one class: {counts.tolist()}")
    weights = counts.sum() / (len(CLASS_NAMES) * counts)
    return torch.tensor(weights, dtype=torch.float32, device=device)


def train_model(
    model: nn.Module,
    loaders: dict[str, DataLoader],
    y_train: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[nn.Module, list[dict], int, float]:
    criterion = nn.CrossEntropyLoss(weight=class_weights(y_train, device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=args.scheduler_factor,
        patience=args.scheduler_patience,
        min_lr=args.min_lr,
    )

    best_state = None
    best_epoch = -1
    best_val_f1 = -1.0
    stale_epochs = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        train_count = 0
        for x_temporal, x_spectral, y in loaders["train"]:
            x_temporal = x_temporal.to(device)
            x_spectral = x_spectral.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x_temporal, x_spectral), y)
            loss.backward()
            optimizer.step()
            train_loss += float(loss.item()) * y.size(0)
            train_count += y.size(0)

        val_metrics = evaluate(model, loaders["val"], device, criterion)
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss / max(train_count, 1),
                "val_loss": val_metrics["loss"],
                "val_f1_macro": val_metrics["f1_macro"],
                "val_accuracy": val_metrics["accuracy"],
                "lr": float(optimizer.param_groups[0]["lr"]),
            }
        )
        scheduler.step(val_metrics["f1_macro"])

        if val_metrics["f1_macro"] > best_val_f1:
            best_val_f1 = val_metrics["f1_macro"]
            best_epoch = epoch
            stale_epochs = 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            stale_epochs += 1
            if stale_epochs >= args.early_stopping_patience:
                break

    if best_state is None:
        raise RuntimeError("Training did not produce a best checkpoint.")
    model.load_state_dict(best_state)
    return model, history, best_epoch, best_val_f1


def save_config(path: Path, args: argparse.Namespace, device: torch.device, best_epoch: int, best_val_f1: float) -> None:
    config = {
        "model": "small_fusion_gru",
        "sample_rate": 16_000,
        "frame_ms": 10.0,
        "sequence_length": 11,
        "feature_names": FEATURE_NAMES,
        "class_names": CLASS_NAMES,
        "gru_hidden_dim": 48,
        "embed_dim": 32,
        "fusion_hidden_dim": 64,
        "optimizer": "AdamW",
        "initial_lr": args.lr,
        "weight_decay": args.weight_decay,
        "scheduler": "ReduceLROnPlateau",
        "scheduler_metric": "val_f1_macro",
        "scheduler_patience": args.scheduler_patience,
        "scheduler_factor": args.scheduler_factor,
        "min_lr": args.min_lr,
        "early_stopping_patience": args.early_stopping_patience,
        "seed": args.seed,
        "device": str(device),
        "best_epoch": best_epoch,
        "best_val_f1_macro": best_val_f1,
    }
    path.write_text(json.dumps(config, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    arrays, _ = load_sequence_data(args.sequence_npz)
    datasets, temporal_scaler, spectral_scaler = prepare_datasets(arrays)
    loaders = {
        "train": DataLoader(datasets["train"], batch_size=args.batch_size, shuffle=True),
        "val": DataLoader(datasets["val"], batch_size=args.batch_size, shuffle=False),
        "test": DataLoader(datasets["test"], batch_size=args.batch_size, shuffle=False),
    }

    model = FusionGRUModel(SmallGRUConfig()).to(device)
    model, history, best_epoch, best_val_f1 = train_model(model, loaders, arrays["y_train"], args, device)
    test_metrics = evaluate(model, loaders["test"], device, nn.CrossEntropyLoss())

    torch.save(model.state_dict(), args.output_dir / "model.pt")
    np.savez(
        args.output_dir / "scalers.npz",
        temporal_mean=temporal_scaler.mean_,
        temporal_scale=temporal_scaler.scale_,
        spectral_mean=spectral_scaler.mean_,
        spectral_scale=spectral_scaler.scale_,
    )
    save_config(args.output_dir / "config.json", args, device, best_epoch, best_val_f1)

    metrics = {
        "best_epoch": best_epoch,
        "best_val_f1_macro": best_val_f1,
        "epochs_ran": len(history),
        "parameter_count": parameter_count(model),
        "history": history,
        "test_metrics": test_metrics,
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
