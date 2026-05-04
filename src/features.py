from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


EPS = 1e-8
TARGET_SAMPLE_RATE = 16_000
FRAME_MS = 10.0
SEQUENCE_LENGTH = 11

CLASS_NAMES = [
    "normal",
    "dropout_plc",
    "burst_plc",
    "dropout_no_plc",
    "burst_no_plc",
    "repeated_packet",
    "encryption_noise",
    "corrupted_packet",
]

MAIN_CLASS_BY_CLASS = {
    "normal": "normal",
    "dropout_plc": "packet_loss_plc",
    "burst_plc": "packet_loss_plc",
    "dropout_no_plc": "packet_loss_no_plc",
    "burst_no_plc": "packet_loss_no_plc",
    "repeated_packet": "repeated_packet",
    "encryption_noise": "encryption_noise",
    "corrupted_packet": "encryption_noise",
}

TEMPORAL_FEATURES = [
    "frame_similarity",
    "spectral_flux",
    "prediction_error",
    "autocorr_peak",
    "zero_crossing_rate",
]
SPECTRAL_FEATURES = [
    "spectral_centroid",
    "spectral_bandwidth",
    "spectral_rolloff",
    "spectral_flatness",
    "rms",
]
FEATURE_NAMES = TEMPORAL_FEATURES + SPECTRAL_FEATURES
TEMPORAL_INDICES = [0, 1, 2, 3, 4]
SPECTRAL_INDICES = [5, 6, 7, 8, 9]


def safe_log(array: np.ndarray) -> np.ndarray:
    return np.log(np.clip(array, EPS, None))


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a_norm = float(np.linalg.norm(a))
    b_norm = float(np.linalg.norm(b))
    if a_norm < EPS and b_norm < EPS:
        return 1.0
    if a_norm < EPS or b_norm < EPS:
        return 0.0
    return float(np.dot(a, b) / (a_norm * b_norm))


def compute_frame_features(current_frame: np.ndarray, previous_frame: np.ndarray, sample_rate: int) -> list[float]:
    current = np.asarray(current_frame, dtype=np.float32)
    previous = np.asarray(previous_frame, dtype=np.float32)

    rms = float(np.sqrt(np.mean(current**2)))
    prediction_error = float(np.mean((current - previous) ** 2))
    frame_similarity = cosine_similarity(current, previous)

    signs = np.signbit(current)
    zero_crossing_rate = float(np.mean(signs[1:] != signs[:-1]))

    window = np.hanning(len(current)).astype(np.float32)
    current_spec = np.fft.rfft(current * window)
    previous_spec = np.fft.rfft(previous * window)
    current_mag = np.abs(current_spec)
    previous_mag = np.abs(previous_spec)
    freqs = np.fft.rfftfreq(len(current), d=1.0 / sample_rate)

    spectral_flux = float(np.mean((current_mag - previous_mag) ** 2))

    mag_sum = float(np.sum(current_mag))
    if mag_sum < EPS:
        spectral_centroid = 0.0
        spectral_bandwidth = 0.0
        spectral_rolloff = 0.0
    else:
        spectral_centroid = float(np.sum(freqs * current_mag) / mag_sum)
        spectral_bandwidth = float(np.sqrt(np.sum(((freqs - spectral_centroid) ** 2) * current_mag) / mag_sum))
        cumulative = np.cumsum(current_mag)
        rolloff_idx = int(np.searchsorted(cumulative, 0.85 * cumulative[-1], side="left"))
        spectral_rolloff = float(freqs[min(rolloff_idx, len(freqs) - 1)])

    current_power = current_mag**2
    spectral_flatness = float(np.exp(np.mean(safe_log(current_power + EPS))) / (np.mean(current_power) + EPS))

    autocorr = np.correlate(current, current, mode="full")[len(current) - 1 :]
    if autocorr[0] < EPS:
        autocorr_peak = 0.0
    else:
        max_lag = max(2, len(current) // 2)
        autocorr_peak = float(np.max(autocorr[1:max_lag]) / autocorr[0])

    return [
        frame_similarity,
        spectral_flux,
        prediction_error,
        autocorr_peak,
        zero_crossing_rate,
        spectral_centroid,
        spectral_bandwidth,
        spectral_rolloff,
        spectral_flatness,
        rms,
    ]


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    audio, sample_rate = sf.read(path, dtype="float32")
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    return audio.astype(np.float32), int(sample_rate)


def resample_audio(audio: np.ndarray, original_sr: int, target_sr: int) -> np.ndarray:
    if original_sr == target_sr:
        return audio.astype(np.float32)
    gcd = math.gcd(int(original_sr), int(target_sr))
    up = int(target_sr // gcd)
    down = int(original_sr // gcd)
    return resample_poly(audio, up, down).astype(np.float32)


def ensure_length(audio: np.ndarray, expected_samples: int) -> np.ndarray:
    if len(audio) == expected_samples:
        return audio.astype(np.float32)
    if len(audio) > expected_samples:
        return audio[:expected_samples].astype(np.float32)
    padding = np.zeros(expected_samples - len(audio), dtype=np.float32)
    return np.concatenate([audio.astype(np.float32), padding], axis=0)


def compute_feature_matrix(audio: np.ndarray, sample_rate: int, frame_ms: float = FRAME_MS) -> tuple[np.ndarray, int]:
    frame_samples = int(round(sample_rate * frame_ms / 1000.0))
    if frame_samples < 2:
        raise ValueError(f"Invalid frame size: sample_rate={sample_rate}, frame_ms={frame_ms}")

    total_frames = max(1, int(math.ceil(len(audio) / frame_samples)))
    audio = ensure_length(audio, total_frames * frame_samples)

    features = np.zeros((total_frames, len(FEATURE_NAMES)), dtype=np.float32)
    previous = np.zeros(frame_samples, dtype=np.float32)
    for frame_index in range(total_frames):
        start = frame_index * frame_samples
        current = audio[start : start + frame_samples]
        features[frame_index] = np.asarray(compute_frame_features(current, previous, sample_rate), dtype=np.float32)
        previous = current
    return features, frame_samples


def build_causal_sequences(features: np.ndarray, sequence_length: int = SEQUENCE_LENGTH) -> np.ndarray:
    sequences = np.zeros((features.shape[0], sequence_length, features.shape[1]), dtype=np.float32)
    for frame_index in range(features.shape[0]):
        start = max(0, frame_index - sequence_length + 1)
        rows = features[start : frame_index + 1]
        sequences[frame_index, -len(rows) :, :] = rows
    return sequences


def wav_to_sequences(
    wav_path: Path,
    target_sample_rate: int = TARGET_SAMPLE_RATE,
    frame_ms: float = FRAME_MS,
    sequence_length: int = SEQUENCE_LENGTH,
) -> tuple[np.ndarray, dict]:
    audio, input_sample_rate = read_wav(wav_path)
    if input_sample_rate != target_sample_rate:
        audio = resample_audio(audio, input_sample_rate, target_sample_rate)
    features, frame_samples = compute_feature_matrix(audio, target_sample_rate, frame_ms)
    metadata = {
        "input_sample_rate": input_sample_rate,
        "feature_sample_rate": target_sample_rate,
        "frame_samples": frame_samples,
        "frame_ms": 1000.0 * frame_samples / target_sample_rate,
        "total_frames": int(features.shape[0]),
        "duration_seconds": features.shape[0] * frame_samples / target_sample_rate,
    }
    return build_causal_sequences(features, sequence_length), metadata


def load_scalers(path: Path) -> dict[str, np.ndarray]:
    data = np.load(path)
    return {
        "temporal_mean": data["temporal_mean"].astype(np.float32),
        "temporal_scale": data["temporal_scale"].astype(np.float32),
        "spectral_mean": data["spectral_mean"].astype(np.float32),
        "spectral_scale": data["spectral_scale"].astype(np.float32),
    }


def transform_branch(sequences: np.ndarray, indices: list[int], mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    branch = sequences[:, :, indices]
    scaled = (branch - mean.reshape(1, 1, -1)) / scale.reshape(1, 1, -1)
    return scaled.astype(np.float32)


def transform_for_model(sequences: np.ndarray, scalers: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    temporal = transform_branch(
        sequences,
        TEMPORAL_INDICES,
        scalers["temporal_mean"],
        scalers["temporal_scale"],
    )
    spectral = transform_branch(
        sequences,
        SPECTRAL_INDICES,
        scalers["spectral_mean"],
        scalers["spectral_scale"],
    )
    return temporal, spectral
