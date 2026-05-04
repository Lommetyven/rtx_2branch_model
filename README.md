# Final Model

Small output-WAV-only GRU model for frame-level decoded audio error detection.

The inference path uses only the decoded output `.wav` file. It does not use the clean input audio, packet metadata, bitstream bytes, RTP headers, or frame labels.

## Contents

- `src/features.py`: output WAV preprocessing, frame feature extraction, sequence building, and scaler handling.
- `src/model.py`: small two-branch fusion GRU architecture.
- `src/train.py`: clean training script for the small fusion GRU candidate.
- `src/infer.py`: clean frame-level inference script for WAV files.
- `candidate/model.pt`: current best small fusion GRU checkpoint.
- `candidate/scalers.npz`: training scalers for temporal and spectral branches.
- `candidate/config.json`: model and preprocessing configuration.
- `candidate/metrics.json`: candidate test metrics and confusion matrix.

## Candidate

The included candidate is the small fusion GRU trained with:

- Optimizer: `AdamW`
- Initial learning rate: `0.002`
- Scheduler: `ReduceLROnPlateau` on validation macro F1
- Sequence length: `11` frames
- Frame size: `10 ms`
- Feature sample rate: `16 kHz`

Candidate test performance:

- Accuracy: `75.84%`
- Macro F1: `72.08%`
- Macro precision: `76.76%`
- Macro recall: `75.55%`

## Inference

Run on a folder of WAV files:

```powershell
python src\infer.py --input C:\path\to\wav_folder --output-dir predictions
```

Run on one WAV file:

```powershell
python src\infer.py --input C:\path\to\file.wav --output-dir predictions
```

The script writes per-frame CSV predictions and a compact `summary.csv`. It does not print results or create plots.

## Training

Train a new small fusion GRU from a prepared `sequences.npz`:

```powershell
python src\train.py --sequence-npz C:\path\to\sequences.npz --output-dir runs\small_fusion_gru
```

The training script saves `model.pt`, `scalers.npz`, `config.json`, and `metrics.json`. It does not print training results or create plots.
