# Speech Enhancement Pipeline

Local speech enhancement pipeline using **VoiceFixer + ffmpeg post-processing**.

This project targets the workflow described in `work.md` and `plan_revised.md`: take noisy speech inputs (commonly 24 kHz WAV), enhance clarity and perceived quality, and produce deterministic **48 kHz mono WAV** output suitable for self-hosted/server use.

## Features

- Fully local processing (no external API inference)
- VoiceFixer restoration with two strengths:
  - `standard` -> VoiceFixer mode `0`
  - `enhanced` -> VoiceFixer mode `1` (default)
- Automatic backend behavior:
  - `auto`: try VoiceFixer, then fall back to ffmpeg-only restoration
  - `voicefixer`: require VoiceFixer
  - `ffmpeg`: skip VoiceFixer and run local fallback chain
- Fixed output format: 48,000 Hz, mono, PCM WAV
- Post chain:
  - corrective EQ
  - de-essing
  - compression
  - two-pass loudness normalization (EBU R128 loudnorm)

## Repository Layout

```text
speech_enhancement/
  enhance.py
  requirements.txt
  configs/
    default.yaml
  audio/
  output/
  work.md
  plan_revised.md
  discussion.md
```

## Requirements

- Python 3.10+
- `ffmpeg` available on PATH
- Optional CUDA runtime (if using `--cuda 1`)

Python packages (from `requirements.txt`):

- `voicefixer`
- `numpy`
- `soundfile`
- `pyyaml`

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
ffmpeg -version
```

## Quick Start

```bash
python enhance.py \
  --in audio/input.wav \
  --out output/input_enhanced_48k.wav \
  --strength enhanced \
  --backend auto \
  --cuda 0
```

## CLI Arguments

`enhance.py` supports:

- `--in` (required): input WAV path
- `--out` (required): output WAV path
- `--strength`: `standard` or `enhanced`
- `--cuda`: `0` (CPU) or `1` (GPU)
- `--backend`: `auto`, `voicefixer`, or `ffmpeg`
- `--config`: config path (default `configs/default.yaml`)
- `--work-dir`: intermediate files directory (default `output`)

## Configuration

Default config (`configs/default.yaml`):

```yaml
enhancement_strength: enhanced
loudness_target_lufs: -16
deess_max_reduction_db: 4.0
eq_enable: true
deess_enable: true
compression_enable: true
```

Notes:

- `enhancement_strength` is used when `--strength` is omitted.
- `deess_max_reduction_db` controls de-esser intensity in post-processing.
- `loudness_target_lufs` controls final loudness target for two-pass normalization.

## Processing Pipeline

For each file, `enhance.py` runs:

1. **Preflight**: force mono PCM WAV
2. **Restoration**:
   - VoiceFixer (preferred), or
   - ffmpeg fallback chain (when VoiceFixer unavailable / disabled)
3. **Resample** to 48 kHz mono
4. **Post processing**: EQ, de-ess, compression
5. **Two-pass loudnorm** to target LUFS and true-peak constraint

## VoiceFixer Weights

When VoiceFixer is used, model weights are downloaded on first run and cached under:

- `~/.cache/voicefixer/analysis_module/checkpoints/vf.ckpt`
- `~/.cache/voicefixer/synthesis_module/44100/model.ckpt-1490000_trimed.pt`

If downloading/importing VoiceFixer fails in `--backend auto`, the script falls back to ffmpeg-only restoration.

## Expected Output

- WAV
- 48,000 Hz sample rate
- Mono
- Loudness normalized (default target: -16 LUFS)

## Source Notes

This README is based on:

- `work.md` (project objective and deliverable constraints)
- `plan_revised.md` (pipeline design and acceptance criteria)
- `discussion.md` (model/process exploration)
- Actual implementation in `enhance.py`
