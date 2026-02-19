# plan.md — VoiceFixer + Post Chain (EQ / De-ess / Comp / LUFS) with 48 kHz Output

## Goal
Given an input speech file (typically **24,000 Hz WAV**), produce an enhanced output at **48,000 Hz** that matches the *reference enhancement characteristics* observed in the provided example pairs (Female 1 & Female 2):

- Strong neural denoising
- **Learned bandwidth extension up to ~18–20 kHz**
- Clean, dark silence regions
- Bright but controlled consonants
- Increased perceived loudness and clarity
- No voice conversion or formant shifting

The solution must be:
- Fully **local** (no external APIs)
- Server-runnable
- Reproducible via CLI
- Simple enough to fit a $300 scope

---

## Key Design Decision (from Reference Analysis)

Analysis of both reference pairs shows:
- **Aggressive bandwidth extension** aligned with voiced speech (not EQ)
- **Adaptive strength** across files (Female 2 is more aggressive than Female 1)
- Mandatory **post de-essing** to control reconstructed HF
- Compression + loudness normalization as part of the “wow factor”

Therefore:
> We explicitly expose **two VoiceFixer modes** and a minimal set of tuning knobs, rather than a single fixed preset.

---

## Enhancement Modes (Client-Facing)

### Enhancement Strength
This maps directly to VoiceFixer inference modes.

| Client Setting | VoiceFixer Mode | Description |
|---------------|-----------------|-------------|
| Standard      | mode = 0        | Conservative, more natural, lighter HF reconstruction |
| Enhanced      | mode = 1        | Aggressive restoration, strong HF reconstruction (matches references) |

Mode 2 is intentionally excluded (unstable / experimental).

Default: **Enhanced (mode 1)**

---

## Repo Layout
```
repo/
  plan.md
  requirements.txt
  enhance.py
  configs/
    default.yaml
  input/
  output/
```

---

## Environment

### Python
- Python 3.10+
- PyTorch (CPU or CUDA depending on server)

### System Dependencies
- **ffmpeg** (required)
  - resampling
  - EQ
  - de-ess approximation
  - compression
  - loudness normalization (EBU R128)

---

## Install

### 1) Virtual Environment
```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

### 2) Python Packages

`requirements.txt`
- voicefixer
- numpy
- soundfile
- pyyaml

```bash
pip install -r requirements.txt
```

### 3) Verify ffmpeg
```bash
ffmpeg -version
```

---

## Processing Pipeline (High Level)

### Input
- WAV, typically 24 kHz
- Mono preferred (stereo folded to mono)

### Output
- WAV at **48,000 Hz**
- Mono
- Loudness-normalized (default −16 LUFS)
- True peak ≤ −1.0 dBTP

Pipeline:
1) Preflight (mono conversion, clean PCM)
2) VoiceFixer restoration (mode 0 or 1)
3) Resample to 48 kHz
4) Post-processing chain:
   - Corrective EQ
   - De-ess
   - Speech-aware compression
   - Loudness normalization

---

## Detailed Steps

### Step 0 — Preflight
```bash
ffmpeg -y -i input.wav -ac 1 -c:a pcm_s16le output/_preflight.wav
```

---

### Step 1 — VoiceFixer Restoration

In `enhance.py`:
```python
from voicefixer import VoiceFixer

vf = VoiceFixer()
vf.restore(
    input="output/_preflight.wav",
    output="output/_vf.wav",
    cuda=True,
    mode=0 or 1
)
```

Observations:
- Mode 1 produces HF reconstruction consistent with both reference pairs
- Mode 0 is kept as a safer fallback

Output sample rate is typically ~44.1 kHz.

---

### Step 2 — Resample to 48,000 Hz (Mandatory)

```bash
ffmpeg -y -i output/_vf.wav -ar 48000 -ac 1 -c:a pcm_s16le output/_vf_48k.wav
```

---

### Step 3 — Corrective EQ (Gentle)

Purpose: tonal cleanup, **not** enhancement (already done by VoiceFixer).

Baseline curve:
- High-pass: ~80 Hz
- Mud cut: −2 dB @ ~300 Hz
- Presence: +1–2 dB @ ~4 kHz
- Optional very light shelf above 10 kHz (use sparingly)

---

### Step 4 — De-essing (Mandatory)

Required due to strong HF reconstruction.

Settings:
- Target band: 5–9 kHz
- Max reduction: 3–4 dB
- Triggered only during sibilant spikes

Goal:
- Preserve brightness
- Prevent harshness or piercing consonants

---

### Step 5 — Mild Compression

Purpose: intelligibility and contrast, not loudness.

Typical settings:
- Ratio: ~2:1
- Attack: ~20 ms
- Release: ~80–120 ms
- Gain reduction: 2–4 dB

---

### Step 6 — Loudness Normalization (Two-Pass)

Target:
- Integrated loudness: −16 LUFS (configurable)
- True peak: −1.0 dBTP
- LRA: 11

Measurement pass:
```bash
ffmpeg -i output/_vf_48k.wav -af loudnorm=I=-16:TP=-1:LRA=11:print_format=json -f null -
```

Apply second pass using measured values for deterministic output.

---

## CLI Usage

```bash
python enhance.py   --in input/Female.wav   --out output/Female_enhanced_48k.wav   --strength enhanced   --cuda 1
```

Where:
- `strength=standard` → VoiceFixer mode 0
- `strength=enhanced` → VoiceFixer mode 1

---

## Configurable Knobs (configs/default.yaml)

- enhancement_strength: standard | enhanced
- loudness_target_lufs: -16
- deess_max_reduction_db: 4.0
- eq_enable: true
- compression_enable: true

Knobs are intentionally limited to prevent misuse.

---

## Acceptance Criteria

For each test file:
- Output SR = 48,000 Hz
- Clean silence regions
- Clear consonants
- Extended HF up to ~18–20 kHz
- No audible artifacts (metallic, watery, lisping)
- Perceptually comparable to provided enhanced references

---

## Milestones (Realistic for $300)

Day 1:
- VoiceFixer integration
- Two-mode switching
- 48 kHz output
- Basic loudness normalization

Day 2:
- EQ, de-ess, compression tuning
- Match Female 1 & Female 2 reference character

Day 3 (buffer):
- Minor tuning based on feedback
- Final A/B outputs

---

## Notes

- This pipeline intentionally avoids training or fine-tuning.
- Quality comes from pretrained restoration + disciplined post-processing.
- Reference MP3s may hide artifacts; all evaluation is done in WAV.

---
