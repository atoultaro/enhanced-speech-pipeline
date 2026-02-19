#!/usr/bin/env python3
import argparse
import json
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Dict


def run_cmd(cmd: list[str], capture: bool = False) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd,
        check=True,
        text=True,
        capture_output=capture,
    )


def load_config(config_path: Path) -> Dict:
    cfg: Dict[str, object] = {}
    with config_path.open("r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if ":" not in line:
                continue
            key, value = line.split(":", 1)
            key = key.strip()
            value = value.strip()
            if value.lower() in {"true", "false"}:
                cfg[key] = value.lower() == "true"
            else:
                try:
                    if "." in value:
                        cfg[key] = float(value)
                    else:
                        cfg[key] = int(value)
                except ValueError:
                    cfg[key] = value
    return cfg


def strength_to_mode(strength: str) -> int:
    mapping = {"standard": 0, "enhanced": 1}
    if strength not in mapping:
        raise ValueError(f"Unsupported strength '{strength}'. Use one of: {', '.join(mapping)}")
    return mapping[strength]


def ffmpeg_preflight(input_path: Path, out_path: Path) -> None:
    run_cmd(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(input_path),
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            str(out_path),
        ]
    )


def run_voicefixer(input_path: Path, out_path: Path, mode: int, cuda: bool) -> None:
    ensure_voicefixer_weights()
    try:
        from voicefixer import VoiceFixer
    except Exception as exc:
        raise RuntimeError(
            "Failed to import voicefixer. Install dependencies with: pip install -r requirements.txt"
        ) from exc

    vf = VoiceFixer()
    vf.restore(
        input=str(input_path),
        output=str(out_path),
        cuda=cuda,
        mode=mode,
    )


def _human_size(num_bytes: float) -> str:
    units = ["B", "KB", "MB", "GB"]
    size = float(num_bytes)
    for unit in units:
        if size < 1024.0 or unit == units[-1]:
            return f"{size:.1f}{unit}"
        size /= 1024.0
    return f"{size:.1f}GB"


def _download_with_progress(url: str, dest: Path, label: str) -> None:
    if shutil.which("curl"):
        _download_with_curl(url=url, dest=dest, label=label)
        return

    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url) as resp, part.open("wb") as f:
        total = resp.headers.get("Content-Length")
        total_bytes = int(total) if total else 0
        downloaded = 0
        chunk_size = 1024 * 1024
        start = time.time()
        last_print = 0.0
        while True:
            chunk = resp.read(chunk_size)
            if not chunk:
                break
            f.write(chunk)
            downloaded += len(chunk)
            now = time.time()
            if now - last_print >= 0.2:
                elapsed = max(now - start, 1e-6)
                speed = downloaded / elapsed
                if total_bytes > 0:
                    pct = downloaded * 100.0 / total_bytes
                    msg = (
                        f"\r{label}: {pct:6.2f}% "
                        f"({_human_size(downloaded)}/{_human_size(total_bytes)}) "
                        f"@ {_human_size(speed)}/s"
                    )
                else:
                    msg = f"\r{label}: {_human_size(downloaded)} @ {_human_size(speed)}/s"
                print(msg, end="", flush=True)
                last_print = now
    part.replace(dest)
    print(f"\r{label}: done ({_human_size(dest.stat().st_size)}){' ' * 20}")


def _download_with_curl(url: str, dest: Path, label: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    print(f"{label}: downloading with curl progress bar...")
    run_cmd(
        [
            "curl",
            "-L",
            "--fail",
            "--progress-bar",
            "--connect-timeout",
            "20",
            "--speed-time",
            "30",
            "--speed-limit",
            "1024",
            "-o",
            str(part),
            url,
        ]
    )
    part.replace(dest)
    print(f"{label}: done ({_human_size(dest.stat().st_size)})")


def ensure_voicefixer_weights() -> None:
    home = Path.home()
    weights = [
        (
            "VoiceFixer analysis (vf.ckpt)",
            "https://zenodo.org/record/5600188/files/vf.ckpt?download=1",
            home / ".cache/voicefixer/analysis_module/checkpoints/vf.ckpt",
        ),
        (
            "VoiceFixer vocoder (TFGAN)",
            "https://zenodo.org/record/5469951/files/model.ckpt-1490000_trimed.pt?download=1",
            home / ".cache/voicefixer/synthesis_module/44100/model.ckpt-1490000_trimed.pt",
        ),
    ]
    for label, url, path in weights:
        if path.exists() and path.stat().st_size > 0:
            print(f"{label}: cached ({_human_size(path.stat().st_size)})")
            continue
        print(f"{label}: downloading...")
        _download_with_progress(url=url, dest=path, label=label)


def ffmpeg_restore_fallback(input_path: Path, out_path: Path) -> None:
    # Local fallback when VoiceFixer is unavailable in offline environments.
    restore_chain = ",".join(
        [
            "highpass=f=70",
            "afftdn=nf=-35:nt=w:om=o",
            "anlmdn=s=0.004:p=0.003:r=0.01:m=11",
            "equalizer=f=4200:t=q:w=1.2:g=1.2",
            "highshelf=f=10000:g=1",
        ]
    )
    run_cmd(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(input_path),
            "-af",
            restore_chain,
            "-ar",
            "44100",
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            str(out_path),
        ]
    )


def ffmpeg_resample_48k(input_path: Path, out_path: Path) -> None:
    run_cmd(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(input_path),
            "-ar",
            "48000",
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            str(out_path),
        ]
    )


def build_post_chain(cfg: Dict) -> str:
    filters = []
    if cfg.get("eq_enable", True):
        filters.extend(
            [
                "highpass=f=80",
                "equalizer=f=300:t=q:w=1:g=-2",
                "equalizer=f=4000:t=q:w=1.2:g=1.5",
                "highshelf=f=10000:g=0.8",
            ]
        )
    if cfg.get("deess_enable", True):
        deess_amount = float(cfg.get("deess_max_reduction_db", 4.0)) / 20.0
        deess_amount = max(0.05, min(deess_amount, 0.9))
        filters.append(f"deesser=i={deess_amount:.3f}:m=0.5:f=0.5:s=o")
    if cfg.get("compression_enable", True):
        filters.append("acompressor=threshold=-18dB:ratio=2:attack=20:release=100:makeup=2")
    if not filters:
        return "anull"
    return ",".join(filters)


def ffmpeg_apply_post(input_path: Path, out_path: Path, post_chain: str) -> None:
    run_cmd(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(input_path),
            "-af",
            post_chain,
            "-ar",
            "48000",
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            str(out_path),
        ]
    )


def extract_loudnorm_json(stderr_text: str) -> Dict[str, str]:
    match = re.search(r"\{[\s\S]*\}", stderr_text)
    if not match:
        raise RuntimeError("Could not parse loudnorm JSON from ffmpeg output.")
    return json.loads(match.group(0))


def ffmpeg_loudnorm_two_pass(input_path: Path, out_path: Path, target_lufs: float) -> None:
    measure = run_cmd(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(input_path),
            "-af",
            f"loudnorm=I={target_lufs}:TP=-1:LRA=11:print_format=json",
            "-f",
            "null",
            "-",
        ],
        capture=True,
    )
    stats = extract_loudnorm_json(measure.stderr)
    loudnorm_apply = (
        f"loudnorm=I={target_lufs}:TP=-1:LRA=11:"
        f"measured_I={stats['input_i']}:"
        f"measured_LRA={stats['input_lra']}:"
        f"measured_TP={stats['input_tp']}:"
        f"measured_thresh={stats['input_thresh']}:"
        f"offset={stats['target_offset']}:"
        "linear=true:print_format=summary"
    )
    run_cmd(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(input_path),
            "-af",
            loudnorm_apply,
            "-ar",
            "48000",
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            str(out_path),
        ]
    )


def enhance_one(
    input_path: Path,
    output_path: Path,
    cfg: Dict,
    strength: str,
    cuda: bool,
    work_dir: Path,
    backend: str,
) -> None:
    work_dir.mkdir(parents=True, exist_ok=True)
    mode = strength_to_mode(strength)

    stem = output_path.stem
    preflight = work_dir / f"{stem}_preflight.wav"
    vf_out = work_dir / f"{stem}_vf.wav"
    vf_48k = work_dir / f"{stem}_vf_48k.wav"
    post = work_dir / f"{stem}_post.wav"

    ffmpeg_preflight(input_path, preflight)
    if backend == "ffmpeg":
        print("Backend set to ffmpeg. Skipping VoiceFixer stage.")
        ffmpeg_restore_fallback(preflight, vf_out)
    elif backend == "voicefixer":
        run_voicefixer(preflight, vf_out, mode=mode, cuda=cuda)
        print("VoiceFixer stage: enabled")
    else:
        try:
            run_voicefixer(preflight, vf_out, mode=mode, cuda=cuda)
            print("VoiceFixer stage: enabled")
        except KeyboardInterrupt:
            print("VoiceFixer download interrupted. Falling back to local ffmpeg restoration.")
            ffmpeg_restore_fallback(preflight, vf_out)
        except Exception as exc:
            print(f"VoiceFixer stage unavailable ({exc}). Falling back to local ffmpeg restoration.")
            ffmpeg_restore_fallback(preflight, vf_out)
    ffmpeg_resample_48k(vf_out, vf_48k)
    post_chain = build_post_chain(cfg)
    ffmpeg_apply_post(vf_48k, post, post_chain=post_chain)
    ffmpeg_loudnorm_two_pass(
        post,
        output_path,
        target_lufs=float(cfg.get("loudness_target_lufs", -16)),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Speech enhancement pipeline using VoiceFixer + ffmpeg post chain.")
    parser.add_argument("--in", dest="input_file", required=True, help="Input WAV path.")
    parser.add_argument("--out", dest="output_file", required=True, help="Output WAV path.")
    parser.add_argument(
        "--strength",
        default=None,
        choices=["standard", "enhanced"],
        help="Enhancement strength (standard=mode0, enhanced=mode1).",
    )
    parser.add_argument("--cuda", type=int, default=0, choices=[0, 1], help="Use CUDA (1) or CPU (0).")
    parser.add_argument(
        "--backend",
        default="auto",
        choices=["auto", "voicefixer", "ffmpeg"],
        help="auto: try VoiceFixer then fallback; voicefixer: require VoiceFixer; ffmpeg: skip VoiceFixer.",
    )
    parser.add_argument("--config", default="configs/default.yaml", help="YAML config path.")
    parser.add_argument("--work-dir", default="output", help="Directory for intermediate files.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_path = Path(args.input_file)
    output_path = Path(args.output_file)
    config_path = Path(args.config)
    work_dir = Path(args.work_dir)

    if not input_path.exists():
        print(f"Input not found: {input_path}", file=sys.stderr)
        return 1
    if not config_path.exists():
        print(f"Config not found: {config_path}", file=sys.stderr)
        return 1

    cfg = load_config(config_path)
    strength = args.strength or cfg.get("enhancement_strength", "enhanced")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        enhance_one(
            input_path=input_path,
            output_path=output_path,
            cfg=cfg,
            strength=strength,
            cuda=bool(args.cuda),
            work_dir=work_dir,
            backend=args.backend,
        )
    except subprocess.CalledProcessError as exc:
        print(f"Command failed with exit code {exc.returncode}: {' '.join(exc.cmd)}", file=sys.stderr)
        return exc.returncode
    except Exception as exc:
        print(f"Enhancement failed: {exc}", file=sys.stderr)
        return 1

    print(f"Enhanced audio written to: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
