#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Earbud Loudness Comparator

- Loads two media files (audio or video), extracts mono audio, trims start/end,
  aligns durations, computes frame RMS (vectorized), and reports average
  loudness difference (percent and dB).
- Optionally trims and saves corresponding video segments via FFmpeg
  (stream-copy by default or re-encode if requested).
- Saves an RMS plot to PNG for headless environments.

Dependencies: pydub, numpy, matplotlib
Requires: ffmpeg on PATH for both pydub decode and optional video trimming.

#Example Run Call: 

python .\audio_compare.py --right "YOUR_PATH\Right Static.mp4" --left "YOUR_PATH\Left Static.mp4" --frame-size 1024 --left-start-ms 1000 --right-start-ms 500 --right-end-ms 2000 --out-dir .\outputs

"""

from __future__ import annotations

import argparse
import logging
import math
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple, Dict, Optional

import numpy as np
import matplotlib
matplotlib.use("Agg")  # headless-safe default
import matplotlib.pyplot as plt
from pydub import AudioSegment


@dataclass(frozen=True)
class TrimSpec:
    left_start_ms: int = 0
    left_end_ms:   int = 0
    right_start_ms:int = 0
    right_end_ms:  int = 0


def _require_ffmpeg() -> None:
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg executable not found on PATH.")


def _load_mono_audio(path: Path) -> AudioSegment:
    """Decode with ffmpeg via pydub, convert to mono, preserve sample rate."""
    seg = AudioSegment.from_file(path)
    if seg.channels != 1:
        seg = seg.set_channels(1)
    return seg


def _apply_trim(seg: AudioSegment, start_ms: int, end_ms: int) -> AudioSegment:
    end = len(seg) - max(0, end_ms)
    start = max(0, start_ms)
    end = max(start, end)
    return seg[start:end]


def _normalize_to_float32(seg: AudioSegment) -> Tuple[np.ndarray, int]:
    """
    Convert pydub segment to float32 in [-1, 1], return samples and sample_rate.
    """
    samples = np.array(seg.get_array_of_samples())
    # Scale by sample width. pydub uses signed integers.
    max_abs = float((1 << (8 * seg.sample_width - 1)) - 1)
    x = samples.astype(np.float32) / max_abs if max_abs > 0 else samples.astype(np.float32)
    return x, seg.frame_rate


def _match_lengths(a: AudioSegment, b: AudioSegment) -> Tuple[AudioSegment, AudioSegment]:
    L = min(len(a), len(b))
    return a[:L], b[:L]


def compute_rms_vectorized(x: np.ndarray, frame_size: int) -> np.ndarray:
    """
    Vectorized frame RMS:
      - Zero-pad to multiple of frame_size
      - Reshape to (n_frames, frame_size)
      - RMS = sqrt(mean(x^2, axis=1))
    """
    if frame_size <= 0:
        raise ValueError("frame_size must be positive.")
    if x.size == 0:
        return np.zeros(0, dtype=np.float32)

    n = x.size
    pad = (-n) % frame_size
    if pad:
        x = np.pad(x, (0, pad), mode="constant")
    X = x.reshape(-1, frame_size)
    rms = np.sqrt(np.mean(X * X, axis=1, dtype=np.float64)).astype(np.float32)
    return rms


def loudness_stats(rms_right: np.ndarray, rms_left: np.ndarray) -> Dict[str, float]:
    mR = float(np.mean(rms_right)) if rms_right.size else 0.0
    mL = float(np.mean(rms_left)) if rms_left.size else 0.0
    if mL > 0.0 and mR > 0.0:
        pct = 100.0 * (mR - mL) / mL
        db  = 20.0 * math.log10(mR / mL)
    elif mL == 0.0 and mR > 0.0:
        pct, db = float("inf"), float("inf")
    elif mR == 0.0 and mL > 0.0:
        pct, db = float("-inf"), float("-inf")
    else:
        pct, db = 0.0, 0.0
    return {"avg_right": mR, "avg_left": mL, "percent_diff": pct, "db_diff": db}


def _ffmpeg_trim(input_path: Path, start_s: float, end_s: float, out_path: Path, reencode: bool=False) -> None:
    """
    Trim media [start_s, end_s] using ffmpeg.
    - stream-copy by default for speed (keyframe cut points)
    - reencode=True for accurate sample-precision at cost of time
    """
    _require_ffmpeg()
    if end_s <= start_s:
        raise ValueError("end_s must be greater than start_s.")

    cmd = ["ffmpeg", "-y", "-ss", f"{start_s:.6f}", "-to", f"{end_s:.6f}", "-i", str(input_path)]
    if reencode:
        cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-c:a", "aac", "-movflags", "+faststart"]
    else:
        cmd += ["-c", "copy"]
    cmd += [str(out_path)]

    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def _save_plot(time_axis: np.ndarray, r_right: np.ndarray, r_left: np.ndarray, out_png: Path) -> None:
    plt.figure(figsize=(12, 5), dpi=120)
    plt.plot(time_axis, r_right, label="Right Earbud", alpha=0.85)
    plt.plot(time_axis, r_left,  label="Left Earbud",  alpha=0.85)
    plt.xlabel("Time (s)")
    plt.ylabel("RMS amplitude")
    plt.title("Earbud Loudness Comparison")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png)
    plt.close()


def analyze(
    right_path: Path,
    left_path: Path,
    frame_size: int,
    trims: TrimSpec,
    out_dir: Path,
    plot_name: str = "rms_comparison.png",
    trim_video: bool = True,
    reencode: bool = False,
) -> Dict[str, object]:
    """
    Core pipeline. Returns dict with metrics and output paths.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load and trim audio
    ar = _load_mono_audio(right_path)
    al = _load_mono_audio(left_path)
    ar_t = _apply_trim(ar, trims.right_start_ms, trims.right_end_ms)
    al_t = _apply_trim(al, trims.left_start_ms,  trims.left_end_ms)

    # Align durations
    ar_t, al_t = _match_lengths(ar_t, al_t)

    # Determine absolute trim times for video
    start_right_s = trims.right_start_ms / 1000.0
    end_right_s   = start_right_s + (len(ar_t) / 1000.0)
    start_left_s  = trims.left_start_ms  / 1000.0
    end_left_s    = start_left_s  + (len(al_t) / 1000.0)

    # Optional FFmpeg trim
    trimmed_right = out_dir / "Right_Trimmed.mp4"
    trimmed_left  = out_dir / "Left_Trimmed.mp4"
    if trim_video:
        try:
            _ffmpeg_trim(right_path, start_right_s, end_right_s, trimmed_right, reencode=reencode)
            _ffmpeg_trim(left_path,  start_left_s,  end_left_s,  trimmed_left,  reencode=reencode)
        except Exception as e:
            logging.warning("FFmpeg trim failed: %s", e)

    # To float32
    xr, sr = _normalize_to_float32(ar_t)
    xl, sl = _normalize_to_float32(al_t)
    sr_eff = min(sr, sl)

    # RMS frames
    rms_r = compute_rms_vectorized(xr, frame_size)
    rms_l = compute_rms_vectorized(xl, frame_size)

    # Equalize lengths
    m = min(rms_r.size, rms_l.size)
    rms_r, rms_l = rms_r[:m], rms_l[:m]

    # Metrics
    stats = loudness_stats(rms_r, rms_l)

    # Time axis per frame
    hop_s = frame_size / float(sr_eff) if sr_eff else 0.0
    t = np.arange(m) * hop_s

    # Plot
    plot_path = out_dir / plot_name
    _save_plot(t, rms_r, rms_l, plot_path)

    return {
        "trimmed_right": trimmed_right if trimmed_right.exists() else None,
        "trimmed_left":  trimmed_left  if trimmed_left.exists()  else None,
        "plot": str(plot_path),
        "frame_size": frame_size,
        "sample_rate": sr_eff,
        "stats": stats,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Compare right vs left earbud loudness using RMS frames and optionally trim videos."
    )
    p.add_argument("--right", required=True, type=Path, help="Path to right earbud media (mp4/mp3/wav/...)")
    p.add_argument("--left",  required=True, type=Path, help="Path to left earbud media (mp4/mp3/wav/...)")
    p.add_argument("--frame-size", type=int, default=1024, help="RMS frame size in samples")
    p.add_argument("--left-start-ms",  type=int, default=0, help="Left trim start in ms")
    p.add_argument("--left-end-ms",    type=int, default=0, help="Left trim end in ms")
    p.add_argument("--right-start-ms", type=int, default=0, help="Right trim start in ms")
    p.add_argument("--right-end-ms",   type=int, default=0, help="Right trim end in ms")
    p.add_argument("--out-dir", type=Path, default=Path("outputs"), help="Output directory")
    p.add_argument("--no-video-trim", action="store_true", help="Disable FFmpeg video trimming")
    p.add_argument("--reencode", action="store_true", help="Re-encode instead of stream-copy for precise cuts")
    p.add_argument("--plot-name", default="rms_comparison.png", help="Output PNG plot filename")
    p.add_argument("--log", default="INFO", help="Logging level (DEBUG, INFO, WARNING, ERROR)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=args.log.upper(), format="%(levelname)s: %(message)s")

    if not args.right.exists() or not args.left.exists():
        raise FileNotFoundError("Input paths do not exist.")

    trims = TrimSpec(
        left_start_ms=args.left_start_ms,
        left_end_ms=args.left_end_ms,
        right_start_ms=args.right_start_ms,
        right_end_ms=args.right_end_ms,
    )

    result = analyze(
        right_path=args.right,
        left_path=args.left,
        frame_size=args.frame_size,
        trims=trims,
        out_dir=args.out_dir,
        plot_name=args.plot_name,
        trim_video=not args.no_video_trim,
        reencode=args.reencode,
    )

    stats = result["stats"]  # type: ignore
    print(f"Average RMS — Right: {stats['avg_right']:.6f}  Left: {stats['avg_left']:.6f}")
    pct = stats["percent_diff"]
    db  = stats["db_diff"]
    if math.isfinite(pct):
        louder_side = "RIGHT" if pct >= 0 else "LEFT"
        print(f"{louder_side} is {abs(pct):.2f}% louder ({db:+.2f} dB).")
    else:
        print("One channel is silent. Percent/dB difference is infinite.")

    if result.get("trimmed_right"):
        print(f"Trimmed right video: {result['trimmed_right']}")
    if result.get("trimmed_left"):
        print(f"Trimmed left video:  {result['trimmed_left']}")
    print(f"RMS plot: {result['plot']}")


if __name__ == "__main__":
    main()
