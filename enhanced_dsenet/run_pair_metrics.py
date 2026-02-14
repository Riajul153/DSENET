#!/usr/bin/env python3
"""
Compute metrics for a single (clean, noisy/enhanced) audio pair.

Outputs:
  - SI-SDR (dB)
  - STOI
  - PESQ (nb/wb depending on sample rate)
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute metrics on a single audio pair")

    parser.add_argument("--clean", type=str, required=True, help="Path to reference clean audio (wav/flac)")
    parser.add_argument("--noisy", type=str, required=True, help="Path to degraded audio (noisy/enhanced)")

    parser.add_argument(
        "--clean_channel",
        type=int,
        default=0,
        help="Channel index to use from clean audio if multi-channel (default: 0)",
    )
    parser.add_argument(
        "--noisy_channel",
        type=int,
        default=0,
        help="Channel index to use from noisy audio if multi-channel (default: 0)",
    )

    parser.add_argument(
        "--resample_to",
        type=int,
        default=None,
        help="If sample rates differ, resample both signals to this rate. Default: resample to clean SR.",
    )
    parser.add_argument(
        "--no_resample",
        action="store_true",
        help="Error if sample rates differ instead of resampling.",
    )

    return parser.parse_args()


def _resample(waveform_1d, orig_sr: int, target_sr: int):
    if orig_sr == target_sr:
        return waveform_1d
    import torch

    x = torch.as_tensor(waveform_1d, dtype=torch.float32).unsqueeze(0)  # [1, T]
    try:
        import torchaudio.functional as F

        y = F.resample(x, int(orig_sr), int(target_sr))
        return y.squeeze(0).cpu().numpy()
    except Exception:
        try:
            import numpy as np
            from scipy.signal import resample_poly
        except Exception as e:  # pragma: no cover
            raise RuntimeError(
                "Resampling required but unavailable. Install `torchaudio` or `scipy`, "
                "or pass --no_resample and provide matching sample rates."
            ) from e

        g = math.gcd(int(orig_sr), int(target_sr))
        up = int(target_sr) // g
        down = int(orig_sr) // g
        y = resample_poly(x.squeeze(0).cpu().numpy(), up, down, axis=-1).astype("float32", copy=False)
        return y


def _read_channel(path: Path, channel: int):
    import soundfile as sf

    audio_tc, sr = sf.read(str(path), dtype="float32", always_2d=True)  # [T, C]
    if audio_tc.size == 0:
        raise ValueError(f"Empty audio file: {path}")
    if channel < 0 or channel >= audio_tc.shape[1]:
        raise ValueError(f"Channel {channel} out of range for {path} (channels={audio_tc.shape[1]})")
    return audio_tc[:, channel], int(sr)


def main() -> int:
    args = _parse_args()

    clean_path = Path(args.clean).expanduser().resolve()
    noisy_path = Path(args.noisy).expanduser().resolve()
    if not clean_path.exists():
        raise FileNotFoundError(f"Clean file not found: {clean_path}")
    if not noisy_path.exists():
        raise FileNotFoundError(f"Noisy file not found: {noisy_path}")

    clean, sr_clean = _read_channel(clean_path, int(args.clean_channel))
    noisy, sr_noisy = _read_channel(noisy_path, int(args.noisy_channel))

    if sr_clean != sr_noisy:
        if args.no_resample:
            raise ValueError(f"Sample rates differ: clean={sr_clean}, noisy={sr_noisy}.")
        target_sr = int(args.resample_to) if args.resample_to is not None else int(sr_clean)
        clean = _resample(clean, sr_clean, target_sr)
        noisy = _resample(noisy, sr_noisy, target_sr)
        sr = target_sr
    else:
        sr = sr_clean

    # Align length
    T = min(clean.shape[0], noisy.shape[0])
    clean = clean[:T]
    noisy = noisy[:T]

    import torch
    from torchmetrics.functional.audio import scale_invariant_signal_distortion_ratio as si_sdr

    from models.utils.metrics import compute_pesq, compute_stoi

    clean_t = torch.from_numpy(clean).unsqueeze(0)
    noisy_t = torch.from_numpy(noisy).unsqueeze(0)

    si_sdr_val = float(si_sdr(noisy_t, clean_t).item())

    try:
        stoi_val = float(compute_stoi(noisy_t, clean_t, sample_rate=sr).mean().item())
    except Exception as e:
        print(f"[WARN] STOI failed: {e}")
        stoi_val = float("nan")

    try:
        pesq_val = float(compute_pesq(noisy_t, clean_t, sample_rate=sr).mean().item())
    except Exception as e:
        print(f"[WARN] PESQ failed: {e}")
        pesq_val = float("nan")

    print("Pair metrics:")
    print(f"  clean: {clean_path}")
    print(f"  noisy: {noisy_path}")
    print(f"  sample_rate: {sr}")
    print(f"  length_samples: {T}")
    print(f"  SI-SDR (dB): {si_sdr_val:.4f}")
    print(f"  STOI: {stoi_val:.6f}")
    print(f"  PESQ: {pesq_val:.6f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

