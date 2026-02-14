#!/usr/bin/env python3
"""
Run Enhanced DSENet inference on a single noisy/mic audio file and write the enhanced output.

The model expects multi-channel microphone audio shaped [C, T] (or [T, C] on disk),
plus a DOA (degrees) and optional beam width. By default we use the project's fixed
target DOA of 90° and width 0.0.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path


def _parse_channels(s: str) -> list[int]:
    parts = [p.strip() for p in s.split(",") if p.strip()]
    if not parts:
        raise ValueError("Empty --channels value")
    return [int(p) for p in parts]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Enhanced DSENet single-file inference")

    parser.add_argument("--ckpt", type=str, required=True, help="Path to a Lightning .ckpt checkpoint")
    parser.add_argument("--input", type=str, required=True, help="Path to noisy/mic audio (wav/flac)")
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output path (default: <input_stem>_enhanced.wav next to input)",
    )

    parser.add_argument("--doa", type=float, default=90.0, help="Target DOA in degrees (default: 90)")
    parser.add_argument("--width", type=float, default=0.0, help="Beam width (default: 0.0)")

    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Device to run on (default: auto)",
    )
    parser.add_argument(
        "--amp",
        action="store_true",
        help="Enable CUDA autocast AMP (can trigger ComplexHalf warnings). Default: off.",
    )

    parser.add_argument(
        "--model_sample_rate",
        type=int,
        default=None,
        help="Override the model sample rate. Default: use the value stored in the checkpoint (if present), "
        "otherwise use the input file sample rate.",
    )
    parser.add_argument(
        "--no_resample",
        action="store_true",
        help="Do not resample even if input sample rate differs from model_sample_rate.",
    )
    parser.add_argument(
        "--channels",
        type=str,
        default=None,
        help="Comma-separated channel indices to select from the input (e.g. 0,1,2). "
        "If omitted and input has more channels than the checkpoint expects, the first N are used.",
    )

    parser.add_argument(
        "--subtype",
        type=str,
        default="FLOAT",
        help="SoundFile output subtype (default: FLOAT). Use PCM_16 only if you need 16-bit export.",
    )
    parser.add_argument(
        "--peak_norm",
        action="store_true",
        help="If the model output peak exceeds 1.0, scale it down to prevent clipping on write.",
    )

    return parser.parse_args()


def _resample_audio(audio_ch_t, orig_sr: int, target_sr: int):
    if orig_sr == target_sr:
        return audio_ch_t
    try:
        import torchaudio.functional as F

        return F.resample(audio_ch_t, orig_sr, target_sr)
    except Exception:
        try:
            import numpy as np
            from scipy.signal import resample_poly
        except Exception as e:  # pragma: no cover
            raise RuntimeError(
                "Resampling required but unavailable. Install `torchaudio` or `scipy`, "
                "or pass --no_resample and ensure sample rates match."
            ) from e

        g = math.gcd(int(orig_sr), int(target_sr))
        up = int(target_sr) // g
        down = int(orig_sr) // g
        x = audio_ch_t.detach().cpu().numpy()
        y = resample_poly(x, up, down, axis=-1).astype(np.float32, copy=False)
        import torch

        return torch.from_numpy(y)


def main() -> int:
    args = _parse_args()

    ckpt_path = Path(args.ckpt).expanduser().resolve()
    input_path = Path(args.input).expanduser().resolve()

    if args.output is None:
        output_path = input_path.with_name(f"{input_path.stem}_enhanced.wav")
    else:
        output_path = Path(args.output).expanduser().resolve()

    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    if not input_path.exists():
        raise FileNotFoundError(f"Input audio not found: {input_path}")

    # Match `run_training.py` import behavior: add this folder to sys.path
    sys.path.insert(0, str(Path(__file__).parent))

    import numpy as np
    import soundfile as sf
    import torch

    from trainer import EnhancedTSEModule

    torch.set_float32_matmul_precision("medium")

    model = EnhancedTSEModule.load_from_checkpoint(str(ckpt_path), map_location="cpu")
    model.eval()

    required_mics = None
    try:
        dim_input = int(getattr(getattr(model, "hparams", object()), "dim_input"))
        required_mics = dim_input // 2
    except Exception:
        required_mics = None

    audio_tc, input_sr = sf.read(str(input_path), dtype="float32", always_2d=True)  # [T, C]
    if audio_tc.size == 0:
        raise ValueError(f"Empty audio file: {input_path}")

    audio_ch_t = torch.from_numpy(np.ascontiguousarray(audio_tc.T))  # [C, T]

    if args.channels is not None:
        idx = _parse_channels(args.channels)
        audio_ch_t = audio_ch_t[idx, :]

    if required_mics is not None:
        if audio_ch_t.shape[0] < required_mics:
            raise ValueError(
                f"Input has {audio_ch_t.shape[0]} channel(s) but checkpoint expects {required_mics}. "
                f"Provide a matching mic recording or use --channels to select the right channels."
            )
        if audio_ch_t.shape[0] > required_mics:
            audio_ch_t = audio_ch_t[:required_mics, :]

    model_sr = args.model_sample_rate
    if model_sr is None:
        model_sr = getattr(getattr(model, "hparams", object()), "sample_rate", None)
    if model_sr is None:
        model_sr = int(input_sr)
    model_sr = int(model_sr)

    if int(input_sr) != model_sr:
        if args.no_resample:
            raise ValueError(
                f"Input sample rate is {input_sr} Hz but model_sample_rate is {model_sr} Hz. "
                "Either resample the file or omit --no_resample."
            )
        audio_ch_t = _resample_audio(audio_ch_t, int(input_sr), model_sr)

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    model = model.to(device)
    mic = audio_ch_t.unsqueeze(0).to(device=device, dtype=torch.float32)  # [1, C, T]
    doa = torch.tensor([[float(args.doa)]], device=device, dtype=torch.float32)
    width = torch.tensor([[float(args.width)]], device=device, dtype=torch.float32)

    use_amp = bool(args.amp and device == "cuda")
    autocast_ctx = torch.autocast(device_type="cuda", dtype=torch.float16) if use_amp else torch.no_grad()

    with torch.inference_mode():
        if use_amp:
            with autocast_ctx:
                enhanced, _ = model(mic, doa, width)
        else:
            enhanced, _ = model(mic, doa, width)

    enhanced_1d = enhanced[0, 0].detach().float().cpu().numpy()

    peak = float(np.max(np.abs(enhanced_1d)))
    if peak > 1.0:
        if args.peak_norm:
            enhanced_1d = enhanced_1d / peak
            peak = 1.0
        else:
            print(f"[WARN] Output peak is {peak:.4f} (> 1.0). Writing {args.subtype} may clip/distort.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output_path), enhanced_1d, model_sr, subtype=args.subtype)

    print(f"Wrote: {output_path}")
    print(f"  input:  {input_path} (sr={input_sr}, ch={audio_tc.shape[1]})")
    print(f"  output: sr={model_sr}, doa={args.doa}, width={args.width}, device={device}")
    print(f"  output_peak: {peak:.4f}, subtype: {args.subtype}")
    if required_mics is not None:
        print(f"  checkpoint expects mic channels: {required_mics}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
