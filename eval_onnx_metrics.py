#!/usr/bin/env python3
"""
Evaluate ONNX DSENet on a paired Clean/Noisy test set.

Metrics per file:
  - OSINR
  - SI-SDR
  - PESQ
  - STOI

Outputs:
  - metrics_progress.csv (per-file metrics)
  - metrics_averages.txt (human-readable summary)
  - metrics_means.csv (single-row machine-readable means)
"""

from __future__ import annotations

import argparse
import csv
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import onnxruntime as ort
import soundfile as sf
from scipy.signal import get_window, istft, resample_poly, stft
from tqdm import tqdm

try:
    from pesq import pesq as pesq_fn  # type: ignore
except Exception:
    pesq_fn = None

try:
    from pystoi import stoi as stoi_fn  # type: ignore
except Exception:
    stoi_fn = None


def reflect_pad_1d(x: np.ndarray, pad: int) -> np.ndarray:
    if pad <= 0:
        return x
    n = x.shape[0]
    if n < 2:
        raise ValueError("Reflect padding requires at least 2 samples.")
    if pad > (n - 1):
        raise ValueError(f"Reflect padding {pad} exceeds signal length-1 ({n-1}).")
    left = x[pad:0:-1, :]
    right = x[n - 2 : n - pad - 2 : -1, :]
    return np.concatenate([left, x, right], axis=0)


def si_sdr(reference: np.ndarray, estimation: np.ndarray, eps: float = 1e-8) -> float:
    ref = reference.astype(np.float64, copy=False)
    est = estimation.astype(np.float64, copy=False)
    ref = ref - np.mean(ref)
    est = est - np.mean(est)
    ref_energy = float(np.dot(ref, ref) + eps)
    scale = float(np.dot(est, ref) / ref_energy)
    s_target = scale * ref
    e_noise = est - s_target
    num = float(np.dot(s_target, s_target) + eps)
    den = float(np.dot(e_noise, e_noise) + eps)
    return 10.0 * math.log10(num / den)


def osinr(reference: np.ndarray, estimation: np.ndarray, eps: float = 1e-8) -> float:
    ref = reference.astype(np.float64, copy=False)
    est = estimation.astype(np.float64, copy=False)
    scale = float(np.dot(est, ref) / (np.dot(ref, ref) + eps))
    target = scale * ref
    error = est - target
    p_target = float(np.mean(target**2))
    p_error = float(np.mean(error**2) + eps)
    return 10.0 * math.log10(p_target / p_error)


def compute_pesq(reference: np.ndarray, estimation: np.ndarray, sr: int) -> float:
    if pesq_fn is None:
        return float("nan")
    if sr not in (8000, 16000):
        return float("nan")
    mode = "wb" if sr == 16000 else "nb"
    ref = np.clip(reference.astype(np.float32, copy=False), -1.0, 1.0)
    est = np.clip(estimation.astype(np.float32, copy=False), -1.0, 1.0)
    n = min(ref.shape[0], est.shape[0])
    ref = ref[:n]
    est = est[:n]

    # PESQ can fail on very short clips; pad to a safer minimum duration.
    min_len = int(0.3 * sr)
    if n < min_len:
        pad = min_len - n
        ref = np.pad(ref, (0, pad))
        est = np.pad(est, (0, pad))

    try:
        return float(pesq_fn(sr, ref, est, mode))
    except Exception:
        # Retry with longer padding for edge cases.
        retry_len = int(0.5 * sr)
        if ref.shape[0] < retry_len:
            pad = retry_len - ref.shape[0]
            ref = np.pad(ref, (0, pad))
            est = np.pad(est, (0, pad))
        try:
            return float(pesq_fn(sr, ref, est, mode))
        except Exception:
            return float("nan")


def compute_stoi(reference: np.ndarray, estimation: np.ndarray, sr: int) -> float:
    if stoi_fn is None:
        return float("nan")
    try:
        ref = reference.astype(np.float32, copy=False)
        est = estimation.astype(np.float32, copy=False)
        return float(stoi_fn(ref, est, sr, extended=False))
    except Exception:
        return float("nan")


def resample_1d(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return x.astype(np.float32, copy=False)
    g = math.gcd(int(sr_in), int(sr_out))
    up = int(sr_out) // g
    down = int(sr_in) // g
    y = resample_poly(x, up=up, down=down, axis=-1)
    return y.astype(np.float32, copy=False)


def align_pair(a: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    n = min(a.shape[0], b.shape[0])
    return a[:n], b[:n]


def read_audio(path: Path) -> Tuple[np.ndarray, int]:
    wav_tc, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if wav_tc.size == 0:
        raise ValueError(f"Empty audio file: {path}")
    return wav_tc, int(sr)


def enforce_channels(wav_tc: np.ndarray, n_channels: int) -> np.ndarray:
    c = wav_tc.shape[1]
    if c < n_channels:
        rep = np.repeat(wav_tc[:, c - 1 : c], n_channels - c, axis=1)
        wav_tc = np.concatenate([wav_tc, rep], axis=1)
    elif c > n_channels:
        wav_tc = wav_tc[:, :n_channels]
    return wav_tc


def _shape_dim_to_int(v: object) -> Optional[int]:
    if isinstance(v, int) and v > 0:
        return v
    return None


@dataclass
class OnnxModelInfo:
    x_name: str
    doa_name: Optional[str]
    width_name: Optional[str]
    output_name: str
    f_bins: int
    t_chunk: int
    feat_channels: int
    n_mics: int
    providers: List[str]


def create_session(model_path: Path, prefer_cuda: bool, chunk_frames: int) -> Tuple[ort.InferenceSession, OnnxModelInfo]:
    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    sess_opts.intra_op_num_threads = max(1, min(16, os.cpu_count() or 8))
    sess_opts.inter_op_num_threads = 1

    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if prefer_cuda else ["CPUExecutionProvider"]
    sess = ort.InferenceSession(str(model_path), sess_options=sess_opts, providers=providers)

    inputs = list(sess.get_inputs())
    if not inputs:
        raise RuntimeError("ONNX model has no inputs.")

    x_input = None
    for i in inputs:
        if len(i.shape) == 4:
            x_input = i
            break
    if x_input is None:
        raise ValueError("Could not find 4D feature input [B,F,T,2C] in ONNX model.")

    x_shape = x_input.shape
    f_bins = _shape_dim_to_int(x_shape[1])
    feat_channels = _shape_dim_to_int(x_shape[3])
    t_from_model = _shape_dim_to_int(x_shape[2])
    t_chunk = int(t_from_model) if t_from_model is not None else int(chunk_frames)

    if f_bins is None:
        raise ValueError(f"Model frequency dimension must be static, got shape {x_shape}")
    if feat_channels is None or feat_channels % 2 != 0:
        raise ValueError(f"Expected feature channels=2*C and static, got shape {x_shape}")

    other_inputs = [i for i in inputs if i.name != x_input.name]
    doa_name: Optional[str] = None
    width_name: Optional[str] = None

    for i in other_inputs:
        n = i.name.lower()
        if "doa" in n:
            doa_name = i.name
        elif "width" in n:
            width_name = i.name

    unresolved = [i for i in other_inputs if i.name not in {doa_name, width_name}]
    if unresolved:
        rank2 = [i for i in unresolved if len(i.shape) == 2]
        for i in rank2:
            if doa_name is None:
                doa_name = i.name
            elif width_name is None:
                width_name = i.name

    output_name = sess.get_outputs()[0].name
    model = OnnxModelInfo(
        x_name=x_input.name,
        doa_name=doa_name,
        width_name=width_name,
        output_name=output_name,
        f_bins=int(f_bins),
        t_chunk=int(t_chunk),
        feat_channels=int(feat_channels),
        n_mics=int(feat_channels // 2),
        providers=sess.get_providers(),
    )
    return sess, model


def run_onnx_enhancement(
    sess: ort.InferenceSession,
    model: OnnxModelInfo,
    noisy_path: Path,
    fs: int,
    stft_len: int,
    stft_shift: int,
    padding_mode: str,
    doa_deg: float,
    width_deg: float,
) -> np.ndarray:
    wav_tc, sr = read_audio(noisy_path)
    if sr != fs:
        wav_tc = np.stack([resample_1d(wav_tc[:, c], sr, fs) for c in range(wav_tc.shape[1])], axis=1)

    wav_tc = enforce_channels(wav_tc, model.n_mics).astype(np.float32, copy=False)
    t_orig = wav_tc.shape[0]

    pad = stft_len // 2
    if padding_mode.lower() == "reflect":
        wav_pad = reflect_pad_1d(wav_tc, pad)
    else:
        z = np.zeros((pad, wav_tc.shape[1]), dtype=np.float32)
        wav_pad = np.concatenate([z, wav_tc, z], axis=0)

    win = np.sqrt(get_window("hann", stft_len, fftbins=True)).astype(np.float32)
    ch_specs: List[np.ndarray] = []
    for c in range(model.n_mics):
        _, _, zxx = stft(
            wav_pad[:, c],
            fs=fs,
            window=win,
            nperseg=stft_len,
            noverlap=stft_len - stft_shift,
            nfft=stft_len,
            boundary=None,
            padded=False,
            return_onesided=True,
        )
        ch_specs.append(zxx)

    stft_data = np.stack(ch_specs, axis=2)  # [F, T, C]
    f_bins, t_frames, _ = stft_data.shape
    if f_bins != model.f_bins:
        raise ValueError(f"Model expects F={model.f_bins}, but STFT produced F={f_bins}.")

    y_full = np.zeros((f_bins, t_frames), dtype=np.complex64)
    n_chunks = int(math.ceil(t_frames / model.t_chunk))

    for ch_idx in range(n_chunks):
        t0 = ch_idx * model.t_chunk
        t1 = min((ch_idx + 1) * model.t_chunk, t_frames)
        sl = stft_data[:, t0:t1, :]
        t_len = sl.shape[1]

        if t_len < model.t_chunk:
            pad_len = model.t_chunk - t_len
            sl = np.concatenate([sl, np.zeros((f_bins, pad_len, model.n_mics), dtype=np.complex64)], axis=1)

        xr = sl[:, :, 0]
        xrmm = np.mean(np.abs(xr), axis=0, keepdims=True) + 1e-6
        sl = sl / xrmm[:, :, None]

        s_real = np.real(sl).transpose(2, 0, 1)[None, ...]
        s_imag = np.imag(sl).transpose(2, 0, 1)[None, ...]
        inp = np.concatenate([s_real, s_imag], axis=1)
        inp = inp.transpose(0, 2, 3, 1).astype(np.float32)

        feed: Dict[str, np.ndarray] = {model.x_name: inp}
        if model.doa_name is not None:
            feed[model.doa_name] = np.array([[float(doa_deg)]], dtype=np.float32)
        if model.width_name is not None:
            feed[model.width_name] = np.array([[float(width_deg)]], dtype=np.float32)

        y_out = sess.run([model.output_name], feed)[0]
        y = np.squeeze(y_out, axis=0)
        y_complex = y[:, :, 0] + 1j * y[:, :, 1]
        y_complex = y_complex * xrmm
        y_complex = y_complex[:, :t_len]
        y_full[:, t0:t1] = y_complex.astype(np.complex64, copy=False)

    _, est = istft(
        y_full,
        fs=fs,
        window=win,
        nperseg=stft_len,
        noverlap=stft_len - stft_shift,
        nfft=stft_len,
        input_onesided=True,
        boundary=None,
    )
    est = np.real(est).astype(np.float32, copy=False)

    target_len = t_orig + 2 * pad
    if est.shape[0] < target_len:
        est = np.pad(est, (0, target_len - est.shape[0]))
    est = est[:target_len]
    est = est[pad : pad + t_orig]
    return est.astype(np.float32, copy=False)


def collect_pairs(clean_dir: Path, noisy_dir: Path) -> List[Tuple[Path, Path]]:
    exts = {".wav", ".flac", ".ogg"}
    clean_map: Dict[str, Path] = {}
    for p in clean_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in exts:
            clean_map[p.name] = p

    pairs: List[Tuple[Path, Path]] = []
    for p in noisy_dir.rglob("*"):
        if not (p.is_file() and p.suffix.lower() in exts):
            continue
        c = clean_map.get(p.name)
        if c is not None:
            pairs.append((c, p))

    pairs.sort(key=lambda x: x[1].name)
    return pairs


CSV_HEADER = ["file", "si_sdr", "osinr", "pesq", "stoi", "status", "error"]


def ensure_metrics_csv(path: Path) -> None:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(CSV_HEADER)
        return

    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader, [])
    if header != CSV_HEADER:
        raise ValueError(
            f"Existing CSV header mismatch at {path}.\n"
            f"Expected: {CSV_HEADER}\n"
            f"Found:    {header}\n"
            "Use a new --output_dir or remove the old CSV."
        )


def append_metrics_row(path: Path, row: Sequence[object]) -> None:
    with path.open("a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(row)


def load_done_set(path: Path) -> set[str]:
    done: set[str] = set()
    if not path.exists():
        return done
    with path.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            status = (row.get("status") or "").strip().upper()
            name = (row.get("file") or "").strip()
            if name and status in {"OK"}:
                done.add(name)
    return done


def parse_float(v: str) -> float:
    try:
        return float(v)
    except Exception:
        return float("nan")


def _nan_stats(arr: np.ndarray) -> Tuple[int, float, float]:
    valid = arr[np.isfinite(arr)]
    if valid.size == 0:
        return 0, float("nan"), float("nan")
    return int(valid.size), float(np.mean(valid)), float(np.std(valid))


def summarize_metrics(csv_path: Path, txt_path: Path, mean_csv_path: Path) -> None:
    rows: List[dict] = []
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if (row.get("status") or "").strip().upper() == "OK":
                rows.append(row)

    si = np.array([parse_float(r.get("si_sdr", "nan")) for r in rows], dtype=np.float64)
    osn = np.array([parse_float(r.get("osinr", "nan")) for r in rows], dtype=np.float64)
    pe = np.array([parse_float(r.get("pesq", "nan")) for r in rows], dtype=np.float64)
    st = np.array([parse_float(r.get("stoi", "nan")) for r in rows], dtype=np.float64)

    si_n, si_mean, si_std = _nan_stats(si)
    osn_n, osn_mean, osn_std = _nan_stats(osn)
    pe_n, pe_mean, pe_std = _nan_stats(pe)
    st_n, st_mean, st_std = _nan_stats(st)

    lines = [
        "ONNX Evaluation Summary",
        f"Rows considered (status=OK): {len(rows)}",
        "",
        f"SI_SDR  count={si_n} mean={si_mean:.6f} std={si_std:.6f}" if si_n else "SI_SDR  count=0 mean=NaN std=NaN",
        f"OSINR   count={osn_n} mean={osn_mean:.6f} std={osn_std:.6f}" if osn_n else "OSINR   count=0 mean=NaN std=NaN",
        f"PESQ    count={pe_n} mean={pe_mean:.6f} std={pe_std:.6f}" if pe_n else "PESQ    count=0 mean=NaN std=NaN",
        f"STOI    count={st_n} mean={st_mean:.6f} std={st_std:.6f}" if st_n else "STOI    count=0 mean=NaN std=NaN",
    ]
    txt_path.parent.mkdir(parents=True, exist_ok=True)
    txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    mean_csv_path.parent.mkdir(parents=True, exist_ok=True)
    with mean_csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "rows_ok",
                "si_sdr_mean",
                "osinr_mean",
                "pesq_mean",
                "stoi_mean",
                "si_sdr_count",
                "osinr_count",
                "pesq_count",
                "stoi_count",
            ]
        )
        w.writerow(
            [
                len(rows),
                f"{si_mean:.6f}" if np.isfinite(si_mean) else "NaN",
                f"{osn_mean:.6f}" if np.isfinite(osn_mean) else "NaN",
                f"{pe_mean:.6f}" if np.isfinite(pe_mean) else "NaN",
                f"{st_mean:.6f}" if np.isfinite(st_mean) else "NaN",
                si_n,
                osn_n,
                pe_n,
                st_n,
            ]
        )


def resolve_stft_params(model_f_bins: int, stft_len_arg: int, stft_shift_arg: int) -> Tuple[int, int]:
    """
    Resolve STFT params and enforce compatibility with model frequency bins.
    Model relation: F = n_fft/2 + 1  =>  n_fft = 2*(F-1)
    """
    model_nfft = 2 * (int(model_f_bins) - 1)
    if model_nfft <= 0:
        raise ValueError(f"Invalid model frequency bins: {model_f_bins}")

    stft_len = int(stft_len_arg)
    if stft_len <= 0:
        stft_len = model_nfft

    if stft_len % 2 != 0:
        raise ValueError(f"stft_len must be even, got {stft_len}")

    produced_f = stft_len // 2 + 1
    if produced_f != int(model_f_bins):
        print(
            f"Requested stft_len={stft_len} gives F={produced_f}, "
            f"but model requires F={model_f_bins}. Overriding stft_len -> {model_nfft}."
        )
        stft_len = model_nfft

    stft_shift = int(stft_shift_arg)
    if stft_shift <= 0:
        stft_shift = stft_len // 2
    if stft_shift >= stft_len:
        raise ValueError(f"stft_shift ({stft_shift}) must be < stft_len ({stft_len})")

    return stft_len, stft_shift


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate ONNX DSENet on a paired test set.")
    p.add_argument("--onnx_model", type=str, required=True, help="Path to DSENET ONNX model")
    p.add_argument("--test_dir", type=str, default=r"Dataset/Audio_Dataset/Test")
    p.add_argument("--output_dir", type=str, default=r"onnx_eval_outputs")
    p.add_argument("--sample_rate", type=int, default=16000)
    p.add_argument("--stft_len", type=int, default=0, help="FFT size. 0 = auto from ONNX model F bins.")
    p.add_argument("--stft_shift", type=int, default=0, help="Hop size. 0 = stft_len/2.")
    p.add_argument("--padding_mode", type=str, default="reflect", choices=["reflect", "zero"])
    p.add_argument("--chunk_frames", type=int, default=200, help="Chunk size used when ONNX time dimension is dynamic.")
    p.add_argument("--doa_deg", type=float, default=90.0, help="DOA passed to model if model has a DOA input.")
    p.add_argument("--width_deg", type=float, default=15.0, help="Width passed to model if model has a width input.")
    p.add_argument("--resume", action="store_true", default=True)
    p.add_argument("--no_resume", dest="resume", action="store_false")
    p.add_argument("--prefer_cuda", action="store_true", default=True)
    p.add_argument("--cpu_only", dest="prefer_cuda", action="store_false")
    p.add_argument("--max_files", type=int, default=0, help="For debugging. 0 means all files.")
    return p.parse_args()


def main() -> int:
    args = parse_args()

    model_path = Path(args.onnx_model).expanduser().resolve()
    test_dir = Path(args.test_dir).expanduser().resolve()
    out_dir = Path(args.output_dir).expanduser().resolve()
    clean_dir = test_dir / "Clean"
    noisy_dir = test_dir / "Noisy"

    if not model_path.exists():
        raise FileNotFoundError(f"ONNX model not found: {model_path}")
    if not clean_dir.exists():
        raise FileNotFoundError(f"Missing Clean dir: {clean_dir}")
    if not noisy_dir.exists():
        raise FileNotFoundError(f"Missing Noisy dir: {noisy_dir}")

    sess, model = create_session(model_path, prefer_cuda=bool(args.prefer_cuda), chunk_frames=int(args.chunk_frames))
    stft_len, stft_shift = resolve_stft_params(model.f_bins, int(args.stft_len), int(args.stft_shift))
    print(f"ONNX providers in use: {model.providers}")
    print(
        "ONNX I/O: "
        f"x='{model.x_name}', doa='{model.doa_name}', width='{model.width_name}', "
        f"F={model.f_bins}, T_chunk={model.t_chunk}, feat={model.feat_channels}, mics={model.n_mics}"
    )
    print(f"STFT config in use: stft_len={stft_len}, stft_shift={stft_shift}")
    if model.doa_name is not None:
        print(f"Using fixed DOA for all files: {float(args.doa_deg):.3f} deg")
    if model.width_name is not None:
        print(f"Using fixed width for all files: {float(args.width_deg):.3f} deg")

    pairs = collect_pairs(clean_dir, noisy_dir)
    if args.max_files and args.max_files > 0:
        pairs = pairs[: int(args.max_files)]
    if not pairs:
        raise RuntimeError("No Clean/Noisy matching file pairs found.")

    metrics_csv = out_dir / "metrics_progress.csv"
    summary_txt = out_dir / "metrics_averages.txt"
    means_csv = out_dir / "metrics_means.csv"
    ensure_metrics_csv(metrics_csv)

    done = load_done_set(metrics_csv) if args.resume else set()
    to_process = [(c, n) for c, n in pairs if n.name not in done]
    print(f"Total pairs: {len(pairs)} | Already done: {len(done)} | Remaining: {len(to_process)}")

    for clean_path, noisy_path in tqdm(to_process, desc="Evaluating", unit="file"):
        try:
            enhanced = run_onnx_enhancement(
                sess=sess,
                model=model,
                noisy_path=noisy_path,
                fs=int(args.sample_rate),
                stft_len=stft_len,
                stft_shift=stft_shift,
                padding_mode=args.padding_mode,
                doa_deg=float(args.doa_deg),
                width_deg=float(args.width_deg),
            )

            clean_tc, clean_sr = read_audio(clean_path)
            clean_mono = clean_tc.mean(axis=1).astype(np.float32, copy=False)
            if clean_sr != int(args.sample_rate):
                clean_mono = resample_1d(clean_mono, clean_sr, int(args.sample_rate))

            est, ref = align_pair(enhanced.astype(np.float32, copy=False), clean_mono)
            si_val = si_sdr(ref, est)
            osinr_val = osinr(ref, est)
            pesq_val = compute_pesq(ref, est, int(args.sample_rate))
            stoi_val = compute_stoi(ref, est, int(args.sample_rate))

            append_metrics_row(
                metrics_csv,
                [
                    noisy_path.name,
                    f"{si_val:.6f}",
                    f"{osinr_val:.6f}",
                    f"{pesq_val:.6f}" if np.isfinite(pesq_val) else "NaN",
                    f"{stoi_val:.6f}" if np.isfinite(stoi_val) else "NaN",
                    "OK",
                    "",
                ],
            )
        except Exception as exc:
            append_metrics_row(metrics_csv, [noisy_path.name, "NaN", "NaN", "NaN", "NaN", "FAILED", str(exc)])

    summarize_metrics(metrics_csv, summary_txt, means_csv)
    print(f"Saved per-file metrics: {metrics_csv}")
    print(f"Saved text summary:     {summary_txt}")
    print(f"Saved means CSV:        {means_csv}")
    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
