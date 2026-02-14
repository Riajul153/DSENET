"""
Audio quality metrics for evaluation.
"""

import inspect
from typing import Any, Callable, Dict, List, Tuple

import torch
from torch import Tensor
from torchmetrics.functional.audio import scale_invariant_signal_distortion_ratio as si_sdr
from torchmetrics.functional.audio import signal_distortion_ratio as sdr


def compute_si_sdr(preds: Tensor, target: Tensor) -> Tensor:
    """
    Compute Scale-Invariant Signal-to-Distortion Ratio.
    
    Args:
        preds: Predicted signal [..., T]
        target: Target signal [..., T]
    
    Returns:
        SI-SDR value (higher is better)
    """
    return si_sdr(preds, target)


def compute_sdr(preds: Tensor, target: Tensor) -> Tensor:
    """
    Compute Signal-to-Distortion Ratio.
    
    Args:
        preds: Predicted signal [..., T]
        target: Target signal [..., T]
    
    Returns:
        SDR value (higher is better)
    """
    return sdr(preds, target)


def compute_snr(preds: Tensor, target: Tensor, eps: float = 1e-8) -> Tensor:
    """
    Compute Signal-to-Noise Ratio.
    
    Args:
        preds: Predicted signal [..., T]
        target: Target signal [..., T]
        eps: Small constant for numerical stability
    
    Returns:
        SNR value in dB (higher is better)
    """
    noise = target - preds
    signal_power = torch.sum(target ** 2, dim=-1)
    noise_power = torch.sum(noise ** 2, dim=-1)
    snr = 10 * torch.log10(signal_power / (noise_power + eps))
    return snr


def _filter_kwargs(fn: Callable[..., Any], kwargs: Dict[str, Any]) -> Dict[str, Any]:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return kwargs
    return {k: v for k, v in kwargs.items() if k in sig.parameters}


def _as_batch_waveform(x: Tensor) -> Tensor:
    if x.dim() == 1:
        return x.unsqueeze(0)
    if x.dim() == 2:
        return x
    raise ValueError(f"Expected waveform with shape [T] or [B, T], got {tuple(x.shape)}")


def compute_stoi(preds: Tensor, target: Tensor, sample_rate: int) -> Tensor:
    """
    Compute STOI (Short-Time Objective Intelligibility).

    Args:
        preds: Predicted waveform [T] or [B, T]
        target: Reference waveform [T] or [B, T]
        sample_rate: Sample rate in Hz

    Returns:
        STOI values [B] (higher is better, typically in [0, 1])
    """
    preds_b = _as_batch_waveform(preds.detach().float().cpu())
    target_b = _as_batch_waveform(target.detach().float().cpu())

    # STOI/PESQ assume audio is in [-1, 1]
    preds_b = torch.clamp(preds_b, -1.0, 1.0)
    target_b = torch.clamp(target_b, -1.0, 1.0)

    short_time_objective_intelligibility = None
    try:
        from torchmetrics.functional.audio import short_time_objective_intelligibility as _stoi_fn

        short_time_objective_intelligibility = _stoi_fn
    except Exception:
        try:
            from torchmetrics.functional.audio.stoi import short_time_objective_intelligibility as _stoi_fn

            short_time_objective_intelligibility = _stoi_fn
        except Exception:
            short_time_objective_intelligibility = None

    if short_time_objective_intelligibility is not None:
        try:
            kwargs = _filter_kwargs(
                short_time_objective_intelligibility,
                {"fs": int(sample_rate), "sample_rate": int(sample_rate)},
            )
            stoi_vals = short_time_objective_intelligibility(preds_b, target_b, **kwargs)
            if isinstance(stoi_vals, torch.Tensor) and stoi_vals.dim() == 0:
                stoi_vals = stoi_vals.unsqueeze(0)
            return stoi_vals
        except Exception:
            pass

    try:
        import numpy as np
        from pystoi.stoi import stoi as pystoi_stoi
    except Exception as e:  # pragma: no cover
        raise RuntimeError(
            "STOI metric unavailable. Install dependencies: `pip install pystoi`, "
            "or use a torchmetrics version that provides STOI."
        ) from e

    vals: List[float] = []
    for i in range(preds_b.shape[0]):
        ref = target_b[i].numpy().astype(np.float32, copy=False)
        deg = preds_b[i].numpy().astype(np.float32, copy=False)
        try:
            vals.append(float(pystoi_stoi(ref, deg, int(sample_rate), extended=False)))
        except Exception:
            vals.append(float("nan"))
    return torch.tensor(vals, dtype=torch.float32)


def compute_pesq(preds: Tensor, target: Tensor, sample_rate: int, mode: str | None = None) -> Tensor:
    """
    Compute PESQ (Perceptual Evaluation of Speech Quality).

    Args:
        preds: Predicted waveform [T] or [B, T]
        target: Reference waveform [T] or [B, T]
        sample_rate: Sample rate in Hz (PESQ supports 8000 (nb) and 16000 (wb))
        mode: 'nb' or 'wb'. If None, inferred from sample_rate.

    Returns:
        PESQ values [B] (higher is better)
    """
    sr = int(sample_rate)
    if mode is None:
        if sr == 8000:
            mode = "nb"
        elif sr == 16000:
            mode = "wb"
        else:
            raise ValueError(f"PESQ supports sample_rate 8000 or 16000, got {sr}")

    preds_b = _as_batch_waveform(preds.detach().float().cpu())
    target_b = _as_batch_waveform(target.detach().float().cpu())

    preds_b = torch.clamp(preds_b, -1.0, 1.0)
    target_b = torch.clamp(target_b, -1.0, 1.0)

    perceptual_evaluation_speech_quality = None
    try:
        from torchmetrics.functional.audio import perceptual_evaluation_speech_quality as _pesq_fn

        perceptual_evaluation_speech_quality = _pesq_fn
    except Exception:
        try:
            from torchmetrics.functional.audio.pesq import perceptual_evaluation_speech_quality as _pesq_fn

            perceptual_evaluation_speech_quality = _pesq_fn
        except Exception:
            perceptual_evaluation_speech_quality = None

    if perceptual_evaluation_speech_quality is not None:
        try:
            kwargs = _filter_kwargs(
                perceptual_evaluation_speech_quality,
                {"fs": sr, "sample_rate": sr, "mode": mode},
            )
            pesq_vals = perceptual_evaluation_speech_quality(preds_b, target_b, **kwargs)
            if isinstance(pesq_vals, torch.Tensor) and pesq_vals.dim() == 0:
                pesq_vals = pesq_vals.unsqueeze(0)
            return pesq_vals
        except Exception:
            pass

    try:
        import numpy as np
        from pesq import pesq as pesq_fn
    except Exception as e:  # pragma: no cover
        raise RuntimeError(
            "PESQ metric unavailable. Install dependencies: `pip install pesq`, "
            "or use a torchmetrics version that provides PESQ."
        ) from e

    vals: List[float] = []
    for i in range(preds_b.shape[0]):
        ref = target_b[i].numpy().astype(np.float32, copy=False)
        deg = preds_b[i].numpy().astype(np.float32, copy=False)
        try:
            vals.append(float(pesq_fn(sr, ref, deg, mode)))
        except Exception:
            vals.append(float("nan"))
    return torch.tensor(vals, dtype=torch.float32)


def recover_scale(
    preds: Tensor,
    mixture: Tensor,
    scale_src_together: bool = False,
    norm_if_exceed_1: bool = True
) -> Tensor:
    """
    Recover the scale of predictions (for scale-invariant losses).
    
    Solves: min ||preds * a - mixture||_F
    
    Args:
        preds: Predictions [B, C, T]
        mixture: Original mixture [B, T]
        scale_src_together: Scale all sources together
        norm_if_exceed_1: Normalize if max exceeds 1
    
    Returns:
        Scaled predictions
    """
    if scale_src_together:
        # Scale all sources together
        preds_sum = preds.sum(dim=1)  # [B, T]
        alpha = torch.sum(preds_sum * mixture, dim=-1, keepdim=True) / (
            torch.sum(preds_sum ** 2, dim=-1, keepdim=True) + 1e-8
        )
        preds = preds * alpha.unsqueeze(1)
    else:
        # Scale each source independently
        for c in range(preds.shape[1]):
            alpha = torch.sum(preds[:, c] * mixture, dim=-1, keepdim=True) / (
                torch.sum(preds[:, c] ** 2, dim=-1, keepdim=True) + 1e-8
            )
            preds[:, c] = preds[:, c] * alpha
    
    if norm_if_exceed_1:
        max_val = torch.max(torch.abs(preds), dim=-1, keepdim=True)[0].max(dim=1, keepdim=True)[0]
        preds = preds / torch.clamp(max_val, min=1.0)
    
    return preds


def cal_metrics_functional(
    metrics: List[str],
    preds: Tensor,
    target: Tensor,
    mixture: Tensor,
    sample_rate: int,
    device_only: str = 'all'
) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, float]]:
    """
    Calculate audio quality metrics.
    
    Args:
        metrics: List of metric names ['SDR', 'SI_SDR', 'SNR']
        preds: Predictions [C, T]
        target: Target [C, T]
        mixture: Mixture [C, T]
        sample_rate: Audio sample rate
        device_only: Which device to compute on ('gpu', 'cpu', 'all')
    
    Returns:
        metrics_dict, input_metrics_dict, improvement_metrics_dict
    """
    results = {}
    input_results = {}
    imp_results = {}
    
    # Ensure tensors are on same device
    device = preds.device
    target = target.to(device)
    mixture = mixture.to(device)
    
    for metric in metrics:
        metric_upper = metric.upper()
        
        if metric_upper == 'SDR':
            val = compute_sdr(preds, target).mean().item()
            input_val = compute_sdr(mixture, target).mean().item()
            results['SDR'] = val
            input_results['input_SDR'] = input_val
            imp_results['imp_SDR'] = val - input_val
            
        elif metric_upper == 'SI_SDR':
            val = compute_si_sdr(preds, target).mean().item()
            input_val = compute_si_sdr(mixture, target).mean().item()
            results['SI_SDR'] = val
            input_results['input_SI_SDR'] = input_val
            imp_results['imp_SI_SDR'] = val - input_val
            
        elif metric_upper == 'SNR':
            val = compute_snr(preds, target).mean().item()
            input_val = compute_snr(mixture, target).mean().item()
            results['SNR'] = val
            input_results['input_SNR'] = input_val
            imp_results['imp_SNR'] = val - input_val
    
    return results, input_results, imp_results


if __name__ == '__main__':
    # Test metrics
    preds = torch.randn(1, 8000)
    target = preds + 0.1 * torch.randn_like(preds)
    mixture = target + torch.randn_like(target)
    
    metrics = ['SDR', 'SI_SDR', 'SNR']
    results, input_results, imp_results = cal_metrics_functional(
        metrics, preds, target, mixture, 8000
    )
    
    print("Metrics:")
    for k, v in results.items():
        print(f"  {k}: {v:.2f} dB")
    
    print("\nInput metrics:")
    for k, v in input_results.items():
        print(f"  {k}: {v:.2f} dB")
    
    print("\nImprovement:")
    for k, v in imp_results.items():
        print(f"  {k}: {v:.2f} dB")
