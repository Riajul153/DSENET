"""
Enhanced Loss Functions for Target Speaker Extraction

Key Components:
1. Multi-Resolution STFT Loss (L_Mag) - Spectral consistency
2. SI-SDR Loss (L_SI-SDR) - Time-domain signal fidelity
3. Spatial Contrastive Regularization (L_Contra) - NOVELTY 2
   - Enforces orthogonality between target and interference latent embeddings
   - Minimizes cosine similarity: L_Contra = |cos_sim(z_target, z_interference)|

Total Loss: L_Total = L_Mag + λ1*L_SI-SDR + λ2*|L_Contra|
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import *
import torchaudio
from torchmetrics.functional.audio import scale_invariant_signal_distortion_ratio as si_sdr
from torchmetrics.functional.audio import signal_noise_ratio as snr
from torchmetrics.functional.audio import source_aggregated_signal_distortion_ratio as sa_sdr
from torchmetrics.functional.audio import permutation_invariant_training as pit
from torchmetrics.functional.audio import pit_permutate as permutate


def neg_sa_sdr(preds: Tensor, target: Tensor, scale_invariant: bool = False, **kwargs) -> Tensor:
    """Negative Source-Aggregated SDR loss"""
    batch_size = target.shape[0]
    sa_sdr_val = sa_sdr(preds=preds, target=target, scale_invariant=scale_invariant)
    return -torch.mean(sa_sdr_val.view(batch_size, -1), dim=1)


def neg_si_sdr(preds: Tensor, target: Tensor, **kwargs) -> Tensor:
    """Negative Scale-Invariant SDR loss"""
    batch_size = target.shape[0]
    si_sdr_val = si_sdr(preds=preds, target=target)
    return -torch.mean(si_sdr_val.view(batch_size, -1), dim=1)


def neg_snr(preds: Tensor, target: Tensor, **kwargs) -> Tensor:
    """Negative SNR loss"""
    batch_size = target.shape[0]
    snr_val = snr(preds=preds, target=target)
    return -torch.mean(snr_val.view(batch_size, -1), dim=1)


class SpatialContrastiveLoss(nn.Module):
    """
    NOVELTY 2: Spatial Contrastive Regularization (SCR)
    
    Enforces orthogonality between target and interference latent embeddings.
    The standard L_SI-SDR only penalizes noise if it degrades the target.
    SCR explicitly penalizes the model for "listening" to the interference direction.
    
    Loss: L_Contra = |cos_sim(z_target, z_interference)|
    
    This forces the network to orthogonalize target and interference representations,
    explicitly suppressing sidelobe leakage.
    """
    
    def __init__(self, eps: float = 1e-8):
        super().__init__()
        self.eps = eps
    
    def forward(self, z_target: Tensor, z_interference: Tensor) -> Tensor:
        """
        Compute contrastive loss between target and interference embeddings.
        
        Args:
            z_target: Target bottleneck embedding [B, D]
            z_interference: Interference bottleneck embedding [B, D]
        
        Returns:
            Contrastive loss (scalar)
        """
        # Normalize embeddings
        z_target_norm = F.normalize(z_target, p=2, dim=-1)
        z_interference_norm = F.normalize(z_interference, p=2, dim=-1)
        
        # Compute cosine similarity
        cos_sim = torch.sum(z_target_norm * z_interference_norm, dim=-1)
        
        # Return absolute value of cosine similarity (we want it to be 0)
        return torch.abs(cos_sim).mean()
    
    def extra_repr(self) -> str:
        return f"eps={self.eps}"


class InfoNCEContrastiveLoss(nn.Module):
    """
    Alternative contrastive loss using InfoNCE formulation.
    Treats same-speaker different-DOA as negative pairs.
    """
    
    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature
    
    def forward(self, z_target: Tensor, z_interference: Tensor) -> Tensor:
        """
        Args:
            z_target: Target embeddings [B, D]
            z_interference: Interference embeddings [B, D]
        
        Returns:
            InfoNCE loss
        """
        z_target_norm = F.normalize(z_target, p=2, dim=-1)
        z_interference_norm = F.normalize(z_interference, p=2, dim=-1)
        
        # Similarity matrix
        sim = torch.mm(z_target_norm, z_interference_norm.t()) / self.temperature
        
        # Labels: diagonal should be negative (same sample, different DOA = should be dissimilar)
        # We want to push apart the diagonal elements
        batch_size = z_target.shape[0]
        mask = torch.eye(batch_size, device=z_target.device).bool()
        
        # Minimize similarity on diagonal (same sample, interference DOA)
        diag_sim = sim[mask]
        loss = torch.exp(diag_sim).mean()
        
        return loss


class SpectralConvergenceLoss(nn.Module):
    """Spectral convergence loss with delta and acceleration features"""

    def __init__(self, delta_win_length: int = 5):
        super().__init__()
        self.delta_win_length = delta_win_length

    def forward(self, x_mag: Tensor, y_mag: Tensor) -> Tensor:
        """
        Args:
            x_mag: Predicted magnitude spectrogram [B, T, F]
            y_mag: Target magnitude spectrogram [B, T, F]
        """
        # Basic spectral convergence
        loss_1 = torch.norm(y_mag - x_mag, p="fro", dim=(-2, -1)) / torch.clamp(
            torch.norm(y_mag, p="fro", dim=(-2, -1)), min=1e-5
        )

        # Delta features
        x_mag_t = x_mag.transpose(-1, -2)
        y_mag_t = y_mag.transpose(-1, -2)
        
        x_del = torchaudio.functional.compute_deltas(x_mag_t, win_length=self.delta_win_length)
        y_del = torchaudio.functional.compute_deltas(y_mag_t, win_length=self.delta_win_length)
        
        loss_2 = torch.norm(y_del - x_del, p="fro", dim=(-2, -1)) / torch.clamp(
            torch.norm(y_del, p="fro", dim=(-2, -1)), min=1e-5
        )
        
        # Acceleration features
        x_acc = torchaudio.functional.compute_deltas(x_del, win_length=self.delta_win_length)
        y_acc = torchaudio.functional.compute_deltas(y_del, win_length=self.delta_win_length)
        
        loss_3 = torch.norm(y_acc - x_acc, p="fro", dim=(-2, -1)) / torch.clamp(
            torch.norm(y_acc, p="fro", dim=(-2, -1)), min=1e-5
        )

        return loss_1 + loss_2 + loss_3


class LogSTFTMagnitudeLoss(nn.Module):
    """Log STFT magnitude loss with delta features"""

    def __init__(self, delta_win_length: int = 5):
        super().__init__()
        self.delta_win_length = delta_win_length

    def forward(self, x_mag: Tensor, y_mag: Tensor) -> Tensor:
        """
        Args:
            x_mag: Predicted magnitude spectrogram [B, T, F]
            y_mag: Target magnitude spectrogram [B, T, F]
        """
        # Clamp to avoid log(0)
        x_mag = torch.clamp(x_mag, min=1e-5)
        y_mag = torch.clamp(y_mag, min=1e-5)
        
        loss_1 = F.l1_loss(torch.log(y_mag), torch.log(x_mag), reduction='none')
        loss_1 = torch.mean(loss_1, dim=(-2, -1))

        x_log_t = torch.log(x_mag).transpose(-1, -2)
        y_log_t = torch.log(y_mag).transpose(-1, -2)
        
        x_del = torchaudio.functional.compute_deltas(x_log_t, win_length=self.delta_win_length)
        y_del = torchaudio.functional.compute_deltas(y_log_t, win_length=self.delta_win_length)
        
        loss_2 = F.l1_loss(y_del, x_del, reduction='none')
        loss_2 = torch.mean(loss_2, dim=(-2, -1))
        
        x_acc = torchaudio.functional.compute_deltas(x_del, win_length=self.delta_win_length)
        y_acc = torchaudio.functional.compute_deltas(y_del, win_length=self.delta_win_length)
        
        loss_3 = F.l1_loss(y_acc, x_acc, reduction='none')
        loss_3 = torch.mean(loss_3, dim=(-2, -1))

        return loss_1 + loss_2 + loss_3


class STFTLoss(nn.Module):
    """Single-resolution STFT loss"""

    def __init__(
        self,
        fft_size: int = 1024,
        shift_size: int = 120,
        win_length: int = 600,
        window: str = "hann_window"
    ):
        super().__init__()
        self.fft_size = fft_size
        self.shift_size = shift_size
        self.win_length = win_length
        self.spectral_convergence_loss = SpectralConvergenceLoss()
        self.log_stft_magnitude_loss = LogSTFTMagnitudeLoss()
        self.register_buffer("window", getattr(torch, window)(win_length))

    def stft(self, x: Tensor) -> Tensor:
        """Compute magnitude spectrogram"""
        x_stft = torch.stft(
            x, 
            self.fft_size, 
            self.shift_size, 
            self.win_length, 
            self.window,
            return_complex=True
        )
        return torch.abs(x_stft).transpose(-2, -1)  # [B, T, F]

    def forward(self, x: Tensor, y: Tensor, **kwargs) -> Tuple[Tensor, Tensor]:
        """
        Args:
            x: Predicted waveform [B, T]
            y: Target waveform [B, T]
        """
        x_mag = self.stft(x)
        y_mag = self.stft(y)
        sc_loss = self.spectral_convergence_loss(x_mag, y_mag)
        mag_loss = self.log_stft_magnitude_loss(x_mag, y_mag)
        return sc_loss, mag_loss


class MultiResolutionSTFTLoss(nn.Module):
    """Multi-resolution STFT loss for spectral consistency"""

    def __init__(
        self,
        fft_sizes: List[int] = [1024, 2048, 512],
        hop_sizes: List[int] = [120, 240, 50],
        win_lengths: List[int] = [600, 1200, 240],
        window: str = "hann_window",
        si_sdr_weight: float = 0.6,
    ):
        super().__init__()
        assert len(fft_sizes) == len(hop_sizes) == len(win_lengths)
        
        self.stft_losses = nn.ModuleList()
        for fs, ss, wl in zip(fft_sizes, hop_sizes, win_lengths):
            self.stft_losses.append(STFTLoss(fs, ss, wl, window))
        
        self.si_sdr_weight = si_sdr_weight
        self.__name__ = "MultiResolutionSTFTLoss"

    def forward(self, preds: Tensor, target: Tensor, **kwargs) -> Tensor:
        """
        Args:
            preds: Predicted waveform [B, C, T] or [B, T]
            target: Target waveform [B, C, T] or [B, T]
        """
        x = preds
        y = target
        
        if len(x.shape) == 3:
            x = x.view(-1, x.size(2))
            y = y.view(-1, y.size(2))
        
        # SI-SDR loss
        negsidr = neg_si_sdr(x.unsqueeze(1), y.unsqueeze(1))
        
        # Multi-resolution STFT loss
        sc_loss = 0.0
        mag_loss = 0.0
        for stft_loss in self.stft_losses:
            sc_l, mag_l = stft_loss(x, y)
            sc_loss += sc_l
            mag_loss += mag_l
        
        sc_loss /= len(self.stft_losses)
        mag_loss /= len(self.stft_losses)

        return mag_loss + self.si_sdr_weight * negsidr


class EnhancedTSELoss(nn.Module):
    """
    Enhanced Loss for Target Speaker Extraction
    
    L_Total = L_Mag + λ1*L_SI-SDR + λ2*|L_Contra|
    
    Components:
    - L_Mag: Multi-resolution STFT magnitude loss
    - L_SI-SDR: Scale-invariant signal-to-distortion ratio
    - L_Contra: Spatial Contrastive Regularization (NOVELTY 2)
    """
    
    def __init__(
        self,
        lambda_si_sdr: float = 1.0,
        lambda_contra: float = 0.1,
        fft_sizes: List[int] = [256, 512, 128],  # Adjusted for 8kHz
        hop_sizes: List[int] = [64, 128, 32],
        win_lengths: List[int] = [256, 512, 128],
    ):
        super().__init__()
        
        self.lambda_si_sdr = lambda_si_sdr
        self.lambda_contra = lambda_contra
        
        # Multi-resolution STFT loss (for L_Mag)
        self.stft_losses = nn.ModuleList()
        for fs, hs, wl in zip(fft_sizes, hop_sizes, win_lengths):
            self.stft_losses.append(STFTLoss(fs, hs, wl))
        
        # Contrastive loss (NOVELTY 2)
        self.contrastive_loss = SpatialContrastiveLoss()
        
        self.name = "enhanced_tse_loss"
        self.is_scale_invariant_loss = True
    
    def forward(
        self,
        preds: Tensor,
        target: Tensor,
        z_target: Optional[Tensor] = None,
        z_interference: Optional[Tensor] = None,
        stft_func: Optional[nn.Module] = None,
        reduce_batch: bool = True,
        **kwargs
    ) -> Tuple[Tensor, Dict[str, float]]:
        """
        Compute enhanced TSE loss.
        
        Args:
            preds: Predicted waveform [B, 1, T]
            target: Target waveform [B, 1, T]
            z_target: Target bottleneck features [B, D] (for SCR)
            z_interference: Interference bottleneck features [B, D] (for SCR)
            stft_func: STFT function (unused, for compatibility)
            reduce_batch: Whether to reduce over batch dimension
        
        Returns:
            Tuple of (total_loss, loss_dict) where loss_dict contains individual components
        """
        # Ensure same length
        t_min = min(preds.shape[-1], target.shape[-1])
        preds = preds[..., :t_min]
        target = target[..., :t_min]
        
        # Flatten channel dimension if present
        if preds.dim() == 3:
            preds_flat = preds.view(-1, preds.size(-1))
            target_flat = target.view(-1, target.size(-1))
        else:
            preds_flat = preds
            target_flat = target
        
        # L_SI-SDR (negative, so we negate for logging the actual SI-SDR)
        si_sdr_val = si_sdr(preds_flat.unsqueeze(1), target_flat.unsqueeze(1)).mean()
        si_sdr_loss = -si_sdr_val
        
        # L_Mag (Multi-resolution STFT)
        mag_loss = torch.tensor(0.0, device=preds.device)
        for stft_loss in self.stft_losses:
            _, mag_l = stft_loss(preds_flat, target_flat)
            mag_loss = mag_loss + mag_l.mean()
        mag_loss = mag_loss / len(self.stft_losses)
        
        # L_Contra (Spatial Contrastive Regularization)
        if z_target is not None and z_interference is not None:
            contra_loss = self.contrastive_loss(z_target, z_interference)
        else:
            contra_loss = torch.tensor(0.0, device=preds.device)
        
        # Total loss: L_Mag + λ1*L_SI-SDR + λ2*|L_Contra|
        total_loss = mag_loss + self.lambda_si_sdr * si_sdr_loss + self.lambda_contra * contra_loss
        
        # Build loss dictionary for logging
        loss_dict = {
            'loss': total_loss.detach().item(),
            'si_sdr': si_sdr_val.detach().item(),  # Log actual SI-SDR (positive = good)
            'mag_loss': mag_loss.detach().item(),
            'contra_loss': contra_loss.detach().item(),
        }
        
        return total_loss, loss_dict
    
    def extra_repr(self) -> str:
        return f"lambda_si_sdr={self.lambda_si_sdr}, lambda_contra={self.lambda_contra}"


class Loss(nn.Module):
    """Wrapper class for loss functions with PIT support"""
    
    is_scale_invariant_loss: bool
    name: str

    def __init__(
        self,
        loss_func: Callable,
        pit: bool = False,
        loss_func_kwargs: Dict[str, Any] = None,
    ):
        super().__init__()
        
        if loss_func_kwargs is None:
            loss_func_kwargs = {}

        self.loss_func = loss_func
        self.pit = pit
        self.loss_func_kwargs = loss_func_kwargs
        
        self.is_scale_invariant_loss = {
            neg_sa_sdr: loss_func_kwargs.get('scale_invariant', False),
            neg_si_sdr: True,
            neg_snr: False,
        }.get(loss_func, False)
        
        self.name = getattr(loss_func, '__name__', 'custom_loss')
        
        self.mixture_constraint_loss = loss_func_kwargs.get("mixture_constraint", False)

    def forward(
        self,
        preds: Tensor,
        target: Tensor,
        reorder: bool = None,
        reduce_batch: bool = True,
        **kwargs
    ) -> Tuple[Tensor, Optional[Tensor], Tensor]:
        """
        Compute loss.
        
        Args:
            preds: Predictions [B, C, T]
            target: Targets [B, C, T]
            reorder: Whether to reorder predictions (for PIT)
            reduce_batch: Whether to reduce over batch
        
        Returns:
            Loss, permutations (if PIT), reordered predictions
        """
        t_min = min(preds.shape[-1], target.shape[-1])
        preds, target = preds[..., :t_min], target[..., :t_min]
        
        perms = None
        if self.pit:
            losses, perms = pit(
                preds=preds,
                target=target,
                metric_func=self.loss_func,
                eval_func='min',
                mode="permutation-wise",
                **self.loss_func_kwargs,
                **kwargs
            )
            if reorder:
                preds = permutate(preds, perm=perms)
        else:
            losses = self.loss_func(preds=preds, target=target, **self.loss_func_kwargs, **kwargs)
        
        if self.mixture_constraint_loss:
            preds_mix = torch.sum(preds, dim=1, keepdim=True)
            target_mix = torch.sum(target, dim=1, keepdim=True)
            losses = losses + self.loss_func(
                preds=preds_mix, target=target_mix,
                **self.loss_func_kwargs, **kwargs
            )

        return losses.mean() if reduce_batch else losses, perms, preds

    def extra_repr(self) -> str:
        kwargs = ", ".join(f"{k}={v}" for k, v in self.loss_func_kwargs.items())
        return f"loss_func={self.name}({kwargs}), pit={self.pit}"


if __name__ == '__main__':
    # Test losses
    batch_size = 2
    length = 8000
    
    preds = torch.randn(batch_size, 1, length)
    target = torch.randn(batch_size, 1, length)
    
    # Test MultiResolutionSTFTLoss
    mr_stft_loss = MultiResolutionSTFTLoss(
        fft_sizes=[256, 512, 128],
        hop_sizes=[64, 128, 32],
        win_lengths=[256, 512, 128]
    )
    loss = mr_stft_loss(preds, target)
    print(f"Multi-Resolution STFT Loss: {loss}")
    
    # Test SpatialContrastiveLoss
    z_target = torch.randn(batch_size, 96)
    z_interference = torch.randn(batch_size, 96)
    
    scr_loss = SpatialContrastiveLoss()
    contra = scr_loss(z_target, z_interference)
    print(f"Spatial Contrastive Loss: {contra}")
    
    # Test with orthogonal vectors (should be ~0)
    z_target_orth = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    z_interference_orth = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
    contra_orth = scr_loss(z_target_orth, z_interference_orth)
    print(f"SCR with orthogonal vectors: {contra_orth}")
    
    # Test EnhancedTSELoss
    enhanced_loss = EnhancedTSELoss(lambda_si_sdr=1.0, lambda_contra=0.1)
    total_loss, loss_dict = enhanced_loss(preds, target, z_target, z_interference)
    print(f"Enhanced TSE Loss: {total_loss}")
    print(f"Loss components: {loss_dict}")
