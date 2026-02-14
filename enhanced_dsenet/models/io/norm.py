"""
Audio normalization utilities for STFT-domain processing.
"""

from torch import nn
from torch import Tensor
from typing import *
import torch


def forgetting_normalization(XrMag: Tensor, sliding_window_len: int = 192) -> Tensor:
    """
    Forgetting normalization for online processing.
    Uses exponential moving average for normalization.
    
    Args:
        XrMag: Magnitude spectrogram [B, 1, F, T]
        sliding_window_len: Window length for EMA
    
    Returns:
        Normalization factors [B, 1, 1, T]
    """
    alpha = (sliding_window_len - 1) / (sliding_window_len + 1)
    mu = 0
    mu_list = []
    B, _, F, T = XrMag.shape
    XrMM = XrMag.mean(dim=2, keepdim=True).detach().cpu()  # [B, 1, 1, T]
    
    for t in range(T):
        if t < sliding_window_len:
            alpha_this = min((t - 1) / (t + 1), alpha) if t > 0 else 0
        else:
            alpha_this = alpha
        mu = alpha_this * mu + (1 - alpha_this) * XrMM[..., t]
        mu_list.append(mu)

    XrMM = torch.stack(mu_list, dim=-1).to(XrMag.device)
    return XrMM


class Norm(nn.Module):
    """
    Normalization module for STFT-domain processing.
    
    Supports multiple normalization modes:
    - 'utterance': Normalize by mean magnitude across frequency and time
    - 'frequency': Normalize per frequency bin
    - 'forgetting': Online normalization with exponential moving average
    - 'none': No normalization
    """

    def __init__(
        self,
        mode: Optional[Literal['utterance', 'frequency', 'forgetting', 'none']],
        online: bool = True
    ) -> None:
        super().__init__()
        self.mode = mode
        self.online = online
        assert mode != 'forgetting' or online == True, 'forgetting is an online normalization'

    def forward(
        self,
        X: Tensor,
        norm_paras: Any = None,
        inverse: bool = False
    ) -> Any:
        """
        Apply or invert normalization.
        
        Args:
            X: Complex spectrogram [B, C, F, T]
            norm_paras: Normalization parameters (for inverse)
            inverse: If True, apply inverse normalization
        
        Returns:
            Normalized/denormalized tensor and parameters
        """
        if not inverse:
            return self.norm(X, norm_paras=norm_paras)
        else:
            return self.inorm(X, norm_paras=norm_paras)

    def norm(
        self,
        X: Tensor,
        norm_paras: Any = None,
        ref_channel: int = 0,
        eps: float = 1e-6
    ) -> Tuple[Tensor, Any]:
        """
        Apply normalization.
        
        Args:
            X: Complex spectrogram [B, C, F, T]
            norm_paras: Pre-computed parameters (optional)
            ref_channel: Reference channel for normalization
            eps: Small constant for numerical stability
        
        Returns:
            Normalized tensor and parameters for inverse
        """
        if self.mode == 'none' or self.mode is None:
            Xr = X[:, [ref_channel], :, :].clone()
            return X, (Xr, None)

        B, C, F, T = X.shape
        
        if norm_paras is None:
            Xr = X[:, [ref_channel], :, :].clone()  # [B, 1, F, T], complex

            if self.mode == 'frequency':
                if self.online:
                    XrMM = torch.abs(Xr) + eps  # [B, 1, F, T]
                else:
                    XrMM = torch.abs(Xr).mean(dim=3, keepdim=True) + eps  # [B, 1, F, 1]
            elif self.mode == 'forgetting':
                XrMM = forgetting_normalization(XrMag=torch.abs(Xr)) + eps  # [B, 1, 1, T]
            else:
                assert self.mode == 'utterance', f"Unknown mode: {self.mode}"
                if self.online:
                    XrMM = torch.abs(Xr).mean(dim=2, keepdim=True) + eps  # [B, 1, 1, T]
                else:
                    XrMM = torch.abs(Xr).mean(dim=(2, 3), keepdim=True) + eps  # [B, 1, 1, 1]
        else:
            Xr, XrMM = norm_paras
        
        X = X / XrMM
        return X, (Xr, XrMM)

    def inorm(self, X: Tensor, norm_paras: Any) -> Tensor:
        """
        Apply inverse normalization.
        
        Args:
            X: Normalized complex spectrogram [B, C, F, T]
            norm_paras: Parameters from norm()
        
        Returns:
            Denormalized tensor
        """
        Xr, XrMM = norm_paras
        if XrMM is None:
            return X
        return X * XrMM

    def extra_repr(self) -> str:
        return f"{self.mode}, online={self.online}"


if __name__ == '__main__':
    # Test normalization
    x = torch.randn((2, 2, 129, 251), dtype=torch.complex64)
    
    # Test utterance normalization
    norm = Norm('utterance', online=True)
    y, params = norm.norm(x, ref_channel=0)
    x_rec = norm.inorm(y, params)
    
    print(f"Input shape: {x.shape}")
    print(f"Normalized shape: {y.shape}")
    print(f"Reconstruction error: {torch.max(torch.abs(x - x_rec)):.6f}")
    
    # Test frequency normalization
    norm_freq = Norm('frequency', online=False)
    y_freq, params_freq = norm_freq.norm(x, ref_channel=0)
    print(f"Frequency norm output shape: {y_freq.shape}")
