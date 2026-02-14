"""
STFT (Short-Time Fourier Transform) utilities for audio processing.
"""

import torch
from torch import nn, Tensor
from typing import *


# STFT parameters for different sample rates
STFT_PARAMS_16K = {
    'n_fft': 512,
    'n_hop': 256,
    'win_len': 512,
}

STFT_PARAMS_8K = {
    'n_fft': 256,
    'n_hop': 128,
    'win_len': 256,
}


class STFT(nn.Module):
    """
    STFT and inverse STFT module.
    
    Handles both forward (stft) and inverse (istft) transforms
    with support for mixed precision training.
    """

    def __init__(
        self,
        n_fft: int,
        n_hop: int,
        win_len: Optional[int] = None,
        win: str = 'hann_window'
    ) -> None:
        super().__init__()
        self.n_fft = n_fft
        self.n_hop = n_hop
        self.win_len = win_len if win_len is not None else n_fft
        self.repr = str((n_fft, n_hop, win, win_len))

        assert win in ['hann_window', 'sqrt_hann_window'], f"Unknown window type: {win}"
        
        if win == 'hann_window':
            window = torch.hann_window(self.win_len)
        else:
            # sqrt_hann for overlap-add reconstruction
            window = torch.sqrt(torch.hann_window(self.win_len))
        
        self.register_buffer('window', window)

    def forward(
        self,
        x: Tensor,
        original_len: int = None,
        inverse: bool = False
    ) -> Any:
        """
        Apply STFT or iSTFT.
        
        Args:
            x: For STFT: [..., time], For iSTFT: [..., F, T] complex
            original_len: Original length for iSTFT
            inverse: If True, apply iSTFT
        
        Returns:
            For STFT: (complex spectrogram, original_length)
            For iSTFT: time-domain signal
        """
        if not inverse:
            return self.stft(x)
        else:
            return self.istft(x, original_len=original_len)

    def stft(self, x: Tensor) -> Tuple[Tensor, int]:
        """
        Compute STFT.
        
        Args:
            x: Time-domain signal [..., time]
        
        Returns:
            Complex spectrogram [..., freq, time] and original length
        """
        shape = list(x.shape)
        x = x.reshape(-1, shape[-1])
        
        # Use float32 for STFT (numerical stability with AMP)
        if x.is_cuda:
            with torch.autocast(device_type=x.device.type, dtype=torch.float32):
                X = torch.stft(
                    x.float(),
                    n_fft=self.n_fft,
                    hop_length=self.n_hop,
                    win_length=self.win_len,
                    window=self.window,
                    return_complex=True
                )
        else:
            X = torch.stft(
                x.float(),
                n_fft=self.n_fft,
                hop_length=self.n_hop,
                win_length=self.win_len,
                window=self.window,
                return_complex=True
            )
        
        F, T = X.shape[-2:]
        X = X.reshape(shape=shape[:-1] + [F, T])
        return X, shape[-1]

    def istft(self, X: Tensor, original_len: int = None) -> Tensor:
        """
        Compute inverse STFT.
        
        Args:
            X: Complex spectrogram [..., freq, time]
            original_len: Original time-domain length
        
        Returns:
            Time-domain signal [..., time]
        """
        shape = list(X.shape)
        X = X.reshape(-1, *shape[-2:])
        
        # Use float32 for iSTFT (numerical stability with AMP)
        if X.is_cuda:
            with torch.autocast(device_type=X.device.type, dtype=torch.float32):
                xs = []
                for b in range(X.shape[0]):
                    xb = torch.istft(
                        X[b].cfloat(),
                        n_fft=self.n_fft,
                        hop_length=self.n_hop,
                        win_length=self.win_len,
                        window=self.window,
                        length=original_len
                    )
                    xs.append(xb)
                x = torch.stack(xs, dim=0)
        else:
            xs = []
            for b in range(X.shape[0]):
                xb = torch.istft(
                    X[b].cfloat(),
                    n_fft=self.n_fft,
                    hop_length=self.n_hop,
                    win_length=self.win_len,
                    window=self.window,
                    length=original_len
                )
                xs.append(xb)
            x = torch.stack(xs, dim=0)
        
        x = x.reshape(shape=shape[:-2] + [original_len])
        return x

    def extra_repr(self) -> str:
        return self.repr

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        # Allow loading without window buffer
        return


def get_stft_params(sample_rate: int) -> dict:
    """Get STFT parameters for a given sample rate."""
    if sample_rate == 16000:
        return STFT_PARAMS_16K
    elif sample_rate == 8000:
        return STFT_PARAMS_8K
    else:
        # Default: scale from 16kHz params
        scale = sample_rate / 16000
        return {
            'n_fft': int(512 * scale),
            'n_hop': int(256 * scale),
            'win_len': int(512 * scale),
        }


if __name__ == '__main__':
    # Test STFT/iSTFT reconstruction
    x = torch.randn((2, 2, 8000 * 4))  # [B, C, T]
    stft = STFT(**STFT_PARAMS_8K)
    
    X, ol = stft.stft(x)
    x_rec = stft.istft(X, ol)
    
    print(f"Input shape: {x.shape}")
    print(f"STFT shape: {X.shape}")
    print(f"Reconstructed shape: {x_rec.shape}")
    print(f"Reconstruction error: {torch.max(torch.abs(x - x_rec)):.6f}")
    print(f"Close enough: {torch.allclose(x, x_rec, rtol=1e-3, atol=1e-4)}")
