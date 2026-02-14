"""
Enhanced DSENet with Global Spectral-Attention (GSA) for Spatial Aliasing Mitigation

Key Novelty 1: Global Spectral-Attention (GSA)
- Replaces local frequency convolutions with frequency-axis self-attention
- Captures global spectral dependencies (f0 to falias correlations)
- Resolves spatial aliasing by allowing low-frequency cues to disambiguate high-frequency bins

Key Novelty 2: Spatial Contrastive Regularization (SCR)
- Enforces orthogonality between target and interference latent embeddings
- Implemented via bottleneck feature extraction for contrastive loss
"""

from typing import *
import numpy as np
import torch
import torch.nn as nn
from torch import Tensor
from torch.nn import MultiheadAttention
from torch.utils.checkpoint import checkpoint

from models.arch.base.norm import new_norm, GroupBatchNorm
from models.arch.base.non_linear import new_non_linear
from models.arch.base.linear_group import LinearGroup


def one_hot_positional_encoding(
    width: Union[float, Tensor],
    width_emb_dim: int = 3,
    width_stage: int = 15,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """One-hot encoding for beam width (scalar or batched tensor input)."""
    if isinstance(width, torch.Tensor):
        width_t = width.to(dtype=torch.float32, device=device if device is not None else width.device)
    else:
        width_t = torch.tensor(width, dtype=torch.float32, device=device)
    width_idx = torch.div(width_t, float(width_stage), rounding_mode="floor").to(torch.long) - 1
    width_idx = torch.clamp(width_idx, min=0, max=width_emb_dim - 1)
    return torch.nn.functional.one_hot(width_idx, width_emb_dim).to(dtype=dtype)


def cyclic_positional_encoding(
    phi: Union[int, float, Tensor],
    D: int = 40,
    alpha: int = 20,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """
    Cyclic Positional Encoding for DOA conditioning.
    Overcomes discontinuity of one-hot encoding with continuous cyclic embeddings.
    
    Args:
        phi: The DOA angle in degrees
        D: Embedding dimensionality (default: 40)
        alpha: Scaling factor (default: 20)
    
    Returns:
        Tensor of shape [D] containing the cyclic positional encoding
    """
    if isinstance(phi, torch.Tensor):
        phi_t = phi.to(dtype=dtype, device=device if device is not None else phi.device)
    else:
        phi_t = torch.tensor(phi, dtype=dtype, device=device)
    phi_rad = phi_t * (np.pi / 180.0)

    half_d = D // 2
    j = torch.arange(half_d, dtype=dtype, device=phi_rad.device)
    angle = alpha / (10000 ** (2 * j / D))

    sin_term = torch.sin(torch.sin(phi_rad.unsqueeze(-1)) * angle)
    cos_term = torch.sin(torch.cos(phi_rad.unsqueeze(-1)) * angle)
    pe = torch.stack((sin_term, cos_term), dim=-1).reshape(*phi_rad.shape, 2 * half_d)

    if D % 2 == 1:
        pe = torch.nn.functional.pad(pe, (0, 1))
    return pe


class ClueEncoder(nn.Module):
    """Encodes DOA positional embedding for spatial conditioning"""
    
    def __init__(self, input_dim: int, output_dim: int):
        super(ClueEncoder, self).__init__()
        self.linear = nn.Linear(input_dim, output_dim)
        self.LN = nn.LayerNorm(output_dim)
        self.PReLU = nn.PReLU()

    def forward(self, pe: Tensor) -> Tensor:
        """
        Args:
            pe: Positional encoding [B, T, D]
        Returns:
            Encoded clue [B, 1, T, C]
        """
        B, T, D = pe.size()
        pe = pe.view(-1, D)
        pe = self.linear(pe)
        pe = self.LN(pe)
        pe = self.PReLU(pe)
        pe = pe.view(B, T, -1)
        pe = pe.unsqueeze(-1)
        pe = pe.permute(0, 3, 1, 2)  # [B, 1, T, C]
        return pe


class WidthProjection(nn.Module):
    """Projects beam width embedding to modulate features"""
    
    def __init__(self, width_dim: int = 3, hidden_dim: int = 64, channels: int = 192):
        super().__init__()
        self.fc = nn.Linear(width_dim, hidden_dim)
        self.conv = nn.Conv2d(hidden_dim, channels, kernel_size=(1, 1))
        self.weight = nn.Parameter(torch.tensor(1.0))

    def forward(self, w_emb: Tensor, x: Tensor) -> Tensor:
        """
        Args:
            w_emb: Width embedding [B, 3]
            x: Features [B, F, T, C]
        Returns:
            Modulated features [B, F, T, C]
        """
        B, F, T, C = x.shape
        w_projected = self.fc(w_emb)  # [B, H]
        w_projected = self.conv(w_projected.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, F, T))
        mask = w_projected.permute(0, 2, 3, 1)  # [B, F, T, C]
        return x + self.weight * x * mask


class GlobalSpectralAttention(nn.Module):
    """
    NOVELTY 1: Global Spectral-Attention (GSA)
    
    Replaces local frequency convolutions with frequency-axis self-attention.
    This grants the model a Global Spectral Receptive Field, allowing unambiguous
    low-frequency phase cues to directly attend to and disambiguate aliased 
    high-frequency bins.
    
    Given input tensor X ∈ R^{B×C×T×F}:
    1. Permute to treat Frequency as the sequence length: X̂ ∈ R^{(B·T)×F×C}
    2. Apply Multi-Head Self-Attention (MHSA) over the Frequency dimension F
    """
    
    def __init__(
        self,
        dim_hidden: int,
        num_heads: int = 4,
        dropout: float = 0.0,
        bias: bool = True,
    ):
        super().__init__()
        self.dim_hidden = dim_hidden
        self.num_heads = num_heads
        
        # Layer normalization before attention
        self.norm = nn.LayerNorm(dim_hidden)
        
        # Multi-head self-attention over frequency dimension
        self.mhsa = MultiheadAttention(
            embed_dim=dim_hidden,
            num_heads=num_heads,
            dropout=dropout,
            bias=bias,
            batch_first=True
        )
        
        # Dropout for residual connection
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        
    def forward(self, x: Tensor) -> Tensor:
        """
        Args:
            x: Input tensor [B, F, T, H] where F is frequency, T is time, H is hidden dim
        
        Returns:
            Output tensor [B, F, T, H] with global spectral attention applied
        """
        B, F, T, H = x.shape
        
        # Reshape: treat each time frame independently, attend over frequencies
        # [B, F, T, H] -> [B*T, F, H]
        x_reshaped = x.permute(0, 2, 1, 3).reshape(B * T, F, H)
        
        # Apply layer norm
        x_normed = self.norm(x_reshaped)
        
        # Self-attention over frequency dimension
        # Q, K, V all come from the same input (self-attention)
        attn_out, _ = self.mhsa(x_normed, x_normed, x_normed, need_weights=False)
        
        # Apply dropout and residual connection
        attn_out = self.dropout(attn_out)
        
        # Reshape back: [B*T, F, H] -> [B, F, T, H]
        attn_out = attn_out.reshape(B, T, F, H).permute(0, 2, 1, 3)
        
        return x + attn_out
    
    def extra_repr(self) -> str:
        return f"dim_hidden={self.dim_hidden}, num_heads={self.num_heads}"


class EnhancedSpatialNetLayer(nn.Module):
    """
    Enhanced SpatialNet Layer with Global Spectral-Attention (GSA).
    
    Modifications from baseline:
    - Adds GSA module after F-Conv for global spectral dependencies
    - Supports gradient checkpointing for memory efficiency
    """
    
    def __init__(
        self,
        dim_hidden: int,
        dim_ffn: int,
        dim_squeeze: int,
        num_freqs: int,
        num_heads: int,
        dropout: Tuple[float, float, float] = (0, 0, 0),
        kernel_size: Tuple[int, int] = (5, 3),
        conv_groups: Tuple[int, int] = (8, 8),
        norms: List[str] = ("LN", "LN", "GN", "LN", "LN", "LN"),
        padding: str = 'zeros',
        full: nn.Module = None,
        use_gsa: bool = True,
        gsa_heads: int = 4,
        use_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        
        f_conv_groups = conv_groups[0]
        t_conv_groups = conv_groups[1]
        f_kernel_size = kernel_size[0]
        t_kernel_size = kernel_size[1]
        
        self.use_gsa = use_gsa
        self.use_checkpointing = use_checkpointing

        # Cross-band block
        # Frequency-convolutional module 1
        self.fconv1 = nn.ModuleList([
            new_norm(norms[3], dim_hidden, seq_last=True, group_size=None, num_groups=f_conv_groups),
            nn.Conv1d(in_channels=dim_hidden, out_channels=dim_hidden, kernel_size=f_kernel_size, 
                     groups=f_conv_groups, padding='same', padding_mode=padding),
            nn.PReLU(dim_hidden),
        ])
        
        # Global Spectral-Attention (NOVELTY 1)
        if use_gsa:
            self.gsa1 = GlobalSpectralAttention(dim_hidden=dim_hidden, num_heads=gsa_heads, dropout=dropout[2])
        
        # Full-band linear module
        self.norm_full = new_norm(norms[5], dim_hidden, seq_last=False, group_size=None, num_groups=f_conv_groups)
        self.full_share = False if full is None else True
        self.squeeze = nn.Sequential(
            nn.Conv1d(in_channels=dim_hidden, out_channels=dim_squeeze, kernel_size=1),
            nn.SiLU()
        )
        self.dropout_full = nn.Dropout2d(dropout[2]) if dropout[2] > 0 else None
        self.full = LinearGroup(num_freqs, num_freqs, num_groups=dim_squeeze) if full is None else full
        self.unsqueeze = nn.Sequential(
            nn.Conv1d(in_channels=dim_squeeze, out_channels=dim_hidden, kernel_size=1),
            nn.SiLU()
        )
        
        # Frequency-convolutional module 2
        self.fconv2 = nn.ModuleList([
            new_norm(norms[4], dim_hidden, seq_last=True, group_size=None, num_groups=f_conv_groups),
            nn.Conv1d(in_channels=dim_hidden, out_channels=dim_hidden, kernel_size=f_kernel_size,
                     groups=f_conv_groups, padding='same', padding_mode=padding),
            nn.PReLU(dim_hidden),
        ])
        
        # Global Spectral-Attention 2 (after full-band)
        if use_gsa:
            self.gsa2 = GlobalSpectralAttention(dim_hidden=dim_hidden, num_heads=gsa_heads, dropout=dropout[2])

        # Narrow-band block
        # MHSA module (temporal attention)
        self.norm_mhsa = new_norm(norms[0], dim_hidden, seq_last=False, group_size=None, num_groups=t_conv_groups)
        self.mhsa = MultiheadAttention(embed_dim=dim_hidden, num_heads=num_heads, batch_first=True)
        self.dropout_mhsa = nn.Dropout(dropout[0])
        
        # T-ConvFFN module
        self.tconvffn = nn.ModuleList([
            new_norm(norms[1], dim_hidden, seq_last=True, group_size=None, num_groups=t_conv_groups),
            nn.Conv1d(in_channels=dim_hidden, out_channels=dim_ffn, kernel_size=1),
            nn.SiLU(),
            nn.Conv1d(in_channels=dim_ffn, out_channels=dim_ffn, kernel_size=t_kernel_size, 
                     padding='same', groups=t_conv_groups),
            nn.SiLU(),
            nn.Conv1d(in_channels=dim_ffn, out_channels=dim_ffn, kernel_size=t_kernel_size,
                     padding='same', groups=t_conv_groups),
            new_norm(norms[2], dim_ffn, seq_last=True, group_size=None, num_groups=t_conv_groups),
            nn.SiLU(),
            nn.Conv1d(in_channels=dim_ffn, out_channels=dim_ffn, kernel_size=t_kernel_size,
                     padding='same', groups=t_conv_groups),
            nn.SiLU(),
            nn.Conv1d(in_channels=dim_ffn, out_channels=dim_hidden, kernel_size=1),
        ])
        self.dropout_tconvffn = nn.Dropout(dropout[1])
        
        self.need_weights = False

    def forward(self, x: Tensor, att_mask: Optional[Tensor] = None) -> Tuple[Tensor, Optional[Tensor]]:
        """
        Args:
            x: Input tensor [B, F, T, H]
            att_mask: Optional attention mask [B, T, T]
        
        Returns:
            Output tensor [B, F, T, H] and optional attention weights
        """
        if self.use_checkpointing and self.training:
            return self._forward_with_checkpointing(x, att_mask)
        return self._forward(x, att_mask)
    
    def _forward(self, x: Tensor, att_mask: Optional[Tensor] = None) -> Tuple[Tensor, Optional[Tensor]]:
        # Cross-band processing
        x = x + self._fconv(self.fconv1, x)
        
        # Apply GSA after first fconv (NOVELTY 1)
        if self.use_gsa:
            x = self.gsa1(x)
        
        x = x + self._full(x)
        x = x + self._fconv(self.fconv2, x)
        
        # Apply GSA after second fconv (NOVELTY 1)
        if self.use_gsa:
            x = self.gsa2(x)
        
        # Narrow-band processing
        x_, attn = self._tsa(x, att_mask)
        x = x + x_
        x = x + self._tconvffn(x)
        
        return x, attn
    
    def _forward_with_checkpointing(self, x: Tensor, att_mask: Optional[Tensor] = None) -> Tuple[Tensor, Optional[Tensor]]:
        """Forward pass with gradient checkpointing for memory efficiency"""
        
        def cross_band_forward(x):
            x = x + self._fconv(self.fconv1, x)
            if self.use_gsa:
                x = self.gsa1(x)
            x = x + self._full(x)
            x = x + self._fconv(self.fconv2, x)
            if self.use_gsa:
                x = self.gsa2(x)
            return x
        
        def narrow_band_forward(x):
            x_, _ = self._tsa(x, None)  # Can't pass att_mask through checkpoint easily
            x = x + x_
            x = x + self._tconvffn(x)
            return x
        
        x = checkpoint(cross_band_forward, x, use_reentrant=False)
        x = checkpoint(narrow_band_forward, x, use_reentrant=False)
        
        return x, None

    def _tsa(self, x: Tensor, attn_mask: Optional[Tensor]) -> Tuple[Tensor, Optional[Tensor]]:
        """Temporal self-attention"""
        B, F, T, H = x.shape
        x = self.norm_mhsa(x)
        x = x.reshape(B * F, T, H)
        x, attn = self.mhsa.forward(x, x, x, need_weights=self.need_weights, 
                                     average_attn_weights=False, attn_mask=attn_mask)
        x = x.reshape(B, F, T, H)
        return self.dropout_mhsa(x), attn

    def _tconvffn(self, x: Tensor) -> Tensor:
        """Temporal convolutional feed-forward network"""
        B, F, T, H0 = x.shape
        x = x.transpose(-1, -2)  # [B, F, H, T]
        x = x.reshape(B * F, H0, T)
        for m in self.tconvffn:
            if isinstance(m, GroupBatchNorm):
                x = m(x, group_size=F)
            else:
                x = m(x)
        x = x.reshape(B, F, H0, T)
        x = x.transpose(-1, -2)  # [B, F, T, H]
        return self.dropout_tconvffn(x)

    def _fconv(self, ml: nn.ModuleList, x: Tensor) -> Tensor:
        """Frequency convolution"""
        B, F, T, H = x.shape
        x = x.permute(0, 2, 3, 1)  # [B, T, H, F]
        x = x.reshape(B * T, H, F)
        for m in ml:
            if isinstance(m, GroupBatchNorm):
                x = m(x, group_size=T)
            else:
                x = m(x)
        x = x.reshape(B, T, H, F)
        x = x.permute(0, 3, 1, 2)  # [B, F, T, H]
        return x

    def _full(self, x: Tensor) -> Tensor:
        """Full-band linear module"""
        B, F, T, H = x.shape
        x = self.norm_full(x)
        x = x.permute(0, 2, 3, 1)  # [B, T, H, F]
        x = x.reshape(B * T, H, F)
        x = self.squeeze(x)  # [B*T, H', F]
        
        if self.dropout_full:
            x = x.reshape(B, T, -1, F)
            x = x.transpose(1, 3)  # [B, F, H', T]
            x = self.dropout_full(x)
            x = x.transpose(1, 3)  # [B, T, H', F]
            x = x.reshape(B * T, -1, F)

        x = self.full(x)  # [B*T, H', F]
        x = self.unsqueeze(x)  # [B*T, H, F]
        x = x.reshape(B, T, H, F)
        x = x.permute(0, 3, 1, 2)  # [B, F, T, H]
        return x

    def extra_repr(self) -> str:
        return f"full_share={self.full_share}, use_gsa={self.use_gsa}, use_checkpointing={self.use_checkpointing}"


class EnhancedDSENet(nn.Module):
    """
    Enhanced DSENet with:
    - NOVELTY 1: Global Spectral-Attention (GSA) for spatial aliasing mitigation
    - NOVELTY 2: Bottleneck feature extraction for Spatial Contrastive Regularization (SCR)
    - Resource-constrained training support (gradient checkpointing)
    """
    
    def __init__(
        self,
        dim_input: int,
        dim_output: int,
        dim_squeeze: int,
        num_layers: int,
        num_freqs: int,
        encoder_kernel_size: int = 5,
        dim_hidden: int = 192,
        dim_ffn: int = 384,
        num_heads: int = 2,
        dropout: Tuple[float, float, float] = (0, 0, 0),
        kernel_size: Tuple[int, int] = (5, 3),
        conv_groups: Tuple[int, int] = (8, 8),
        norms: List[str] = ("LN", "LN", "GN", "LN", "LN", "LN"),
        padding: str = 'zeros',
        full_share: int = 0,
        d_embedding: int = 40,
        d_alpha: int = 20,
        width_emb_dim: int = 3,
        width_stage: int = 15,
        width_control: bool = False,
        # New parameters for enhancements
        use_gsa: bool = True,
        gsa_heads: int = 4,
        use_checkpointing: bool = False,
        bottleneck_dim: int = None,  # For SCR feature extraction
    ):
        super().__init__()

        self.d_embedding = d_embedding
        self.d_alpha = d_alpha
        self.width_emb_dim = width_emb_dim
        self.width_stage = width_stage
        self.dim_hidden = dim_hidden
        self.use_gsa = use_gsa
        self.use_checkpointing = use_checkpointing
        
        # Bottleneck dimension for SCR (default: dim_hidden // 2)
        self.bottleneck_dim = bottleneck_dim if bottleneck_dim is not None else dim_hidden // 2

        # Encoder
        self.encoder = nn.Conv1d(
            in_channels=dim_input,
            out_channels=dim_hidden,
            kernel_size=encoder_kernel_size,
            stride=1,
            padding="same"
        )

        # SpatialNet layers with GSA
        full = None
        layers = []
        width_layers = []

        for l in range(num_layers):
            clue_layer = ClueEncoder(input_dim=d_embedding, output_dim=dim_hidden)
            layer = EnhancedSpatialNetLayer(
                dim_hidden=dim_hidden,
                dim_ffn=dim_ffn,
                dim_squeeze=dim_squeeze,
                num_freqs=num_freqs,
                num_heads=num_heads,
                dropout=dropout,
                kernel_size=kernel_size,
                conv_groups=conv_groups,
                norms=norms,
                padding=padding,
                full=full if l > full_share else None,
                use_gsa=use_gsa,
                gsa_heads=gsa_heads,
                use_checkpointing=use_checkpointing,
            )
            if hasattr(layer, 'full'):
                full = layer.full
            layers.append(clue_layer)
            layers.append(layer)

            w_pro = WidthProjection(width_dim=width_emb_dim, channels=dim_hidden)
            width_layers.append(w_pro)

        self.layers = nn.ModuleList(layers)

        self.width_control = width_control
        if width_control:
            self.width_layers = nn.ModuleList(width_layers)

        # Bottleneck projection for SCR (NOVELTY 2)
        self.bottleneck_proj = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(dim_hidden, self.bottleneck_dim),
            nn.ReLU(),
        )

        # Decoder
        self.decoder = nn.Linear(in_features=dim_hidden, out_features=dim_output)

    def forward(
        self,
        x: Tensor,
        DOA: Tensor,
        width: Tensor,
        return_attn_score: bool = False,
        return_bottleneck: bool = False,
    ) -> Union[Tensor, Tuple[Tensor, List], Tuple[Tensor, Tensor]]:
        """
        Forward pass of Enhanced DSENet.
        
        Args:
            x: Input features [B, F, T, 2C] (real/imag concatenated)
            DOA: Direction of arrival [B, 1]
            width: Beam width [B, 1]
            return_attn_score: Whether to return attention scores
            return_bottleneck: Whether to return bottleneck features for SCR
        
        Returns:
            Output tensor [B, F, T, 2] and optionally attention scores or bottleneck features
        """
        B, F, T, H0 = x.shape
        
        # Encode
        x = self.encoder(x.reshape(B * F, T, H0).permute(0, 2, 1)).permute(0, 2, 1)
        H = x.shape[2]

        # DOA embedding (Cyclic Positional Encoding), fully tensorized for export/runtime parity.
        doa_flat = DOA.reshape(-1).to(device=DOA.device, dtype=x.dtype)  # [B]
        pe = cyclic_positional_encoding(
            doa_flat,
            D=self.d_embedding,
            alpha=self.d_alpha,
            device=DOA.device,
            dtype=x.dtype,
        )  # [B, D]
        pe = pe.unsqueeze(1).expand(-1, T, -1).contiguous()  # [B, T, D]

        # Width embedding (one-hot), tensorized.
        width_flat = width.reshape(-1).to(device=DOA.device, dtype=x.dtype)  # [B]
        w_emb = one_hot_positional_encoding(
            width_flat,
            width_emb_dim=self.width_emb_dim,
            width_stage=self.width_stage,
            device=DOA.device,
            dtype=x.dtype,
        )  # [B, width_emb_dim]

        attns = [] if return_attn_score else None
        x = x.reshape(B, F, T, H)
        
        # Process through layers
        if self.width_control:
            layer_iter = zip(self.layers[::2], self.layers[1::2], self.width_layers)
        else:
            layer_iter = zip(self.layers[::2], self.layers[1::2], [None] * (len(self.layers) // 2))
            
        for c, m, w in layer_iter:
            setattr(m, "need_weights", return_attn_score)
            
            # DOA conditioning via element-wise multiplication
            clue = c(pe)  # [B, 1, T, C]
            x = x * clue  # [B, F, T, C]

            # Width modulation
            if self.width_control and w is not None:
                x = w(w_emb, x)

            x, attn = m(x)
            if return_attn_score:
                attns.append(attn)

        # Extract bottleneck features for SCR (NOVELTY 2)
        if return_bottleneck:
            # x: [B, F, T, H] -> [B, H, F, T] for pooling
            bottleneck = self.bottleneck_proj(x.permute(0, 3, 1, 2))  # [B, bottleneck_dim]

        # Decode
        y = self.decoder(x)

        if return_attn_score:
            return y.contiguous(), attns
        elif return_bottleneck:
            return y.contiguous(), bottleneck
        else:
            return y.contiguous()
    
    def get_bottleneck_features(self, x: Tensor, DOA: Tensor, width: Tensor) -> Tensor:
        """
        Extract bottleneck features for Spatial Contrastive Regularization.
        
        Args:
            x: Input features [B, F, T, 2C]
            DOA: Direction of arrival [B, 1]
            width: Beam width [B, 1]
        
        Returns:
            Bottleneck features [B, bottleneck_dim]
        """
        _, bottleneck = self.forward(x, DOA, width, return_bottleneck=True)
        return bottleneck


if __name__ == '__main__':
    # Test the enhanced model
    x = torch.randn((1, 129, 251, 4))  # [B, F, T, 2C]
    doa = torch.randint(0, 360, (1, 1))
    w = torch.randint(15, 45, (1, 1))
    
    net = EnhancedDSENet(
        dim_input=4,
        dim_output=4,
        num_layers=8,
        dim_hidden=192,
        dim_ffn=192,
        kernel_size=(5, 3),
        conv_groups=(8, 8),
        norms=("LN", "LN", "GN", "LN", "LN", "LN"),
        dim_squeeze=8,
        num_freqs=129,
        full_share=0,
        use_gsa=True,
        gsa_heads=4,
        use_checkpointing=False,
    )
    
    print(f"Model parameters: {sum(p.numel() for p in net.parameters()) / 1e6:.2f}M")
    
    # Test forward pass
    import time
    ts = time.time()
    y = net(x, doa, w)
    te = time.time()
    print(f"Output shape: {y.shape}")
    print(f"Forward time: {te - ts:.3f}s")
    
    # Test with bottleneck extraction (for SCR)
    y, bottleneck = net(x, doa, w, return_bottleneck=True)
    print(f"Bottleneck shape: {bottleneck.shape}")
    
    # Test with gradient checkpointing
    net_ckpt = EnhancedDSENet(
        dim_input=4,
        dim_output=4,
        num_layers=8,
        dim_hidden=192,
        dim_ffn=192,
        kernel_size=(5, 3),
        conv_groups=(8, 8),
        norms=("LN", "LN", "GN", "LN", "LN", "LN"),
        dim_squeeze=8,
        num_freqs=129,
        full_share=0,
        use_gsa=True,
        gsa_heads=4,
        use_checkpointing=True,  # Enable checkpointing
    )
    
    net_ckpt.train()
    y_ckpt = net_ckpt(x, doa, w)
    print(f"Checkpointing output shape: {y_ckpt.shape}")
