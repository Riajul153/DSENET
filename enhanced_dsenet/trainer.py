"""
Enhanced DSENet Trainer Module
Includes: EnhancedTSEModule (Lightning), AudioDataset, AudioDataModule, Custom Callbacks
Resource-constrained training: Gradient Accumulation, AMP, Gradient Checkpointing
"""

import random
from pathlib import Path
from typing import Optional, Dict, List, Tuple

import torch
from torch.utils.data import Dataset, DataLoader
import pytorch_lightning as pl
from pytorch_lightning.callbacks import (
    ModelCheckpoint, EarlyStopping, LearningRateMonitor, Callback, RichProgressBar
)

import soundfile as sf
import numpy as np


# ============================================================================
# Audio Dataset
# ============================================================================

class AudioDataset(Dataset):
    """
    Dataset for target speaker extraction.
    Expects directory structure:
        data_dir/
            Clean/  (target clean audio - mono)
            Noisy/  (multi-channel noisy recordings with target + interference)
    
    Fixed DOA configuration:
        - Target speaker: 90° (perpendicular to mic array)
        - Interference: 40° azimuth
    
    Features:
        - Lazy memory caching: Audio loaded once, cached for fast repeated access
        - Memory-safe: Configurable max_cache_size prevents OOM crashes
    """
    
    def __init__(
        self,
        data_dir: str,
        sample_rate: int = 16000,
        segment_length: float = 4.0,
        is_train: bool = True,
        target_doa: float = 90.0,  # Fixed target DOA (perpendicular to mic array)
        interference_doa: float = 40.0,  # Fixed interference DOA
        use_cache: bool = True,  # Enable/disable caching
        max_cache_size: int = 500,  # Max samples to cache (~2GB for 4s@16kHz stereo)
    ):
        self.data_dir = Path(data_dir)
        self.sample_rate = sample_rate
        self.segment_samples = int(segment_length * sample_rate)
        self.is_train = is_train
        self.target_doa = target_doa
        self.interference_doa = interference_doa
        
        # Caching settings
        self.use_cache = use_cache
        self.max_cache_size = max_cache_size
        self._cache = {}  # {idx: (clean_audio, noisy_audio)}
        self._cache_hits = 0
        self._cache_misses = 0
        
        # Find Clean and Noisy directories (case-insensitive)
        self.clean_dir = None
        self.noisy_dir = None
        
        for name in ['Clean', 'clean', 'CLEAN']:
            potential = self.data_dir / name
            if potential.exists():
                self.clean_dir = potential
                break
        
        for name in ['Noisy', 'noisy', 'NOISY']:
            potential = self.data_dir / name
            if potential.exists():
                self.noisy_dir = potential
                break
        
        # Load file lists
        if self.clean_dir is not None and self.clean_dir.exists():
            self.clean_files = sorted(list(self.clean_dir.glob("*.flac")))
        else:
            # Fallback: try to find clean files directly in data_dir
            self.clean_files = sorted(list(self.data_dir.glob("*.flac")))
        
        if self.noisy_dir is not None and self.noisy_dir.exists():
            self.noisy_files = sorted(list(self.noisy_dir.glob("*.flac")))
        else:
            # Fallback: use clean files as noisy (mono case)
            self.noisy_files = self.clean_files
        
        if len(self.clean_files) == 0:
            raise ValueError(f"No .flac files found in {data_dir}/Clean or {data_dir}")
        
        print(f"Found {len(self.clean_files)} clean files and {len(self.noisy_files)} noisy files in {data_dir}")
        print(f"Fixed DOA: target={self.target_doa}°, interference={self.interference_doa}°")
    
    def __len__(self) -> int:
        return len(self.clean_files)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        # Check cache first
        if self.use_cache and idx in self._cache:
            self._cache_hits += 1
            clean_audio, noisy_audio = self._cache[idx]
        else:
            self._cache_misses += 1
            clean_path = self.clean_files[idx]
            
            # Find corresponding noisy file by matching filename
            clean_stem = clean_path.stem
            noisy_path = None
            
            # Try to find matching noisy file
            for nf in self.noisy_files:
                if nf.stem == clean_stem or clean_stem in nf.stem or nf.stem in clean_stem:
                    noisy_path = nf
                    break
            
            # Fallback: use index-based matching
            if noisy_path is None and len(self.noisy_files) > idx:
                noisy_path = self.noisy_files[idx]
            elif noisy_path is None:
                noisy_path = clean_path
            
            # Load audio using soundfile
            clean_audio_np, sr = sf.read(clean_path, dtype='float32')
            noisy_audio_np, _ = sf.read(noisy_path, dtype='float32')
            
            # Convert to torch tensors
            clean_audio = torch.from_numpy(clean_audio_np.copy())
            noisy_audio = torch.from_numpy(noisy_audio_np.copy())
            
            # Cache if under limit
            if self.use_cache and len(self._cache) < self.max_cache_size:
                self._cache[idx] = (clean_audio.clone(), noisy_audio.clone())
        
        # Ensure correct shape: [channels, time]
        if clean_audio.dim() == 1:
            clean_audio = clean_audio.unsqueeze(0)
        elif clean_audio.dim() == 2 and clean_audio.shape[0] > clean_audio.shape[1]:
            clean_audio = clean_audio.T
        
        if noisy_audio.dim() == 1:
            noisy_audio = noisy_audio.unsqueeze(0)
        elif noisy_audio.dim() == 2 and noisy_audio.shape[0] > noisy_audio.shape[1]:
            noisy_audio = noisy_audio.T
        
        # Ensure both have same length (use minimum)
        min_len = min(clean_audio.shape[-1], noisy_audio.shape[-1])
        clean_audio = clean_audio[..., :min_len]
        noisy_audio = noisy_audio[..., :min_len]
        
        # Handle segment length - process to exact segment_samples
        num_samples = noisy_audio.shape[-1]
        
        if num_samples < self.segment_samples:
            # Pad with zeros to fill
            pad_len = self.segment_samples - num_samples
            noisy_audio = torch.nn.functional.pad(noisy_audio, (0, pad_len), mode='constant', value=0)
            clean_audio = torch.nn.functional.pad(clean_audio, (0, pad_len), mode='constant', value=0)
        elif num_samples > self.segment_samples:
            if self.is_train:
                # Random crop for training
                start = random.randint(0, num_samples - self.segment_samples)
            else:
                # Center crop for validation
                start = (num_samples - self.segment_samples) // 2
            noisy_audio = noisy_audio[..., start:start + self.segment_samples]
            clean_audio = clean_audio[..., start:start + self.segment_samples]
        
        # Make tensors contiguous (fixes collation issues)
        noisy_audio = noisy_audio.contiguous()
        clean_audio = clean_audio.contiguous()
        
        # Return with FIXED DOA values (not parsed from filename)
        # Target DOA = 90° (perpendicular to mic array, center axis)
        # The model will use this to steer the beamformer towards the target
        return {
            'mic': noisy_audio,  # [C, T] - multi-channel noisy input
            'clean': clean_audio[0:1],  # [1, T] - target speaker (mono)
            'doa': torch.tensor([self.target_doa], dtype=torch.float32),  # Fixed at 90°
            'width': torch.tensor([0.0], dtype=torch.float32),  # Beam width (optional)
        }


# ============================================================================
# Data Module
# ============================================================================

class AudioDataModule(pl.LightningDataModule):
    """PyTorch Lightning DataModule for audio data."""
    
    def __init__(
        self,
        train_dir: str,
        val_dir: str,
        test_dir: Optional[str] = None,
        sample_rate: int = 16000,
        segment_length: float = 4.0,
        batch_size: int = 4,
        num_workers: int = 4
    ):
        super().__init__()
        self.train_dir = train_dir
        self.val_dir = val_dir
        self.test_dir = test_dir
        self.sample_rate = sample_rate
        self.segment_length = segment_length
        self.batch_size = batch_size
        self.num_workers = num_workers
    
    def setup(self, stage: Optional[str] = None):
        if stage == 'fit' or stage is None:
            self.train_dataset = AudioDataset(
                self.train_dir, self.sample_rate, self.segment_length, is_train=True
            )
            self.val_dataset = AudioDataset(
                self.val_dir, self.sample_rate, self.segment_length, is_train=False
            )
        
        if stage == 'test' or stage is None:
            if self.test_dir:
                self.test_dataset = AudioDataset(
                    self.test_dir, self.sample_rate, self.segment_length, is_train=False
                )
    
    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
            drop_last=True,
            persistent_workers=self.num_workers > 0
        )
    
    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=self.num_workers > 0
        )
    
    def test_dataloader(self):
        if hasattr(self, 'test_dataset'):
            return DataLoader(
                self.test_dataset,
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=self.num_workers,
                pin_memory=True,
                persistent_workers=self.num_workers > 0
            )
        return None


# ============================================================================
# Lightning Module
# ============================================================================

class EnhancedTSEModule(pl.LightningModule):
    """
    PyTorch Lightning Module for Enhanced Target Speaker Extraction.
    
    Features:
    - Global Spectral-Attention (GSA) for spatial aliasing mitigation
    - Spatial Contrastive Regularization (SCR)
    - Gradient checkpointing support
    - Mixed precision training
    """
    
    def __init__(
        self,
        # Model config
        dim_input: int = 4,  # 2 * num_mics (real + imag) - for 2-channel mic input
        dim_output: int = 2,  # real + imag for mask
        dim_hidden: int = 192,
        dim_ffn: int = 192,
        dim_squeeze: int = 8,  # Squeeze dimension for SpatialNet layers
        num_layers: int = 8,
        num_heads: int = 2,
        # GSA config
        use_gsa: bool = True,
        gsa_heads: int = 4,
        # SCR config
        use_scr: bool = True,
        lambda_contra: float = 0.1,
        scr_frequency: int = 1,  # Run SCR every N steps (1=every step, 4=every 4th step)
        # Loss config
        lambda_si_sdr: float = 1.0,
        # STFT config
        n_fft: int = 256,
        hop_length: int = 128,
        sample_rate: int = 8000,
        # Training config
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-5,
        use_checkpointing: bool = True,
    ):
        super().__init__()
        self.save_hyperparameters()
        
        # Calculate number of frequency bins
        num_freqs = n_fft // 2 + 1
        
        # Import model and loss
        from enhanced_dsenet import EnhancedDSENet
        from models.io.loss import EnhancedTSELoss
        from models.io.stft import STFT
        from models.io.norm import Norm
        
        # Build model
        self.model = EnhancedDSENet(
            dim_input=dim_input,
            dim_output=dim_output,
            dim_squeeze=dim_squeeze,
            num_layers=num_layers,
            num_freqs=num_freqs,
            dim_hidden=dim_hidden,
            dim_ffn=dim_ffn,
            num_heads=num_heads,
            use_gsa=use_gsa,
            gsa_heads=gsa_heads,
            use_checkpointing=use_checkpointing,
        )
        
        # STFT
        self.stft = STFT(n_fft=n_fft, n_hop=hop_length)
        
        # Loss
        self.loss_fn = EnhancedTSELoss(
            lambda_si_sdr=lambda_si_sdr,
            lambda_contra=lambda_contra,
        )
        
        # Normalization
        self.norm = Norm('utterance')
        
        # Config
        self.use_scr = use_scr
        self.scr_frequency = scr_frequency
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
    
    def forward(self, mic: torch.Tensor, doa: torch.Tensor, width: Optional[torch.Tensor] = None):
        """
        Forward pass.
        
        Args:
            mic: [B, C, T] multi-channel audio
            doa: [B, 1] direction of arrival in degrees (90° for target)
            width: [B, 1] optional beam width
        
        Returns:
            estimated: [B, 1, T] estimated clean audio
            bottleneck: [B, H//2] bottleneck features for SCR
        """
        B = mic.shape[0]
        
        # Handle width - default to zeros if None
        if width is None:
            width = torch.zeros(B, 1, device=mic.device, dtype=mic.dtype)
        
        # STFT: [B, C, T] -> [B, C, F, T_frames] complex, original_len
        X, original_len = self.stft.stft(mic)
        
        # Normalize
        X_norm, norm_factor = self.norm.norm(X, ref_channel=0)
        
        # Convert complex to real/imag concatenated: [B, C, F, T] -> [B, F, T, 2C]
        # The model expects [B, F, T, 2C] where 2C = 2 * num_channels (real + imag)
        X_real = X_norm.real  # [B, C, F, T]
        X_imag = X_norm.imag  # [B, C, F, T]
        X_concat = torch.cat([X_real, X_imag], dim=1)  # [B, 2C, F, T]
        X_input = X_concat.permute(0, 2, 3, 1)  # [B, F, T, 2C]
        
        # Model forward - always get bottleneck for SCR
        Y_hat, bottleneck = self.model(X_input, doa, width, return_bottleneck=True)
        # Y_hat: [B, F, T, 2] (real, imag output)
        
        # Convert output back to complex: [B, F, T, 2] -> [B, 1, F, T] complex
        Y_complex = torch.complex(Y_hat[..., 0], Y_hat[..., 1])  # [B, F, T]
        Y_complex = Y_complex.unsqueeze(1)  # [B, 1, F, T]
        
        # Denormalize
        Y_complex = self.norm.inorm(Y_complex, norm_factor)
        
        # iSTFT: [B, 1, F, T] -> [B, 1, T_original]
        estimated = self.stft.istft(Y_complex, original_len)
        
        return estimated, bottleneck
    
    def _shared_step(self, batch: Dict[str, torch.Tensor], stage: str, batch_idx: int = 0):
        """Shared step for train/val/test."""
        mic = batch['mic']
        clean = batch['clean']
        doa = batch['doa']
        width = batch.get('width', None)
        
        # Forward pass for target
        estimated, z_target = self(mic, doa, width)
        
        # Match lengths
        min_len = min(estimated.shape[-1], clean.shape[-1])
        estimated = estimated[..., :min_len]
        clean = clean[..., :min_len]
        
        # Compute loss
        # SCR runs every scr_frequency steps to reduce compute overhead (2x forward pass)
        run_scr = (self.use_scr and stage == 'train' and 
                   batch_idx % self.scr_frequency == 0)
        
        if run_scr:
            # Use FIXED interference DOA = 40° (as per microphone array setup)
            # Target is at 90° (perpendicular), interference is at 40°
            doa_int = torch.full_like(doa, 40.0)
            
            # Forward pass for interference (this is the expensive 2nd pass)
            _, z_interference = self(mic, doa_int, width)
            
            loss, loss_dict = self.loss_fn(
                estimated, clean, 
                z_target=z_target, 
                z_interference=z_interference
            )
        else:
            loss, loss_dict = self.loss_fn(estimated, clean)
        
        # Log metrics
        for key, value in loss_dict.items():
            self.log(f'{stage}/{key}', value, on_step=(stage == 'train'), 
                     on_epoch=True, prog_bar=(key in ['loss', 'si_sdr']), batch_size=mic.shape[0])
        
        # Extra test-set metrics (averaged over all samples via epoch aggregation)
        if stage == 'test':
            from models.utils.metrics import compute_pesq, compute_stoi

            # Prefer the active datamodule sample rate (evaluation-time setting),
            # then fall back to checkpoint hyperparameters.
            sr = None
            try:
                dm = getattr(getattr(self, 'trainer', None), 'datamodule', None)
                if dm is not None:
                    sr = getattr(dm, 'sample_rate', None)
            except Exception:
                sr = None
            if sr is None:
                sr = getattr(getattr(self, 'hparams', object()), 'sample_rate', 16000)
            sr = int(sr)

            preds = estimated.squeeze(1)
            target = clean.squeeze(1)

            # STOI
            try:
                stoi_vals = compute_stoi(preds, target, sample_rate=sr)
                finite = torch.isfinite(stoi_vals)
                valid = int(finite.sum().item())
                self.log('test/stoi_n', mic.new_tensor(valid), on_step=False, on_epoch=True, reduce_fx='sum')
                if valid > 0:
                    self.log(
                        'test/stoi',
                        float(stoi_vals[finite].mean().item()),
                        on_step=False,
                        on_epoch=True,
                        prog_bar=True,
                        batch_size=valid,
                    )
            except Exception as e:
                if batch_idx == 0:
                    print(
                        "[WARN] STOI not computed. Install deps (`pip install pystoi`) or use compatible "
                        f"torchmetrics. Error: {e}"
                    )
                self.log('test/stoi_n', mic.new_tensor(0), on_step=False, on_epoch=True, reduce_fx='sum')
                if batch_idx == 0:
                    self.log('test/stoi', float('nan'), on_step=False, on_epoch=True, prog_bar=True, batch_size=1)

            # PESQ
            try:
                pesq_vals = compute_pesq(preds, target, sample_rate=sr)
                finite = torch.isfinite(pesq_vals)
                valid = int(finite.sum().item())
                self.log('test/pesq_n', mic.new_tensor(valid), on_step=False, on_epoch=True, reduce_fx='sum')
                if valid > 0:
                    self.log(
                        'test/pesq',
                        float(pesq_vals[finite].mean().item()),
                        on_step=False,
                        on_epoch=True,
                        prog_bar=True,
                        batch_size=valid,
                    )
            except Exception as e:
                if batch_idx == 0:
                    print(
                        "[WARN] PESQ not computed. Install deps (`pip install pesq`) and ensure sample_rate "
                        f"is 8000 or 16000. Error: {e}"
                    )
                self.log('test/pesq_n', mic.new_tensor(0), on_step=False, on_epoch=True, reduce_fx='sum')
                if batch_idx == 0:
                    self.log('test/pesq', float('nan'), on_step=False, on_epoch=True, prog_bar=True, batch_size=1)
        
        return loss
    
    def training_step(self, batch, batch_idx):
        return self._shared_step(batch, 'train', batch_idx)
    
    def validation_step(self, batch, batch_idx):
        return self._shared_step(batch, 'val', batch_idx)
    
    def test_step(self, batch, batch_idx):
        return self._shared_step(batch, 'test', batch_idx)
    
    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay
        )
        
        # Use CosineAnnealingWarmRestarts for better stability with warmup-like behavior
        # This provides gradual warm-up and cyclical learning rate decay
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer,
            T_0=10,  # Restart every 10 epochs
            T_mult=2,  # Double the restart period after each restart
            eta_min=1e-6,
        )
        
        return {
            'optimizer': optimizer,
            'lr_scheduler': {
                'scheduler': scheduler,
                'interval': 'epoch',
                'frequency': 1
            }
        }


# ============================================================================
# Custom Callbacks
# ============================================================================

class GradientAccumulationCallback(Callback):
    """Logs effective batch size with gradient accumulation."""
    
    def on_train_start(self, trainer, pl_module):
        effective_batch = trainer.accumulate_grad_batches * trainer.datamodule.batch_size
        print(f"Effective batch size: {effective_batch} "
              f"(micro-batch={trainer.datamodule.batch_size}, "
              f"accumulation={trainer.accumulate_grad_batches})")


class MemoryMonitorCallback(Callback):
    """Monitors GPU memory usage during training."""
    
    def __init__(self, log_every_n_steps: int = 100):
        self.log_every_n_steps = log_every_n_steps
    
    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if batch_idx % self.log_every_n_steps == 0 and torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated() / 1024**3
            reserved = torch.cuda.memory_reserved() / 1024**3
            pl_module.log('memory/allocated_gb', allocated, on_step=True, on_epoch=False)
            pl_module.log('memory/reserved_gb', reserved, on_step=True, on_epoch=False)


class BestModelCallback(Callback):
    """Tracks and logs best metrics."""
    
    def __init__(self):
        self.best_loss = float('inf')
        self.best_si_sdr = float('-inf')
    
    def on_validation_epoch_end(self, trainer, pl_module):
        metrics = trainer.callback_metrics
        
        current_loss = metrics.get('val/loss', float('inf'))
        current_si_sdr = metrics.get('val/si_sdr', float('-inf'))
        
        if isinstance(current_loss, torch.Tensor):
            current_loss = current_loss.item()
        if isinstance(current_si_sdr, torch.Tensor):
            current_si_sdr = current_si_sdr.item()
        
        if current_loss < self.best_loss:
            self.best_loss = current_loss
            pl_module.log('best/loss', self.best_loss)
        
        if current_si_sdr > self.best_si_sdr:
            self.best_si_sdr = current_si_sdr
            pl_module.log('best/si_sdr', self.best_si_sdr)


def get_callbacks(exp_dir: str, patience: int = 15, checkpoint_every_n_steps: int = 500) -> List[Callback]:
    """
    Create standard callbacks for training.
    
    Args:
        exp_dir: Experiment directory
        patience: Early stopping patience
        checkpoint_every_n_steps: Save checkpoint every N training steps for mid-epoch recovery
    """
    
    checkpoint_dir = Path(exp_dir) / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    callbacks = [
        # Best model by validation loss
        ModelCheckpoint(
            dirpath=str(checkpoint_dir),
            filename='best_loss_{epoch:02d}_{val/loss:.4f}',
            monitor='val/loss',
            mode='min',
            save_top_k=3,
            save_last=True,
            verbose=True
        ),
        # Best model by SI-SDR
        ModelCheckpoint(
            dirpath=str(checkpoint_dir),
            filename='best_sisdr_{epoch:02d}_{val/si_sdr:.4f}',
            monitor='val/si_sdr',
            mode='max',
            save_top_k=3,
            verbose=True
        ),
        # Step-based checkpoint for mid-epoch recovery (saves periodically)
        # Using train/loss as monitor with save_top_k=10 to ensure checkpoints are reliably saved
        # This keeps the last 10 step checkpoints (~2000 steps of coverage at default 200 step interval)
        ModelCheckpoint(
            dirpath=str(checkpoint_dir),
            filename='step_{step:08d}_{epoch:02d}',
            monitor='train/loss',  # Required for reliable saving
            mode='min',
            every_n_train_steps=checkpoint_every_n_steps,
            save_top_k=10,  # Keep last 10 step checkpoints
            save_last=False,  # Already saved by best_loss checkpoint
            verbose=True,  # Log when saving for visibility
            save_on_train_epoch_end=False,  # Only save on step intervals
        ),
        EarlyStopping(
            monitor='val/loss',
            patience=patience,
            mode='min',
            verbose=True
        ),
        LearningRateMonitor(logging_interval='epoch'),
        RichProgressBar(),
        GradientAccumulationCallback(),
        MemoryMonitorCallback(log_every_n_steps=100),
        BestModelCallback(),
    ]
    
    return callbacks


# ============================================================================
# Main
# ============================================================================

if __name__ == '__main__':
    # Quick test
    print("Testing AudioDataset...")
    
    # Create dummy data directory structure
    test_dir = Path('/tmp/test_audio_data')
    clean_dir = test_dir / 'clean'
    mic_dir = test_dir / 'mic'
    clean_dir.mkdir(parents=True, exist_ok=True)
    mic_dir.mkdir(parents=True, exist_ok=True)
    
    # Create dummy audio files
    sr = 8000
    duration = 4.0
    n_samples = int(sr * duration)
    
    for i in range(3):
        clean_audio = np.random.randn(n_samples).astype(np.float32) * 0.1
        mic_audio = np.random.randn(3, n_samples).astype(np.float32) * 0.1
        
        sf.write(clean_dir / f'clean_file{i}_doa{i*30}_spk1.flac', clean_audio, sr)
        sf.write(mic_dir / f'mic_file{i}_doa{i*30}_3mic.flac', mic_audio.T, sr)
    
    # Test dataset
    dataset = AudioDataset(str(test_dir), sample_rate=sr, segment_length=duration)
    sample = dataset[0]
    
    print(f"  mic shape: {sample['mic'].shape}")
    print(f"  clean shape: {sample['clean'].shape}")
    print(f"  doa: {sample['doa']}")
    print(f"  width: {sample['width']}")
    
    print("\nTrainer module ready!")
