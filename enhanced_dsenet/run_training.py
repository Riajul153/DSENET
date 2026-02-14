#!/usr/bin/env python3
"""
Enhanced DSENet Training Script

Resource-Constrained Training Strategy:
- Gradient Accumulation: Micro-batch=1, accumulation=16 (effective batch=16)
- Automatic Mixed Precision (AMP): FP16 for ~50% memory reduction
- Gradient Checkpointing: ~60% memory reduction

Usage:
    python run_training.py \
        --train_dir Dataset/Audio_Dataset/Train \
        --val_dir Dataset/Audio_Dataset/Validation \
        --test_dir Dataset/Audio_Dataset/Test \
        --exp_name my_experiment \
        --max_epochs 100

Ablation:
    python run_training.py --train_dir ... --val_dir ... --no_gsa  # Without GSA
    python run_training.py --train_dir ... --val_dir ... --no_scr  # Without SCR
"""

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

import torch
import pytorch_lightning as pl
from pytorch_lightning.loggers import TensorBoardLogger, CSVLogger
import glob

# Enable Tensor Core optimization for RTX 3060 and similar GPUs
torch.set_float32_matmul_precision('medium')

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent))

from trainer import EnhancedTSEModule, AudioDataModule, get_callbacks


def parse_args():
    parser = argparse.ArgumentParser(
        description='Enhanced DSENet Training for Target Speaker Extraction'
    )
    
    # Data arguments
    parser.add_argument('--train_dir', type=str, required=True,
                        help='Training data directory')
    parser.add_argument('--val_dir', type=str, required=True,
                        help='Validation data directory')
    parser.add_argument('--test_dir', type=str, default=None,
                        help='Test data directory (optional)')
    parser.add_argument('--sample_rate', type=int, default=16000,
                        help='Audio sample rate (default: 8000)')
    parser.add_argument('--segment_length', type=float, default=4.0,
                        help='Audio segment length in seconds (default: 4.0)')
    
    # Model arguments
    parser.add_argument('--dim_input', type=int, default=4,
                        help='Input dimension (2 * num_mics for real+imag) (default: 4 for 2-channel)')
    parser.add_argument('--dim_output', type=int, default=2,
                        help='Output dimension (default: 2)')
    parser.add_argument('--dim_hidden', type=int, default=192,
                        help='Hidden dimension (default: 192)')
    parser.add_argument('--dim_ffn', type=int, default=192,
                        help='FFN dimension (default: 192)')
    parser.add_argument('--num_layers', type=int, default=8,
                        help='Number of layers (default: 8)')
    parser.add_argument('--num_heads', type=int, default=2,
                        help='Number of attention heads (default: 2)')
    
    # GSA arguments
    parser.add_argument('--no_gsa', action='store_true',
                        help='Disable Global Spectral-Attention')
    parser.add_argument('--gsa_heads', type=int, default=4,
                        help='Number of GSA heads (default: 4)')
    
    # SCR arguments
    parser.add_argument('--no_scr', action='store_true',
                        help='Disable Spatial Contrastive Regularization')
    parser.add_argument('--lambda_contra', type=float, default=0.1,
                        help='Contrastive loss weight (default: 0.1)')
    parser.add_argument('--scr_frequency', type=int, default=4,
                        help='Run SCR every N steps (default: 4, reduces overhead)')
    
    # Loss arguments
    parser.add_argument('--lambda_si_sdr', type=float, default=1.0,
                        help='SI-SDR loss weight (default: 1.0)')
    
    # STFT arguments
    parser.add_argument('--n_fft', type=int, default=256,
                        help='FFT size (default: 256)')
    parser.add_argument('--hop_length', type=int, default=128,
                        help='Hop length (default: 128)')
    
    # Training arguments
    parser.add_argument('--batch_size', type=int, default=4,
                        help='Micro-batch size (default: 1)')
    parser.add_argument('--accum_grad', type=int, default=16,
                        help='Gradient accumulation steps (default: 16)')
    parser.add_argument('--lr', type=float, default=1e-3,
                        help='Learning rate (default: 1e-3)')
    parser.add_argument('--weight_decay', type=float, default=1e-5,
                        help='Weight decay (default: 1e-5)')
    parser.add_argument('--max_epochs', type=int, default=100,
                        help='Maximum epochs (default: 100)')
    parser.add_argument('--patience', type=int, default=15,
                        help='Early stopping patience (default: 15)')
    parser.add_argument('--gradient_clip', type=float, default=1.0,
                        help='Gradient clipping value (default: 1.0)')
    
    # Resource arguments
    parser.add_argument('--precision', type=str, default='16-mixed',
                        choices=['32', '16-mixed', 'bf16-mixed'],
                        help='Training precision (default: 16-mixed)')
    parser.add_argument('--no_checkpointing', action='store_true',
                        help='Disable gradient checkpointing')
    parser.add_argument('--num_workers', type=int, default=2,
                        help='DataLoader workers (default: 4)')
    parser.add_argument('--checkpoint_steps', type=int, default=200,
                        help='Save checkpoint every N steps for mid-epoch recovery (default: 200)')
    
    # Experiment arguments
    parser.add_argument('--exp_name', type=str, default='enhanced_dsenet',
                        help='Experiment name (default: enhanced_dsenet)')
    parser.add_argument('--exp_dir', type=str, default='experiments',
                        help='Experiments directory (default: experiments)')
    parser.add_argument('--resume_from', type=str, default=None,
                        help='Resume from checkpoint')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed (default: 42)')
    parser.add_argument('--auto_resume', action='store_true',
                        help='Automatically resume from latest checkpoint')
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    # Set seed
    pl.seed_everything(args.seed)
    
    # Create experiment directory
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    exp_dir = Path(args.exp_dir) / args.exp_name / timestamp
    exp_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print("Enhanced DSENet Training")
    print("=" * 60)
    print(f"Experiment: {args.exp_name}")
    print(f"Directory: {exp_dir}")
    print(f"GSA enabled: {not args.no_gsa}")
    print(f"SCR enabled: {not args.no_scr}")
    print(f"Gradient checkpointing: {not args.no_checkpointing}")
    print(f"Precision: {args.precision}")
    print(f"Effective batch size: {args.batch_size * args.accum_grad}")
    print(f"SCR frequency: every {args.scr_frequency} steps")
    print(f"Checkpoint steps: {args.checkpoint_steps}")
    print("=" * 60)
    
    # Create data module
    data_module = AudioDataModule(
        train_dir=args.train_dir,
        val_dir=args.val_dir,
        test_dir=args.test_dir,
        sample_rate=args.sample_rate,
        segment_length=args.segment_length,
        batch_size=args.batch_size,
        num_workers=args.num_workers
    )
    
    # Create model
    model = EnhancedTSEModule(
        dim_input=args.dim_input,
        dim_output=args.dim_output,
        dim_hidden=args.dim_hidden,
        dim_ffn=args.dim_ffn,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        use_gsa=not args.no_gsa,
        gsa_heads=args.gsa_heads,
        use_scr=not args.no_scr,
        lambda_contra=args.lambda_contra,
        scr_frequency=args.scr_frequency,
        lambda_si_sdr=args.lambda_si_sdr,
        n_fft=args.n_fft,
        hop_length=args.hop_length,
        sample_rate=args.sample_rate,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        use_checkpointing=not args.no_checkpointing,
    )
    
    # Create loggers
    loggers = [
        TensorBoardLogger(str(exp_dir), name='tensorboard'),
        CSVLogger(str(exp_dir), name='csv_logs'),
    ]
    
    # Create callbacks
    callbacks = get_callbacks(
        str(exp_dir), 
        patience=args.patience,
        checkpoint_every_n_steps=args.checkpoint_steps
    )
    
    # Auto-resume: find latest checkpoint
    resume_path = args.resume_from
    if args.auto_resume and resume_path is None:
        checkpoint_dir = exp_dir / "checkpoints"
        if checkpoint_dir.exists():
            # Look for step checkpoints first (most recent state), then last.ckpt
            step_ckpts = sorted(glob.glob(str(checkpoint_dir / "step_*.ckpt")))
            if step_ckpts:
                resume_path = step_ckpts[-1]  # Latest step checkpoint
                print(f"Auto-resuming from step checkpoint: {resume_path}")
            elif (checkpoint_dir / "last.ckpt").exists():
                resume_path = str(checkpoint_dir / "last.ckpt")
                print(f"Auto-resuming from last checkpoint: {resume_path}")
    
    # Create trainer
    trainer = pl.Trainer(
        default_root_dir=str(exp_dir),
        max_epochs=args.max_epochs,
        accelerator='gpu' if torch.cuda.is_available() else 'cpu',
        devices=1,
        precision=args.precision,
        accumulate_grad_batches=args.accum_grad,
        gradient_clip_val=args.gradient_clip,
        callbacks=callbacks,
        logger=loggers,
        log_every_n_steps=10,
        enable_progress_bar=True,
        enable_model_summary=True,
    )
    
    # Train
    print("\nStarting training...")
    if resume_path:
        print(f"Resuming from: {resume_path}")
    trainer.fit(
        model,
        datamodule=data_module,
        ckpt_path=resume_path
    )
    
    # Test if test data provided
    if args.test_dir:
        print("\nRunning test evaluation...")
        trainer.test(model, datamodule=data_module)
    
    print(f"\nTraining complete! Results saved to: {exp_dir}")


if __name__ == '__main__':
    main()
