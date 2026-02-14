#!/usr/bin/env python3
"""
Evaluate an Enhanced DSENet checkpoint on a test dataset.

This repo's `run_training.py` runs `trainer.test()` only after training. This script
lets you run test-time evaluation directly from a `.ckpt` checkpoint.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Enhanced DSENet checkpoint")

    parser.add_argument(
        "--ckpt",
        type=str,
        required=True,
        help="Path to a PyTorch Lightning .ckpt checkpoint",
    )
    parser.add_argument(
        "--test_dir",
        type=str,
        required=True,
        help="Test dataset directory (expects Clean/ and Noisy/ with .flac files)",
    )

    parser.add_argument("--batch_size", type=int, default=1, help="Test batch size (default: 1)")
    parser.add_argument(
        "--num_workers",
        type=int,
        default=0,
        help="DataLoader workers (default: 0 for Windows safety)",
    )
    parser.add_argument(
        "--segment_length",
        type=float,
        default=4.0,
        help="Segment length in seconds (default: 4.0; test uses center-crop/pad)",
    )
    parser.add_argument(
        "--sample_rate",
        type=int,
        default=None,
        help="Audio sample rate. If omitted, tries to use the value stored in the checkpoint.",
    )
    parser.add_argument(
        "--precision",
        type=str,
        default=None,
        choices=["32", "16-mixed", "bf16-mixed"],
        help="Override Lightning precision. Default: 16-mixed on CUDA else 32.",
    )

    return parser.parse_args()


def _validate_test_dir(test_dir: Path) -> None:
    if not test_dir.exists():
        raise FileNotFoundError(f"test_dir does not exist: {test_dir}")

    clean_dir = None
    noisy_dir = None

    for name in ["Clean", "clean", "CLEAN"]:
        candidate = test_dir / name
        if candidate.exists():
            clean_dir = candidate
            break

    for name in ["Noisy", "noisy", "NOISY"]:
        candidate = test_dir / name
        if candidate.exists():
            noisy_dir = candidate
            break

    if clean_dir is None:
        raise FileNotFoundError(f"Missing Clean/ folder under: {test_dir}")
    if noisy_dir is None:
        raise FileNotFoundError(f"Missing Noisy/ folder under: {test_dir}")


def main() -> int:
    args = _parse_args()

    ckpt_path = Path(args.ckpt).expanduser().resolve()
    test_dir = Path(args.test_dir).expanduser().resolve()

    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    _validate_test_dir(test_dir)

    # Match `run_training.py` import behavior: add this folder to sys.path
    # so `trainer.py` can import `enhanced_dsenet.py` as a module.
    sys.path.insert(0, str(Path(__file__).parent))

    import pytorch_lightning as pl
    import torch

    from trainer import AudioDataModule, EnhancedTSEModule

    # Enable Tensor Core optimization for RTX 30xx etc.
    torch.set_float32_matmul_precision("medium")

    model = EnhancedTSEModule.load_from_checkpoint(str(ckpt_path), map_location="cpu")

    sample_rate = args.sample_rate
    if sample_rate is None:
        sample_rate = getattr(getattr(model, "hparams", object()), "sample_rate", None)
    if sample_rate is None:
        sample_rate = 16000

    precision = args.precision
    if precision is None:
        precision = "16-mixed" if torch.cuda.is_available() else "32"

    data_module = AudioDataModule(
        train_dir=str(test_dir),
        val_dir=str(test_dir),
        test_dir=str(test_dir),
        sample_rate=int(sample_rate),
        segment_length=float(args.segment_length),
        batch_size=int(args.batch_size),
        num_workers=int(args.num_workers),
    )

    trainer = pl.Trainer(
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        precision=precision,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=True,
    )

    results = trainer.test(model=model, datamodule=data_module)
    if results:
        print("\nTest metrics:")
        for key, value in results[0].items():
            print(f"  {key}: {value}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

