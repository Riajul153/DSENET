# DSENET (PyTorch + ONNX)

This repository contains the Enhanced DSENET codebase for training, inference, ONNX export, and ONNX evaluation.

## What is included

- PyTorch model + training pipeline
- Single-file inference script
- ONNX export script
- ONNX evaluation script (SI-SDR, OSINR, PESQ, STOI)
- Pretrained checkpoints organized by condition

## Repository layout

```text
DSENET_repo/
  enhanced_dsenet/
    enhanced_dsenet.py
    trainer.py
    run_training.py
    run_inference.py
    run_evaluation.py
    run_pair_metrics.py
    models/
  checkpoints/
    Anechoic/
      DSENET_base/
        si_sdr=13.6986.ckpt
    Reverberant/
      DSENET_base/
        si_sdr=12.0748.ckpt
      DSENET_modified/
        si_sdr=12.6674.ckpt
  export_dsenet_onnx.py
  eval_onnx_metrics.py
  requirements.txt
```

## Environment setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

For GPU ONNX inference, install CUDA-compatible ONNX Runtime build:

```bash
pip install onnxruntime-gpu
```

## Training from scratch

Run from repo root:

```bash
python enhanced_dsenet/run_training.py \
  --train_dir Dataset/Audio_Dataset/Train \
  --val_dir Dataset/Audio_Dataset/Validation \
  --test_dir Dataset/Audio_Dataset/Test \
  --sample_rate 16000 \
  --exp_name dsenet_run \
  --max_epochs 100 \
  --precision 16-mixed
```

### Enable/disable SCR and GSA using CLI flags

Default behavior: both **GSA** and **SCR** are enabled.

- Disable GSA only:

```bash
python enhanced_dsenet/run_training.py --train_dir ... --val_dir ... --no_gsa
```

- Disable SCR only:

```bash
python enhanced_dsenet/run_training.py --train_dir ... --val_dir ... --no_scr
```

- Disable both (baseline):

```bash
python enhanced_dsenet/run_training.py --train_dir ... --val_dir ... --no_gsa --no_scr
```

Relevant knobs:

- `--gsa_heads 4`
- `--lambda_contra 0.1`
- `--scr_frequency 4`

## PyTorch inference (single file)

```bash
python enhanced_dsenet/run_inference.py \
  --ckpt checkpoints/Reverberant/DSENET_base/si_sdr=12.0748.ckpt \
  --input Dataset/Audio_Dataset/Test/Noisy/example.wav \
  --output outputs/example_enhanced.wav \
  --doa 90 \
  --device cuda
```

## Export checkpoint to ONNX

```bash
python export_dsenet_onnx.py \
  --ckpt checkpoints/Reverberant/DSENET_base/si_sdr=12.0748.ckpt \
  --output models/dsenet_reverb_dynamic.onnx \
  --dynamic_batch \
  --dynamic_time
```

## Evaluate ONNX model on test set

```bash
python eval_onnx_metrics.py \
  --onnx_model models/dsenet_reverb_dynamic.onnx \
  --test_dir Dataset/Audio_Dataset/Test \
  --output_dir eval_outputs/reverb \
  --prefer_cuda
```

Outputs:

- `metrics_progress.csv`
- `metrics_means.csv`
- `metrics_averages.txt`

## Notes

- Input to inference must be the noisy/mixed microphone signal, not clean target speech.
- If your modified reverberant checkpoint is different, place it under `checkpoints/Reverberant/DSENET_modified/` and update commands.
