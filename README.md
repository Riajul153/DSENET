# DSENet / Enhanced-DSENet (PyTorch + ONNX)

This repository contains an implementation of **DSENet-style DOA-guided target speech extraction** along with an *enhanced* variant (optional **GSA** and **SCR**), plus utilities for training, inference, ONNX export, and ONNX evaluation.

The overall design follows the end-to-end DOA-guided extraction framework proposed by Jing *et al.* (see citation below), and our enhancements were developed in the context of **IEEE Signal Processing Cup 2026 (Phase-2)** experiments.

---

## Reference paper (please cite)

This codebase is based on the DSENet formulation introduced in:

- **K. Jing, W. Zhang, and Y. Gao**, *“End-to-End DOA-Guided Speech Extraction in Noisy Multi-Talker Scenarios,”* INTERSPEECH 2025.  
  arXiv: https://arxiv.org/abs/2507.20926

If you use this repository, please cite the original paper:

```bibtex
@misc{jing2025dsenet,
  title={End-to-End DOA-Guided Speech Extraction in Noisy Multi-Talker Scenarios},
  author={Jing, Kangqi and Zhang, Wenbin and Gao, Yu},
  year={2025},
  eprint={2507.20926},
  archivePrefix={arXiv},
  primaryClass={eess.AS}
}
```

---

## What is included

- PyTorch model + training pipeline (baseline + enhanced variants)
- Single-file inference script
- ONNX export script
- ONNX evaluation script (SI-SDR, OSINR, PESQ/STOI; add ViSQOL if enabled in your local metrics setup)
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

---

## Environment setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

For GPU ONNX inference, install a CUDA-compatible ONNX Runtime build:

```bash
pip install onnxruntime-gpu
```

---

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

---

## PyTorch inference (single file)

```bash
python enhanced_dsenet/run_inference.py \
  --ckpt checkpoints/Reverberant/DSENET_base/si_sdr=12.0748.ckpt \
  --input Dataset/Audio_Dataset/Test/Noisy/example.wav \
  --output outputs/example_enhanced.wav \
  --doa 90 \
  --device cuda
```

---

## Export checkpoint to ONNX

```bash
python export_dsenet_onnx.py \
  --ckpt checkpoints/Reverberant/DSENET_base/si_sdr=12.0748.ckpt \
  --output models/dsenet_reverb_dynamic.onnx \
  --dynamic_batch \
  --dynamic_time
```

---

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

---

## Notes

- Input to inference must be the **noisy/mixed microphone signal**, not clean target speech.
- If your modified reverberant checkpoint is different, place it under `checkpoints/Reverberant/DSENET_modified/` and update commands.

---

## Team and contributions

### Core team (Team Nyquist)
All team members contributed to the end-to-end pipeline—data preparation, model development, experiments, ONNX export checks, and the final paper/report.

- **Riajul Karim Chowdhury** (ID: 2006153) — riajulkarimchowdhury712@gmail.com
- **Fariha Anjum Oshin** (ID: 2106009) — farihaoshin10@gmail.com
- **Wahi Farhan Hoque** (ID: 2106100) — wahihoque@gmail.com
- **Mahafuza Maisha** (ID: 2106143) — alexfriedman748@gmail.com
- **Sumayea Sultana** (ID: 2106099) — sumayeasultana2003@gmail.com
- **Md Abu Saleh Akib** (ID: 2106007) — asaub2019@gmail.com
- **Zarifa Tabassum** (ID: 2106052) — zarifatabassum49@gmail.com
- **Md. Nagib Mahfuz** (ID: 2006166) — 2006166@eee.buet.ac.bd
- **Md.Symria Raihan** (ID: 2006133) — mssymriaraihan@gmail.com

### Supervision / mentorship
- **Supervisor:** Dr. Mohammad Ariful Haque — arifulhoque@eee.buet.ac.bd — https://eee.buet.ac.bd/people/faculty/dmarh
- **Tutor:** Aye Thein Maung — ayetheinmaung32@gmail.com
