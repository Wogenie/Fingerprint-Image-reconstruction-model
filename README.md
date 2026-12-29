# Fingerprint Reconstruction

This project trains a conditional Diffusion Transformer (DiT) model to reconstruct degraded or incomplete fingerprint images.

## Features

- Local TIFF/JPG/PNG fingerprint loading
- Subject-level train/validation splitting
- Conditional Diffusion Transformer training
- Degradation augmentation
- EMA model weights
- Resumeable checkpoints
- Deterministic inference

## Requirements

- Python 3.10–3.12
- PyTorch
- An NVIDIA GPU is recommended for practical training
- The packages in `requirements.txt`

## Dataset format

Local TIFF/JPG/PNG files are supported. The filename format should be:

`person_finger_scan.tif`

For example, `012_3_5.tif`. Validation uses a subject-level split so images from the same person do not appear in both splits.

## Setup

```powershell
py -m pip install -r requirements.txt
```

The 520-image local dataset is intentionally excluded from Git. Place it under `Dataset/` in the format described below.

## Train on the included dataset

```powershell
py fingerprint_diffusion.py --dataset-dir Dataset --output-dir outputs --epochs 100 --batch-size 8
```

For a GPU run, enable mixed precision:

```powershell
py fingerprint_diffusion.py --dataset-dir Dataset --output-dir outputs --epochs 100 --batch-size 16 --mixed-precision
```

Resume training:

```powershell
py fingerprint_diffusion.py --dataset-dir Dataset --output-dir outputs --resume outputs/last.pt --epochs 100
```

Train from a Hugging Face fingerprint dataset:

```powershell
py fingerprint_diffusion.py --hf-dataset DATASET_NAME --hf-split train --hf-image-column image --output-dir hf_outputs
```

## Infer

```powershell
py infer_fingerprint_reconstruction.py --input Dataset/012_1_1.tif --checkpoint outputs/best.pt --output reconstructed.png --steps 50 --seed 42
```

## Outputs

- `outputs/best.pt`: lowest validation-loss checkpoint
- `outputs/last.pt`: resumeable latest checkpoint
- `outputs/ema_dit/`: exported Diffusers DiT transformer
- `outputs/config.json`: image and scheduler configuration

## Hugging Face dataset option

```powershell
py fingerprint_diffusion.py --hf-dataset DATASET_NAME --hf-split train --hf-image-column image --output-dir hf_outputs
```
