import argparse
import copy
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import DDPMScheduler, DiTTransformer2DModel
from PIL import Image, ImageEnhance, ImageFilter
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm


class FingerprintReconstructionDataset(Dataset):
    def __init__(self, image_paths, image_size=128, augment=True):
        self.image_paths = [Path(p) for p in image_paths]
        self.image_size = image_size
        self.augment = augment

    def __len__(self):
        return len(self.image_paths)

    def _load(self, path):
        image = Image.open(path)
        image = image.convert("L")
        return image

    def __getitem__(self, index):
        target = self._load(self.image_paths[index])
        target = transforms.Resize(
            (self.image_size, self.image_size),
            interpolation=transforms.InterpolationMode.BILINEAR,
        )(target)

        if self.augment:
            angle = random.uniform(-8.0, 8.0)
            target = target.rotate(
                angle,
                resample=Image.Resampling.BILINEAR,
                fillcolor=255,
            )
            target = transforms.RandomCrop(
                self.image_size,
                padding=8,
                padding_mode="reflect",
            )(target)

        to_tensor = transforms.ToTensor()
        target_tensor = to_tensor(target) * 2.0 - 1.0
        condition_tensor = degrade_fingerprint(target_tensor, training=self.augment)
        return {"target": target_tensor, "condition": condition_tensor}


def parse_fingerprint_id(path):
    stem = Path(path).stem
    parts = stem.split("_")
    return parts[0] if parts else stem


def collect_local_dataset(dataset_dir):
    root = Path(dataset_dir)
    paths = sorted([*root.rglob("*.tif"), *root.rglob("*.tiff"), *root.rglob("*.png"),
                    *root.rglob("*.jpg"), *root.rglob("*.jpeg")])
    if not paths:
        raise FileNotFoundError(f"No fingerprint images found under: {root}")
    return paths


def subject_split(image_paths, val_subject_fraction=0.2, seed=42):
    subjects = {}
    for path in image_paths:
        subjects.setdefault(parse_fingerprint_id(path), []).append(path)

    rng = random.Random(seed)
    subject_ids = sorted(subjects)
    rng.shuffle(subject_ids)
    n_val = max(1, round(len(subject_ids) * val_subject_fraction))
    val_ids = set(subject_ids[:n_val])

    train_paths = [p for subject in subject_ids[n_val:] for p in subjects[subject]]
    val_paths = [p for subject in subject_ids[:n_val] for p in subjects[subject]]
    if not train_paths:
        raise ValueError("The subject split left no training subjects")
    return train_paths, val_paths


def collect_huggingface_dataset(dataset_name, split, image_column, image_size):
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError("Install the 'datasets' package to use Hugging Face datasets") from exc

    hf = load_dataset(dataset_name, split=split)
    if image_column not in hf.column_names:
        raise ValueError(
            f"Column '{image_column}' not found. Available columns: {hf.column_names}"
        )

    class HuggingFaceFingerprintDataset(Dataset):
        def __init__(self):
            self.rows = hf

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, index):
            image = self.rows[index][image_column]
            if not isinstance(image, Image.Image):
                image = Image.open(image).convert("L")
            else:
                image = image.convert("L")
            image = transforms.Resize(
                (image_size, image_size),
                interpolation=transforms.InterpolationMode.BILINEAR,
            )(image)
            target = transforms.ToTensor()(image) * 2.0 - 1.0
            condition = degrade_fingerprint(target, training=True)
            return {"target": target, "condition": condition}

    return HuggingFaceFingerprintDataset()


def degrade_fingerprint(target, training=True):
    condition = target.clone()
    if training:
        if random.random() < 0.35:
            condition = condition * random.uniform(0.45, 0.85)
        if random.random() < 0.25:
            sigma = random.uniform(0.03, 0.12)
            condition = condition + torch.randn_like(condition) * sigma
        if random.random() < 0.25:
            kernel = random.choice([3, 5])
            condition = transforms.ToPILImage()(condition.add(1).mul(0.5).clamp(0, 1))
            condition = condition.filter(ImageFilter.GaussianBlur(random.uniform(0.5, 1.8)))
            condition = transforms.ToTensor()(condition) * 2.0 - 1.0

        if random.random() < 0.55:
            _, h, w = condition.shape
            for _ in range(random.randint(1, 3)):
                bw = random.randint(max(4, w // 10), max(5, w // 4))
                bh = random.randint(max(4, h // 10), max(5, h // 4))
                x = random.randint(0, max(0, w - bw))
                y = random.randint(0, max(0, h - bh))
                fill = random.choice([-1.0, 1.0])
                condition[:, y:y + bh, x:x + bw] = fill
    return condition.clamp(-1, 1)


def make_model(image_size, base_channels, layers_per_block):
    hidden_size = base_channels
    num_heads = max(1, hidden_size // 64)
    return DiTTransformer2DModel(
        num_attention_heads=num_heads,
        attention_head_dim=64,
        sample_size=image_size,
        in_channels=2,
        out_channels=1,
        num_layers=layers_per_block,
        patch_size=8,
        dropout=0.0,
        num_embeds_ada_norm=2,
        norm_type="ada_norm_zero",
        norm_elementwise_affine=False,
    )


@torch.no_grad()
def validate(model, ema_model, loader, scheduler, device, use_amp):
    model.eval()
    ema_model.eval()
    losses = []
    for batch in loader:
        target = batch["target"].to(device)
        condition = batch["condition"].to(device)
        noise = torch.randn_like(target)
        timesteps = torch.randint(
            0, scheduler.config.num_train_timesteps, (target.shape[0],), device=device
        ).long()
        noisy_target = scheduler.add_noise(target, noise, timesteps)
        model_input = torch.cat([noisy_target, condition], dim=1)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
            class_labels = torch.zeros(target.shape[0], dtype=torch.long, device=device)
            prediction = ema_model(
                model_input, timesteps, class_labels=class_labels
            ).sample
            loss = F.mse_loss(prediction.float(), noise.float())
        losses.append(loss.item())
    model.train()
    return float(np.mean(losses))


@torch.no_grad()
def reconstruct(model, scheduler, condition, steps, device, seed=None):
    if seed is not None:
        generator = torch.Generator(device=device).manual_seed(seed)
    else:
        generator = None
    model.eval()
    image = torch.randn(
        (1, 1, condition.shape[-2], condition.shape[-1]),
        device=device,
        generator=generator,
    )
    condition = condition.unsqueeze(0).to(device)
    scheduler.set_timesteps(steps, device=device)
    class_labels = torch.zeros(1, dtype=torch.long, device=device)
    for timestep in scheduler.timesteps:
        model_input = torch.cat([image, condition], dim=1)
        noise_pred = model(
            model_input, timestep, class_labels=class_labels
        ).sample
        image = scheduler.step(noise_pred, timestep, image, generator=generator).prev_sample
    return image.clamp(-1, 1)


def update_ema(ema_model, model, decay=0.999):
    with torch.no_grad():
        for ema_param, param in zip(ema_model.parameters(), model.parameters()):
            ema_param.mul_(decay).add_(param, alpha=1.0 - decay)


def train(args):
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = args.mixed_precision and device.type == "cuda"

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.hf_dataset:
        dataset = collect_huggingface_dataset(
            args.hf_dataset, args.hf_split, args.hf_image_column, args.image_size
        )
        indices = list(range(len(dataset)))
        random.Random(args.seed).shuffle(indices)
        split = max(1, int(len(indices) * (1.0 - args.val_fraction)))
        train_dataset = torch.utils.data.Subset(dataset, indices[:split])
        val_dataset = torch.utils.data.Subset(dataset, indices[split:])
    else:
        image_paths = collect_local_dataset(args.dataset_dir)
        train_paths, val_paths = subject_split(
            image_paths, args.val_fraction, args.seed
        )
        train_dataset = FingerprintReconstructionDataset(
            train_paths, args.image_size, augment=True
        )
        val_dataset = FingerprintReconstructionDataset(
            val_paths, args.image_size, augment=False
        )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    model = make_model(args.image_size, args.base_channels, args.layers_per_block)
    if args.resume:
        state = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(state["model"])
    model.to(device)
    ema_model = copy.deepcopy(model)

    scheduler = DDPMScheduler(
        num_train_timesteps=args.train_timesteps,
        beta_schedule="squaredcos_cap_v2",
        prediction_type="epsilon",
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    start_epoch = 0
    best_val = float("inf")
    if args.resume:
        state = torch.load(args.resume, map_location="cpu")
        if "optimizer" in state:
            optimizer.load_state_dict(state["optimizer"])
        start_epoch = state.get("epoch", -1) + 1
        best_val = state.get("val_loss", float("inf"))
        if "ema_model" in state:
            ema_model.load_state_dict(state["ema_model"])

    print(
        f"Device={device} | train={len(train_dataset)} | val={len(val_dataset)} "
        f"| parameters={sum(p.numel() for p in model.parameters()):,}"
    )

    for epoch in range(start_epoch, args.epochs):
        model.train()
        losses = []
        progress = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{args.epochs}")
        for batch in progress:
            target = batch["target"].to(device, non_blocking=True)
            condition = batch["condition"].to(device, non_blocking=True)
            noise = torch.randn_like(target)
            timesteps = torch.randint(
                0,
                args.train_timesteps,
                (target.shape[0],),
                device=device,
            ).long()
            noisy_target = scheduler.add_noise(target, noise, timesteps)
            model_input = torch.cat([noisy_target, condition], dim=1)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                class_labels = torch.zeros(target.shape[0], dtype=torch.long, device=device)
                prediction = model(
                    model_input, timesteps, class_labels=class_labels
                ).sample
                loss = F.mse_loss(prediction.float(), noise.float())
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            update_ema(ema_model, model)

            losses.append(loss.item())
            progress.set_postfix(loss=f"{loss.item():.4f}")

        val_loss = validate(model, ema_model, val_loader, scheduler, device, use_amp)
        train_loss = float(np.mean(losses))
        print(
            f"Epoch {epoch + 1}/{args.epochs} | "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f}"
        )

        checkpoint = {
            "model": model.state_dict(),
            "ema_model": ema_model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "args": vars(args),
        }
        torch.save(checkpoint, output_dir / "last.pt")
        if val_loss < best_val:
            best_val = val_loss
            torch.save(checkpoint, output_dir / "best.pt")

    ema_model.save_pretrained(output_dir / "ema_dit")
    config = {
        "image_size": args.image_size,
        "train_timesteps": args.train_timesteps,
        "prediction_type": "epsilon",
    }
    (output_dir / "config.json").write_text(json.dumps(config, indent=2))
    print(f"Training complete. Saved checkpoints and model to: {output_dir}")


def build_train_parser():
    parser = argparse.ArgumentParser(
        description="Train a conditional diffusion model for fingerprint reconstruction"
    )
    parser.add_argument("--dataset-dir", default="Dataset")
    parser.add_argument("--hf-dataset", default="")
    parser.add_argument("--hf-split", default="train")
    parser.add_argument("--hf-image-column", default="image")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--resume", default="")
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-timesteps", type=int, default=1000)
    parser.add_argument("--base-channels", type=int, default=64)
    parser.add_argument("--layers-per-block", type=int, default=2)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--mixed-precision", action="store_true")
    return parser


if __name__ == "__main__":
    parser = build_train_parser()
    args = parser.parse_args()
    train(args)
