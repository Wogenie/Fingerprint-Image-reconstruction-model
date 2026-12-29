import argparse
from pathlib import Path

import torch
from diffusers import DDPMScheduler, DiTTransformer2DModel
from PIL import Image
from torchvision import transforms

from fingerprint_diffusion import reconstruct


def load_model(checkpoint_or_directory, image_size, device):
    path = Path(checkpoint_or_directory)
    if path.is_dir():
        model = DiTTransformer2DModel.from_pretrained(path).to(device)
    else:
        state = torch.load(path, map_location="cpu")
        args = state.get("args", {})
        hidden_size = args.get("base_channels", 64)
        model = DiTTransformer2DModel(
            num_attention_heads=max(1, hidden_size // 64),
            attention_head_dim=64,
            sample_size=args.get("image_size", image_size),
            in_channels=2,
            out_channels=1,
            num_layers=args.get("layers_per_block", 6),
            patch_size=8,
            num_embeds_ada_norm=2,
            norm_type="ada_norm_zero",
            norm_elementwise_affine=False,
        )
        weights = state.get("ema_model", state["model"])
        model.load_state_dict(weights)
        model.to(device)
    return model


def preprocess(path, image_size):
    image = Image.open(path).convert("L")
    image = transforms.Resize(
        (image_size, image_size),
        interpolation=transforms.InterpolationMode.BILINEAR,
    )(image)
    tensor = transforms.ToTensor()(image) * 2.0 - 1.0
    return tensor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--checkpoint", default="outputs/best.pt")
    parser.add_argument("--output", default="reconstructed.png")
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.checkpoint, args.image_size, device)
    scheduler = DDPMScheduler(
        num_train_timesteps=1000,
        beta_schedule="squaredcos_cap_v2",
        prediction_type="epsilon",
    )
    condition = preprocess(args.input, args.image_size)
    output = reconstruct(model, scheduler, condition, args.steps, device, args.seed)
    output = output.squeeze(0).add(1).mul(127.5).clamp(0, 255).cpu()
    result = transforms.ToPILImage()(output)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.save(output_path)
    print(f"Saved reconstructed fingerprint to: {output_path}")


if __name__ == "__main__":
    main()
