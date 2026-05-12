"""
Compute per-sample validation diffusion loss at different timestep ranges.

Adapted from analysis/dit_times/compute_val_loss.py for config-driven usage.
"""
import os
import sys

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from tqdm import tqdm

_project_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def _ensure_dit_imports():
    """Lazy-import DiT modules to avoid top-level dependency on GPU libs."""
    global DiT_models, DiT, create_diffusion, AutoencoderKL, ImageFolder
    if "DiT_models" in globals():
        return
    sys.path.insert(0, os.path.join(_project_root, "DiT"))
    from models import DiT_models as _dm, DiT as _d  # noqa: E402
    from diffusion import create_diffusion as _cd  # noqa: E402
    from diffusers.models import AutoencoderKL as _ae  # noqa: E402
    from torchvision.datasets import ImageFolder as _if  # noqa: E402
    DiT_models = _dm
    DiT = _d
    create_diffusion = _cd
    AutoencoderKL = _ae
    ImageFolder = _if

TIMESTEP_RANGES = [
    (0.0, 0.2),
    (0.2, 0.4),
    (0.4, 0.6),
    (0.6, 0.8),
    (0.8, 1.0),
    (0.0, 1.0),
]


# ---------------------------------------------------------------------------
# Dataset helpers (from compute_val_loss.py)
# ---------------------------------------------------------------------------

def _center_crop_arr(pil_image, image_size):
    while min(*pil_image.size) >= 2 * image_size:
        pil_image = pil_image.resize(
            tuple(x // 2 for x in pil_image.size), resample=Image.BOX
        )
    scale = image_size / min(*pil_image.size)
    pil_image = pil_image.resize(
        tuple(round(x * scale) for x in pil_image.size), resample=Image.BICUBIC
    )
    arr = np.array(pil_image)
    crop_y = (arr.shape[0] - image_size) // 2
    crop_x = (arr.shape[1] - image_size) // 2
    return Image.fromarray(
        arr[crop_y : crop_y + image_size, crop_x : crop_x + image_size]
    )


class _FlatImageDataset(Dataset):
    """Load images from a flat directory (no class subfolders)."""

    def __init__(self, root, transform, num_classes):
        self.transform = transform
        self.null_label = num_classes
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        self.paths = sorted(
            os.path.join(root, f)
            for f in os.listdir(root)
            if os.path.splitext(f)[1].lower() in exts
        )

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, self.null_label


def _create_val_dataset(data_path, image_size, num_classes):
    _ensure_dit_imports()
    transform = transforms.Compose([
        transforms.Lambda(lambda img: _center_crop_arr(img, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])
    entries = os.listdir(data_path)
    has_subdirs = any(
        os.path.isdir(os.path.join(data_path, e)) for e in entries[:20]
    )
    if has_subdirs:
        print(f"Detected ImageFolder format -> using class labels")
        return ImageFolder(data_path, transform=transform)
    print(f"Detected flat directory -> using null class ({num_classes})")
    return _FlatImageDataset(data_path, transform, num_classes)


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def _load_dit_model(model_name, ckpt_path, image_size, num_classes,
                    learn_sigma, device):
    _ensure_dit_imports()
    latent_size = image_size // 8
    if model_name in DiT_models:
        model = DiT_models[model_name](
            input_size=latent_size,
            num_classes=num_classes,
            learn_sigma=learn_sigma,
        )
    elif model_name == "DiT-Nano":
        model = DiT(
            input_size=latent_size,
            patch_size=max(latent_size // 4, 2),
            in_channels=4, hidden_size=128, depth=2, num_heads=4,
            mlp_ratio=4.0, class_dropout_prob=0.0,
            num_classes=num_classes, learn_sigma=learn_sigma,
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    if isinstance(ckpt, dict):
        state_dict = ckpt.get("ema", ckpt.get("model", ckpt))
    else:
        state_dict = ckpt
    model.load_state_dict(state_dict)
    model.to(device).eval()
    return model


# ---------------------------------------------------------------------------
# Loss computation
# ---------------------------------------------------------------------------

@torch.no_grad()
def _encode_all_to_latents(vae, dataloader, device):
    all_latents, all_labels = [], []
    for images, labels in tqdm(dataloader, desc="Encoding to latents"):
        latents = vae.encode(images.to(device)).latent_dist.sample().mul_(0.18215)
        all_latents.append(latents.cpu())
        all_labels.append(labels)
    return torch.cat(all_latents), torch.cat(all_labels)


@torch.no_grad()
def _compute_range_loss(model, diffusion, latents, labels,
                        t_range, device, batch_size, seed):
    t_min, t_max = t_range
    num_t = diffusion.num_timesteps
    t_low = int(t_min * num_t)
    t_high = max(int(t_max * num_t), t_low + 1)

    N = latents.shape[0]
    all_loss = np.zeros(N, dtype=np.float32)
    all_mse = np.zeros(N, dtype=np.float32)

    rng = torch.Generator()
    rng.manual_seed(seed)

    for start in range(0, N, batch_size):
        end = min(start + batch_size, N)
        x_0 = latents[start:end].to(device)
        y = labels[start:end].to(device)
        B = x_0.shape[0]

        t = torch.randint(t_low, t_high, (B,), generator=rng).to(device)
        noise = torch.randn(x_0.shape, generator=rng).to(device)

        loss_dict = diffusion.training_losses(
            model, x_0, t, dict(y=y), noise=noise,
        )
        all_loss[start:end] = loss_dict["loss"].cpu().numpy()
        all_mse[start:end] = (
            loss_dict["mse"].cpu().numpy()
            if "mse" in loss_dict
            else loss_dict["loss"].cpu().numpy()
        )

    return all_loss, all_mse


def _process_checkpoint(ckpt_path, config, diffusion, latents, labels, device,
                        output_dir):
    ckpt_name = os.path.basename(ckpt_path).replace(".pt", "")
    output_path = os.path.join(output_dir, f"val_loss_{ckpt_name}.npz")

    if config.skip_existing and os.path.exists(output_path):
        print(f"  Skipping {ckpt_name} (already exists)")
        return

    print(f"\nProcessing checkpoint: {ckpt_name}")
    model = _load_dit_model(
        config.model, ckpt_path, config.image_size,
        config.num_classes, config.learn_sigma, device,
    )

    results = {}
    for t_min, t_max in TIMESTEP_RANGES:
        range_seed = config.val_seed + int(t_min * 1000) + int(t_max * 10000)
        losses, mses = _compute_range_loss(
            model, diffusion, latents, labels,
            (t_min, t_max), device, config.val_batch_size, range_seed,
        )
        results[f"loss_{t_min:.1f}_{t_max:.1f}"] = losses
        results[f"mse_{t_min:.1f}_{t_max:.1f}"] = mses
        print(
            f"  t=[{t_min:.1f}, {t_max:.1f}): "
            f"loss={losses.mean():.4f}  mse={mses.mean():.4f}"
        )

    np.savez(output_path, **results)
    print(f"  -> {output_path}")

    del model
    torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def compute_val_losses(config, ckpt_paths, output_dir):
    """Compute validation loss for all checkpoints.

    VAE encoding is done once and shared across all checkpoints.
    """
    if not config.val_data_path:
        raise ValueError("val_data_path must be set when run_val_loss=True")

    _ensure_dit_imports()
    device = torch.device(config.device)
    os.makedirs(output_dir, exist_ok=True)

    # Encode validation set once
    print(f"Loading VAE: stabilityai/sd-vae-ft-{config.vae}")
    vae = AutoencoderKL.from_pretrained(
        f"stabilityai/sd-vae-ft-{config.vae}"
    ).to(device)
    vae.eval()

    dataset = _create_val_dataset(
        config.val_data_path, config.image_size, config.num_classes,
    )
    print(f"Validation set: {len(dataset):,} images")
    loader = DataLoader(
        dataset, batch_size=config.val_batch_size, shuffle=False,
        num_workers=8, pin_memory=True,
    )

    torch.manual_seed(config.val_seed)
    torch.cuda.manual_seed(config.val_seed)
    latents, labels = _encode_all_to_latents(vae, loader, device)
    print(f"Encoded latents: {latents.shape}")

    del vae
    torch.cuda.empty_cache()

    # Diffusion
    diffusion = create_diffusion(
        timestep_respacing="", diffusion_steps=1000,
        learn_sigma=config.learn_sigma,
    )

    # Evaluate each checkpoint
    print(f"\nProcessing {len(ckpt_paths)} checkpoint(s)")
    for ckpt_path in ckpt_paths:
        _process_checkpoint(
            ckpt_path, config, diffusion, latents, labels, device, output_dir,
        )

    print("\nVal-loss computation done.")
