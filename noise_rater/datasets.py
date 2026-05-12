from collections import defaultdict

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader, Subset
from torch.utils.data.distributed import DistributedSampler
from torchvision.datasets import ImageFolder
import torchvision.transforms as transforms

from config import NoiseRaterConfig


def center_crop_arr(pil_image, image_size):
    """Center cropping implementation from ADM (same as DiT/train.py)."""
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
    return Image.fromarray(arr[crop_y: crop_y + image_size, crop_x: crop_x + image_size])


class DummyLatentDataset(Dataset):
    """
    Random latent data for pipeline testing.
    Returns data already in latent space — no VAE encoding needed.
    """

    def __init__(self, num_samples, latent_channels, latent_size, num_classes):
        self.latents = torch.randn(num_samples, latent_channels, latent_size, latent_size)
        self.labels = torch.randint(0, num_classes, (num_samples,))

    def __len__(self):
        return len(self.latents)

    def __getitem__(self, idx):
        return self.latents[idx], self.labels[idx]


def _stratified_split(dataset, labels, train_ratio, seed):
    """Split dataset indices by class, preserving class distribution."""
    rng = np.random.RandomState(seed)
    class_indices = defaultdict(list)
    for idx, label in enumerate(labels):
        class_indices[int(label)].append(idx)

    train_indices, val_indices = [], []
    for cls in sorted(class_indices):
        indices = class_indices[cls]
        rng.shuffle(indices)
        split = int(len(indices) * train_ratio)
        split = max(split, 1)  # ensure at least 1 train sample per class
        train_indices.extend(indices[:split])
        val_indices.extend(indices[split:])

    return Subset(dataset, train_indices), Subset(dataset, val_indices)


def get_dataset_loaders(config: NoiseRaterConfig, need_val=True, distributed=False, val_distributed=False):
    """
    Create train and (optionally) validation dataloaders.

    For "dummy": returns latent tensors (no VAE needed).
    For "imagefolder": returns raw pixel images (caller must encode with VAE).

    Args:
        need_val: if False, use full dataset for training (no val split). Use for train_dit.py.
        distributed: if (rank, world_size), use DistributedSampler for training.
        val_distributed: if (rank, world_size), use DistributedSampler for validation.
    Returns:
        (train_loader, val_loader_or_None, needs_vae: bool)
    """
    if config.dataset_name == "dummy":
        dataset = DummyLatentDataset(
            num_samples=config.num_dummy_samples,
            latent_channels=config.latent_channels,
            latent_size=config.latent_size,
            num_classes=config.num_classes,
        )
        needs_vae = False

    elif config.dataset_name == "imagefolder":
        assert config.data_path is not None, \
            "data_path is required for imagefolder dataset"
        transform = transforms.Compose([
            transforms.Lambda(lambda pil_image: center_crop_arr(pil_image, config.image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], inplace=True),
        ])
        dataset = ImageFolder(config.data_path, transform=transform)
        needs_vae = True

    else:
        raise ValueError(f"Unknown dataset: {config.dataset_name}")

    loader_generator = torch.Generator().manual_seed(config.seed)

    if need_val:
        if hasattr(dataset, 'targets'):       # ImageFolder: stratified split
            train_dataset, val_dataset = _stratified_split(
                dataset, dataset.targets, config.train_split_ratio, config.seed,
            )
        else:                                 # DummyLatentDataset: random split
            num_train = int(len(dataset) * config.train_split_ratio)
            train_dataset = Subset(dataset, list(range(num_train)))
            val_dataset = Subset(dataset, list(range(num_train, len(dataset))))
    else:
        train_dataset = dataset
        val_dataset = None

    def _worker_init_fn(worker_id):
        np.random.seed(config.seed + worker_id)

    if distributed:
        rank, world_size = distributed
        per_gpu_batch = config.batch_size // world_size
        sampler = DistributedSampler(
            train_dataset, num_replicas=world_size, rank=rank,
            shuffle=True, seed=config.seed,
        )
        train_loader = DataLoader(
            train_dataset, batch_size=per_gpu_batch, shuffle=False, sampler=sampler,
            num_workers=12, pin_memory=True, drop_last=True,
            worker_init_fn=_worker_init_fn, generator=loader_generator,
        )
    else:
        train_loader = DataLoader(
            train_dataset, batch_size=config.batch_size, shuffle=True,
            num_workers=12, pin_memory=True, drop_last=True,
            worker_init_fn=_worker_init_fn, generator=loader_generator,
        )
    val_loader = None
    val_bs = config.val_batch_size or config.batch_size
    if val_dataset is not None:
        if val_distributed:
            val_rank, val_world_size = val_distributed
            val_sampler = DistributedSampler(
                val_dataset, num_replicas=val_world_size, rank=val_rank,
                shuffle=True, seed=config.seed,
            )
            val_loader = DataLoader(
                val_dataset, batch_size=val_bs, shuffle=False,
                sampler=val_sampler,
                num_workers=12, pin_memory=True, drop_last=True,
                worker_init_fn=_worker_init_fn,
            )
        else:
            val_loader = DataLoader(
                val_dataset, batch_size=val_bs, shuffle=False,
                num_workers=12, pin_memory=True, drop_last=True,
                worker_init_fn=_worker_init_fn,
            )

    print(f"Dataset: {len(dataset):,} total ({config.dataset_name})")
    print(f"Train set: {len(train_dataset):,} samples")
    if val_dataset is not None:
        print(f"Validation set: {len(val_dataset):,} samples")

    return train_loader, val_loader, needs_vae


def create_vae(config: NoiseRaterConfig, device=None):
    """Load the frozen VAE encoder for mapping images to latents."""
    from diffusers.models import AutoencoderKL
    dev = device if device is not None else config.device
    print(f"Loading VAE: stabilityai/sd-vae-ft-{config.vae}")
    vae = AutoencoderKL.from_pretrained(
        f"stabilityai/sd-vae-ft-{config.vae}"
    ).to(dev)
    vae.eval()
    for p in vae.parameters():
        p.requires_grad_(False)
    return vae


@torch.no_grad()
def encode_to_latents(vae, images):
    """Encode a batch of pixel images to VAE latents (same as DiT/train.py)."""
    return vae.encode(images).latent_dist.sample().mul_(0.18215)
