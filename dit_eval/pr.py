"""Precision/Recall (Kynkäänniemi et al. 2019).

Features: VGG16 pre-trained on ImageNet, output of the second fully-connected
layer (classifier[3], 4096-d, pre-activation). Paper-faithful implementation.
"""
import glob
import json
import os
import random

import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms
from torchvision.models import vgg16, VGG16_Weights


_VGG_TRANSFORM = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


class _VGGFc2(nn.Module):
    def __init__(self):
        super().__init__()
        vgg = vgg16(weights=VGG16_Weights.IMAGENET1K_V1)
        self.features = vgg.features
        self.avgpool = vgg.avgpool
        # classifier[:4] = Linear -> ReLU -> Dropout -> Linear
        # Output is the pre-activation of the second FC layer (4096-d).
        self.fc2 = vgg.classifier[:4]

    @torch.no_grad()
    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x).flatten(1)
        return self.fc2(x)


def _list_images(directory, num_samples, seed):
    paths = []
    for ext in ("*.png", "*.jpg", "*.jpeg", "*.JPEG"):
        paths.extend(glob.glob(os.path.join(directory, "**", ext), recursive=True))
    paths.sort()
    if num_samples is not None and len(paths) > num_samples:
        rng = random.Random(seed)
        paths = rng.sample(paths, num_samples)
    return paths


def _extract_features(paths, model, device, batch_size):
    feats = []
    batch = []
    for p in paths:
        img = Image.open(p).convert("RGB")
        batch.append(_VGG_TRANSFORM(img))
        if len(batch) == batch_size:
            x = torch.stack(batch).to(device)
            feats.append(model(x).cpu())
            batch = []
    if batch:
        x = torch.stack(batch).to(device)
        feats.append(model(x).cpu())
    return torch.cat(feats, dim=0)


def _kth_nn_distance(X, k, chunk=1024):
    """For each row of X, distance to its k-th nearest neighbor within X (excluding self)."""
    N = X.shape[0]
    out = torch.empty(N, device=X.device)
    for i in range(0, N, chunk):
        d = torch.cdist(X[i:i + chunk], X)
        vals, _ = torch.topk(d, k + 1, dim=1, largest=False)
        out[i:i + chunk] = vals[:, k]
    return out


def _in_manifold(query, anchor, anchor_radius, chunk=1024):
    """Fraction of `query` rows with ANY anchor within its own NN radius."""
    Nq = query.shape[0]
    hits = 0
    for i in range(0, Nq, chunk):
        d = torch.cdist(query[i:i + chunk], anchor)
        hits += (d <= anchor_radius[None, :]).any(dim=1).sum().item()
    return hits / Nq


def compute_precision_recall(ref_dir, samples_dir, output_path,
                             k=3, num_samples=10000, batch_size=50,
                             seed=0, device="cuda"):
    """Compute improved precision/recall between real and generated image dirs.

    Returns a dict {"precision", "recall", "k", "n_real", "n_fake"} and writes JSON.
    """
    print("Computing Precision/Recall:")
    print(f"  Reference: {ref_dir}")
    print(f"  Samples:   {samples_dir}")
    print(f"  k={k}, num_samples={num_samples}")

    real_paths = _list_images(ref_dir, num_samples, seed)
    fake_paths = _list_images(samples_dir, num_samples, seed + 1)
    if not real_paths or not fake_paths:
        raise RuntimeError(
            f"Empty image set (real={len(real_paths)}, fake={len(fake_paths)})"
        )

    model = _VGGFc2().to(device).eval()

    print(f"  Extracting features: {len(real_paths)} real, {len(fake_paths)} fake")
    real_feats = _extract_features(real_paths, model, device, batch_size).to(device)
    fake_feats = _extract_features(fake_paths, model, device, batch_size).to(device)

    del model
    torch.cuda.empty_cache()

    real_radius = _kth_nn_distance(real_feats, k)
    fake_radius = _kth_nn_distance(fake_feats, k)

    precision = _in_manifold(fake_feats, real_feats, real_radius)
    recall = _in_manifold(real_feats, fake_feats, fake_radius)

    result = {
        "precision": float(precision),
        "recall": float(recall),
        "k": int(k),
        "n_real": len(real_paths),
        "n_fake": len(fake_paths),
    }
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(result, f, indent=2)

    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"Saved: {output_path}")
    return result
