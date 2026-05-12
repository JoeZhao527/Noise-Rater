"""
Noise rater models for scoring noise samples in diffusion training.

All raters share a unified interface: forward(x_t, t, noise, c, x_0) -> [B] scores.
Each variant internally selects which inputs it uses.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalTimestepEmbedding(nn.Module):
    """Fixed sinusoidal embedding for diffusion timesteps."""

    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device) / half)
        args = t[:, None].float() * freqs[None]
        return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


class SVDNoiseRater(nn.Module):
    """
    Score noise samples by SVD singular values, conditioned on timestep and/or class.

    Architecture:
      1. Compute SVD of either x_t (noised image) or raw noise ε
      2. Extract singular values σ and L2-normalize
      3. Embed conditioning (timestep t, class c, or both)
      4. Score = dot(σ_normalized, conditioning_embedding)

    Variants (for ablation):
      svd_target='x_t':   SVD captures image-noise interaction structure
      svd_target='noise': SVD captures only noise structure (ablation baseline)
      condition='t':      score depends on diffusion timestep
      condition='c':      score depends on class label
      condition='tc':     score depends on both
    """

    def __init__(self, svd_target, condition, in_channels=4, resolution=32,
                 num_classes=1000, t_embed_dim=128):
        super().__init__()
        assert svd_target in ('x_t', 'noise')
        assert condition in ('t', 'c', 'tc')

        self.svd_target = svd_target
        self.condition = condition
        self.in_channels = in_channels
        self.resolution = resolution

        # SVD dimension = number of singular values after reshape
        # Reshape: [B,C,H,W] -> [B, 2H, (C//2)*W] -> svdvals -> [B, min(2H, (C//2)*W)]
        self.svd_dim = min(2 * resolution, (in_channels // 2) * resolution)

        if 't' in condition:
            self.t_embed = nn.Sequential(
                SinusoidalTimestepEmbedding(t_embed_dim),
                nn.Linear(t_embed_dim, self.svd_dim),
                nn.SiLU(),
                nn.Linear(self.svd_dim, self.svd_dim),
            )
        if 'c' in condition:
            self.c_embed = nn.Embedding(num_classes, self.svd_dim)

    def _svd_sigma(self, x):
        """Reshape tensor and extract L2-normalized SVD singular values."""
        b, c, h, w = x.shape
        x = x.reshape(b, 2, c // 2, h, w).permute(0, 1, 3, 2, 4).reshape(b, 2 * h, (c // 2) * w)
        sigma = torch.linalg.svdvals(x)      # [B, svd_dim]
        return F.normalize(sigma, dim=-1)

    def _embed_condition(self, t, c):
        """Compute conditioning embedding based on configured condition type."""
        if self.condition == 't':
            return self.t_embed(t)
        elif self.condition == 'c':
            return self.c_embed(c)
        else:  # 'tc'
            return self.t_embed(t) + self.c_embed(c)

    def forward(self, x_t, t, noise, c, x_0=None, **kwargs):
        """
        Args:
            x_t:   [B, C, H, W] noised latents (q_sample output)
            t:     [B] integer timesteps
            noise: [B, C, H, W] noise samples (ε)
            c:     [B] class labels
            x_0:   [B, C, H, W] clean latents (unused, kept for unified interface)
        Returns:
            scores: [B]
        """
        svd_input = x_t if self.svd_target == 'x_t' else noise
        sigma = self._svd_sigma(svd_input)
        cond = self._embed_condition(t, c)
        return (sigma * cond).sum(dim=-1)