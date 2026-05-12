"""
CNN noise rater: score noise samples via learned spatial features with FiLM conditioning.

All raters share a unified interface: forward(x_t, t, noise, c, x_0) -> [B] scores.

Architecture:
  3-block CNN (Conv → GroupNorm → FiLM → SiLU) → GlobalAvgPool → Linear → scalar score.
  FiLM (Feature-wise Linear Modulation) injects conditioning (t, c, or both) as
  per-channel scale+shift after each GroupNorm, mirroring DiT's AdaLN pattern.

Variants (for ablation):
  cnn_target='x_t':   CNN sees noised image (image-noise interaction)
  cnn_target='noise': CNN sees only raw noise (ablation baseline)
  condition='none':   unconditioned — scoring from spatial structure alone
  condition='t':      score depends on diffusion timestep
  condition='c':      score depends on class label
  condition='tc':     score depends on both
"""

import torch
import torch.nn as nn

from .svd import SinusoidalTimestepEmbedding


CHANNELS = (32, 64, 128)
COND_DIM = 128
NUM_GROUPS = 8


class FiLMBlock(nn.Module):
    """Conv → GroupNorm → FiLM modulation → SiLU."""

    def __init__(self, in_ch, out_ch, cond_dim):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, 3, stride=2, padding=1)
        self.norm = nn.GroupNorm(NUM_GROUPS, out_ch)
        self.act = nn.SiLU()
        self.film = nn.Linear(cond_dim, 2 * out_ch) if cond_dim > 0 else None

    def forward(self, x, cond=None):
        x = self.conv(x)
        x = self.norm(x)
        if self.film is not None and cond is not None:
            scale_shift = self.film(cond)                         # [B, 2*C]
            scale, shift = scale_shift.chunk(2, dim=1)            # each [B, C]
            x = x * (1 + scale[:, :, None, None]) + shift[:, :, None, None]
        return self.act(x)


class CNNNoiseRater(nn.Module):
    """
    Score noise samples via CNN spatial features, optionally conditioned on t and/or c.

    Architecture:
      1. Feed either x_t (noised image) or raw noise into a 3-block CNN
      2. FiLM layers modulate features using conditioning (skipped if unconditioned)
      3. Global average pooling + linear head → scalar score per sample

    Variants (for ablation):
      cnn_target='x_t':   CNN captures image-noise interaction structure
      cnn_target='noise': CNN captures only noise structure (ablation baseline)
      condition='none':   unconditioned scoring
      condition='t':      score depends on diffusion timestep
      condition='c':      score depends on class label
      condition='tc':     score depends on both
    """

    def __init__(self, cnn_target, condition, in_channels=4,
                 num_classes=1000, t_embed_dim=128):
        super().__init__()
        assert cnn_target in ('x_t', 'noise')
        assert condition in ('none', 't', 'c', 'tc')

        self.cnn_target = cnn_target
        self.condition = condition

        cond_dim = COND_DIM if condition != 'none' else 0

        chs = (in_channels, *CHANNELS)
        self.blocks = nn.ModuleList([
            FiLMBlock(chs[i], chs[i + 1], cond_dim) for i in range(len(CHANNELS))
        ])

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(CHANNELS[-1], 1)

        if 't' in condition:
            self.t_embed = nn.Sequential(
                SinusoidalTimestepEmbedding(t_embed_dim),
                nn.Linear(t_embed_dim, cond_dim),
                nn.SiLU(),
                nn.Linear(cond_dim, cond_dim),
            )
        if 'c' in condition:
            self.c_embed = nn.Embedding(num_classes, cond_dim)

    def _embed_condition(self, t, c):
        if self.condition == 'none':
            return None
        if self.condition == 't':
            return self.t_embed(t)
        if self.condition == 'c':
            return self.c_embed(c)
        return self.t_embed(t) + self.c_embed(c)

    def forward(self, x_t, t, noise, c, x_0=None, **kwargs):
        """
        Args:
            x_t:   [B, C, H, W] noised latents (q_sample output)
            t:     [B] integer timesteps
            noise: [B, C, H, W] noise samples (epsilon)
            c:     [B] class labels
            x_0:   [B, C, H, W] clean latents (unused, kept for unified interface)
        Returns:
            scores: [B]
        """
        x = x_t if self.cnn_target == 'x_t' else noise
        cond = self._embed_condition(t, c)
        for block in self.blocks:
            x = block(x, cond)
        x = self.pool(x).flatten(1)    # [B, 128]
        return self.head(x).squeeze(1)  # [B]
