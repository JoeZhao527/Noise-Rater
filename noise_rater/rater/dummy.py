import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class DummyNoiseRater(nn.Module):
    """
    A dummy noise rater that always outputs zeros.
    After softmax, this produces uniform weights (1/K) across noise samples.
    Used for pipeline validation before implementing the real noise rater.
    """

    def __init__(self):
        super().__init__()
        self._dummy = nn.Parameter(torch.zeros(1))

    def forward(self, x_t, t, noise, c, x_0=None, **kwargs):
        """
        Args:
            x_t:   [B, C, H, W] noised latents
            t:     [B] diffusion timesteps
            noise: [B, C, H, W] noise samples
            c:     [B] class labels
            x_0:   [B, C, H, W] clean latents (unused, kept for unified interface)
        Returns:
            scores: [B] scalar ratings (all zeros for dummy)
        """
        return torch.zeros(x_t.shape[0], device=x_t.device)