import torch
import torch.nn as nn


class NoiseNormRater(nn.Module):
    """Noise rater baseline: score each noise by its mean squared magnitude.

    mode="max" -> returns +mean(noise**2), argmax picks the LARGEST ||ε||² candidate.
    mode="min" -> returns -mean(noise**2), argmax picks the SMALLEST ||ε||² candidate.
    No learnable parameters (dummy one kept for DDP compatibility).
    """

    def __init__(self, mode="max"):
        super().__init__()
        assert mode in ("max", "min"), f"Invalid mode: {mode}"
        self._dummy = nn.Parameter(torch.zeros(1))
        self.sign = 1.0 if mode == "max" else -1.0

    def forward(self, x_t, t, noise, c, x_0=None, **kwargs):
        nn_val = (noise ** 2).flatten(1).mean(dim=1)  # [B*K]
        return self.sign * nn_val
