"""
DiT-based noise rater: score noise via dual-stream attention with clean image.

All raters share a unified interface: forward(x_t, t, noise, c, x_0) -> [B] scores.

Architecture:
  1. Patchify x_0 (clean image) and noise (pure noise) separately
  2. Each stream has independent LayerNorm, adaLN modulation, and MLP
  3. Attention is joint: concat [x0_tokens, noise_tokens], attend, then split back
  4. After all blocks, extract noise tokens → mean pool → linear head → scalar score

Variants (for ablation):
  condition='none': unconditioned — learnable null vector for adaLN
  condition='t':    score depends on diffusion timestep
  condition='c':    score depends on class label
  condition='tc':   score depends on both
"""

import math

import numpy as np
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint as torch_checkpoint
from timm.models.vision_transformer import PatchEmbed, Attention, Mlp


# ---------------------------------------------------------------------------
#  Building blocks
# ---------------------------------------------------------------------------

def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class TimestepEmbedder(nn.Module):
    """Embeds scalar timesteps into vector representations (sinusoidal + MLP)."""

    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period)
            * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat(
                [embedding, torch.zeros_like(embedding[:, :1])], dim=-1
            )
        return embedding

    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        return self.mlp(t_freq)


class DualStreamDiTBlock(nn.Module):
    """
    Dual-stream DiT block: each stream (x0, noise) has independent
    LayerNorm / adaLN modulation / MLP; only attention is joint via
    sequence concatenation so the two streams can cross-attend.
    """

    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0, **block_kwargs):
        super().__init__()
        # Per-stream attention norms
        self.norm1_x0 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.norm1_noise = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)

        # Shared attention (operates on concatenated sequence)
        self.attn = Attention(
            hidden_size, num_heads=num_heads, qkv_bias=True, **block_kwargs
        )

        # Per-stream MLP norms
        self.norm2_x0 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.norm2_noise = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)

        # Per-stream MLPs
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        approx_gelu = lambda: nn.GELU(approximate="tanh")
        self.mlp_x0 = Mlp(
            in_features=hidden_size, hidden_features=mlp_hidden_dim,
            act_layer=approx_gelu, drop=0,
        )
        self.mlp_noise = Mlp(
            in_features=hidden_size, hidden_features=mlp_hidden_dim,
            act_layer=approx_gelu, drop=0,
        )

        # adaLN-Zero: 6 modulation values per stream × 2 streams = 12
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 12 * hidden_size, bias=True),
        )

    def forward(self, x0, noise, c):
        (
            shift_msa_x0, scale_msa_x0, gate_msa_x0,
            shift_mlp_x0, scale_mlp_x0, gate_mlp_x0,
            shift_msa_noise, scale_msa_noise, gate_msa_noise,
            shift_mlp_noise, scale_mlp_noise, gate_mlp_noise,
        ) = self.adaLN_modulation(c).chunk(12, dim=1)

        # --- Joint attention ---
        x0_normed = modulate(self.norm1_x0(x0), shift_msa_x0, scale_msa_x0)
        noise_normed = modulate(
            self.norm1_noise(noise), shift_msa_noise, scale_msa_noise
        )
        joint = torch.cat([x0_normed, noise_normed], dim=1)
        attn_out = self.attn(joint)
        attn_x0, attn_noise = attn_out.split(
            [x0.shape[1], noise.shape[1]], dim=1
        )
        x0 = x0 + gate_msa_x0.unsqueeze(1) * attn_x0
        noise = noise + gate_msa_noise.unsqueeze(1) * attn_noise

        # --- Separate MLPs ---
        x0 = x0 + gate_mlp_x0.unsqueeze(1) * self.mlp_x0(
            modulate(self.norm2_x0(x0), shift_mlp_x0, scale_mlp_x0)
        )
        noise = noise + gate_mlp_noise.unsqueeze(1) * self.mlp_noise(
            modulate(self.norm2_noise(noise), shift_mlp_noise, scale_mlp_noise)
        )

        return x0, noise


# ---------------------------------------------------------------------------
#  2D sin-cos positional embedding (from DiT / MAE)
# ---------------------------------------------------------------------------

def _get_2d_sincos_pos_embed(embed_dim, grid_size):
    grid_h = np.arange(grid_size, dtype=np.float32)
    grid_w = np.arange(grid_size, dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h)
    grid = np.stack(grid, axis=0).reshape([2, 1, grid_size, grid_size])

    emb_h = _get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])
    emb_w = _get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])
    return np.concatenate([emb_h, emb_w], axis=1)


def _get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    omega = np.arange(embed_dim // 2, dtype=np.float64)
    omega /= embed_dim / 2.0
    omega = 1.0 / 10000**omega

    pos = pos.reshape(-1)
    out = np.einsum("m,d->md", pos, omega)
    return np.concatenate([np.sin(out), np.cos(out)], axis=1)


# ---------------------------------------------------------------------------
#  DiTNoiseRater
# ---------------------------------------------------------------------------

class DiTNoiseRater(nn.Module):
    """
    Score noise samples via dual-stream DiT with joint attention.

    Architecture:
      1. Patchify x_0 and noise with independent PatchEmbed projections
      2. Add shared sin-cos positional embeddings + per-stream type embeddings
      3. Dual-stream DiT blocks: independent norm/modulation/MLP per stream,
         joint attention via sequence concatenation (enables cross-attention)
      4. After all blocks: noise tokens → mean pool → LayerNorm → linear → score

    Conditioning variants:
      condition='none': learnable null vector drives adaLN (no t/c information)
      condition='t':    timestep t drives adaLN
      condition='c':    class label c drives adaLN
      condition='tc':   t + c drives adaLN

    use_x0=False:       replaces x_0 input with zeros so the x_0 stream collapses
                        to learnable prompt-like tokens (no image-specific info).
    """

    def __init__(
        self,
        condition,
        use_x0=True,
        in_channels=4,
        input_size=32,
        patch_size=2,
        hidden_size=384,
        depth=12,
        num_heads=6,
        mlp_ratio=4.0,
        num_classes=1000,
        gradient_checkpointing=True,
        loss_profile_bins=0,
    ):
        super().__init__()
        assert condition in ("none", "t", "c", "tc")
        self.condition = condition
        self.use_x0 = use_x0
        self.gradient_checkpointing = gradient_checkpointing
        self.loss_profile_bins = loss_profile_bins

        self.x0_embedder = PatchEmbed(
            input_size, patch_size, in_channels, hidden_size, bias=True
        )
        self.noise_embedder = PatchEmbed(
            input_size, patch_size, in_channels, hidden_size, bias=True
        )
        num_patches = self.x0_embedder.num_patches
        self.num_patches = num_patches

        # Shared spatial pos embed (frozen sin-cos) + learnable type embeds
        self.pos_embed = nn.Parameter(
            torch.zeros(1, num_patches, hidden_size), requires_grad=False
        )
        self.type_embed_x0 = nn.Parameter(torch.zeros(1, 1, hidden_size))
        self.type_embed_noise = nn.Parameter(torch.zeros(1, 1, hidden_size))

        # Conditioning
        if "t" in condition:
            self.t_embedder = TimestepEmbedder(hidden_size)
        if "c" in condition:
            self.c_embedder = nn.Embedding(num_classes, hidden_size)
        if condition == "none":
            self.null_cond = nn.Parameter(torch.zeros(1, hidden_size))

        # Stage conditioning (loss profile)
        if loss_profile_bins > 0:
            self.stage_embedder = nn.Sequential(
                nn.Linear(loss_profile_bins, hidden_size, bias=True),
                nn.SiLU(),
                nn.Linear(hidden_size, hidden_size, bias=True),
            )

        # Dual-stream transformer blocks
        self.blocks = nn.ModuleList(
            [
                DualStreamDiTBlock(hidden_size, num_heads, mlp_ratio=mlp_ratio)
                for _ in range(depth)
            ]
        )

        # Output head (noise stream only)
        self.norm = nn.LayerNorm(hidden_size, eps=1e-6)
        self.head = nn.Linear(hidden_size, 1)

        self.initialize_weights()

    def initialize_weights(self):
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        self.apply(_basic_init)

        # Frozen sin-cos positional embedding
        pos_embed = _get_2d_sincos_pos_embed(
            self.pos_embed.shape[-1], int(self.num_patches**0.5)
        )
        self.pos_embed.data.copy_(
            torch.from_numpy(pos_embed).float().unsqueeze(0)
        )

        # PatchEmbed projections: xavier_uniform (treat Conv2d like Linear)
        for embedder in [self.x0_embedder, self.noise_embedder]:
            w = embedder.proj.weight.data
            nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
            nn.init.constant_(embedder.proj.bias, 0)

        # Type embeddings
        nn.init.normal_(self.type_embed_x0, std=0.02)
        nn.init.normal_(self.type_embed_noise, std=0.02)

        # Timestep MLP
        if hasattr(self, "t_embedder"):
            nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
            nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

        # Class embedding
        if hasattr(self, "c_embedder"):
            nn.init.normal_(self.c_embedder.weight, std=0.02)

        # Null conditioning
        if hasattr(self, "null_cond"):
            nn.init.normal_(self.null_cond, std=0.02)

        # # Zero-out adaLN modulation layers (adaLN-Zero init)
        # for block in self.blocks:
        #     nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
        #     nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        # # Zero-out output head so initial scores ≈ 0
        # nn.init.constant_(self.head.weight, 0)
        # nn.init.constant_(self.head.bias, 0)

        # adaLN modulation and output head keep xavier init from _basic_init.
        # Unlike generative DiT, the rater does NOT use adaLN-Zero (all-zeros)
        # because bilevel gradients are too indirect to push gates away from 0.

    def _embed_condition(self, t, c, loss_profile=None):
        if self.condition == "none":
            cond = self.null_cond.expand(t.shape[0], -1)
        elif self.condition == "t":
            cond = self.t_embedder(t)
        elif self.condition == "c":
            cond = self.c_embedder(c)
        else:
            cond = self.t_embedder(t) + self.c_embedder(c)

        if self.loss_profile_bins > 0:
            lp = loss_profile.unsqueeze(0).expand(t.shape[0], -1)  # [n_bins] → [B, n_bins]
            cond = cond + self.stage_embedder(lp)

        return cond

    def forward(self, x_t, t, noise, c, x_0, loss_profile=None):
        """
        Args:
            x_t:          [B, C, H, W] noised latents (kept for unified interface, unused here)
            t:            [B] integer timesteps
            noise:        [B, C, H, W] pure noise samples (epsilon)
            c:            [B] class labels
            x_0:          [B, C, H, W] clean latents
            loss_profile: [n_bins] optional stage conditioning vector (or None)
        Returns:
            scores: [B]
        """
        if not self.use_x0:
            x_0 = torch.zeros_like(noise)  # x_0 stream becomes learnable prompt tokens
        x0_tokens = (
            self.x0_embedder(x_0) + self.pos_embed + self.type_embed_x0
        )                                                       # [B, T, D]
        noise_tokens = (
            self.noise_embedder(noise) + self.pos_embed + self.type_embed_noise
        )                                                       # [B, T, D]

        cond = self._embed_condition(t, c, loss_profile)        # [B, D]

        for block in self.blocks:
            if self.gradient_checkpointing and self.training:
                x0_tokens, noise_tokens = torch_checkpoint(
                    block, x0_tokens, noise_tokens, cond,
                    use_reentrant=False,
                )
            else:
                x0_tokens, noise_tokens = block(
                    x0_tokens, noise_tokens, cond
                )

        pooled = self.norm(noise_tokens.mean(dim=1))            # [B, D]
        return self.head(pooled).squeeze(1)                     # [B]


if __name__ == "__main__":
    model = DiTNoiseRater(condition="tc")
    print(model)
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTotal params: {total:,}  Trainable: {trainable:,}")
