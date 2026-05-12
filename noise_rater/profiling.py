"""
Loss profile computation for stage-adaptive noise rating.

Computes a z-score-normalized per-timestep-bin loss vector that summarizes
the current training stage of a diffusion model.
"""

import torch


def mean_flat(tensor):
    """Take the mean over all non-batch dimensions."""
    return tensor.mean(dim=list(range(1, len(tensor.shape))))


@torch.no_grad()
def compute_loss_profile(model, diffusion, data_loader, n_bins, num_batches, device, vae=None):
    """
    Compute a z-score-normalized per-timestep-bin loss profile.

    Runs num_batches forward passes, bins the per-sample MSE by timestep,
    and returns a [n_bins] vector.
    """
    from datasets import encode_to_latents

    profile_sum = torch.zeros(n_bins, device=device)
    profile_count = torch.zeros(n_bins, device=device)
    data_iter = iter(data_loader)
    was_training = model.training
    model.eval()

    for _ in range(num_batches):
        try:
            x_0, y = next(data_iter)
        except StopIteration:
            data_iter = iter(data_loader)
            x_0, y = next(data_iter)

        x_0 = x_0.to(device)
        y = y.to(device)
        if vae is not None:
            x_0 = encode_to_latents(vae, x_0)
        B = x_0.shape[0]

        t = torch.randint(0, diffusion.num_timesteps, (B,), device=device)
        noise = torch.randn_like(x_0)
        x_t = diffusion.q_sample(x_0, t, noise=noise)

        raw_model = model.module if hasattr(model, 'module') else model
        eps_pred = raw_model(x_t, t, y)
        if hasattr(raw_model, 'learn_sigma') and raw_model.learn_sigma:
            eps_pred = eps_pred[:, :x_0.shape[1]]
        per_loss = mean_flat((noise - eps_pred) ** 2)

        bin_idx = (t.float() / (diffusion.num_timesteps / n_bins)).long().clamp(0, n_bins - 1)
        profile_sum.scatter_add_(0, bin_idx, per_loss)
        profile_count.scatter_add_(0, bin_idx, torch.ones_like(per_loss))

    if was_training:
        model.train()

    bin_mean = profile_sum / profile_count.clamp(min=1)
    mu = bin_mean.mean()
    std = bin_mean.std().clamp(min=1e-6)
    return (bin_mean - mu) / std
