"""
Train a DiT model with noise-rater noise selection.

The rater picks one noise from K candidates per sample. The selected noise is
then used with the standard `diffusion.training_losses()` — identical to the
original DiT training pipeline.

With DummyNoiseRater (random selection), this is exactly equivalent to standard
DiT training regardless of K.
"""
import os
import sys
import uuid
import csv
from copy import deepcopy
from collections import OrderedDict
from datetime import datetime
from time import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.optim as optim
from torch.nn.parallel import DistributedDataParallel as DDP

# Match original DiT: enable TF32 on Ampere+ GPUs
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

from tqdm import tqdm

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from models import construct_dit_model
from rater import construct_noise_rater, DummyNoiseRater
from profiling import compute_loss_profile
from config import NoiseRaterConfig
from datasets import get_dataset_loaders, create_vae, encode_to_latents

_dit_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'DiT')
if _dit_path not in sys.path:
    sys.path.insert(0, _dit_path)

from diffusion import create_diffusion  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers (from DiT/train.py)
# ---------------------------------------------------------------------------

@torch.no_grad()
def update_ema(ema_model, model, decay):
    ema_params = OrderedDict(ema_model.named_parameters())
    model_params = OrderedDict(model.named_parameters())
    for name, param in model_params.items():
        ema_params[name].mul_(decay).add_(param.data, alpha=1 - decay)


# ---------------------------------------------------------------------------
# Noise selection
# ---------------------------------------------------------------------------

@torch.no_grad()
def select_noise(noise_rater, diffusion, noises, x_0, t, y, K, loss_profile=None):
    """
    Select one noise per sample from K candidates using the rater.

    Args:
        noise_rater: the rater model (or DummyNoiseRater)
        diffusion:   diffusion process (for q_sample)
        noises: [B*K, C, H, W] noise candidates
        x_0:    [B, C, H, W] clean latents
        t:      [B] timesteps
        y:      [B] class labels
        K:      number of candidates per sample

    Returns:
        selected_noise: [B, C, H, W] one noise per sample
    """
    B = x_0.shape[0]

    if isinstance(noise_rater, DummyNoiseRater):
        idx = torch.randint(0, K, (B,), device=x_0.device)
    else:
        x_0_rep = x_0.repeat_interleave(K, dim=0)  # [B*K, C, H, W]
        t_rep = t.repeat_interleave(K, dim=0)       # [B*K]
        y_rep = y.repeat_interleave(K, dim=0)       # [B*K]
        x_t = diffusion.q_sample(x_0_rep, t_rep, noise=noises)  # [B*K, C, H, W]
        ratings = noise_rater(x_t, t_rep, noises, y_rep, x_0_rep, loss_profile=loss_profile)  # [B*K]
        ratings = ratings.view(B, K)                 # [B, K]
        idx = ratings.argmax(dim=1)                  # [B]

    noises_bk = noises.view(B, K, *noises.shape[1:])  # [B, K, C, H, W]
    selected = noises_bk[torch.arange(B, device=x_0.device), idx]  # [B, C, H, W]
    return selected


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------

def run_dit_training(config: NoiseRaterConfig):
    """
    Train a DiT model with noise-rater noise selection.

    Each training step:
      1. Sample a batch of (x_0, y) and timesteps t
      2. Sample K noise candidates per sample
      3. Noise rater selects one noise per sample
      4. Train with diffusion.training_losses() using the selected noise
         (identical to standard DiT training)
    """
    # --- DDP setup ---
    if config.use_ddp:
        dist.init_process_group("nccl")
        rank = dist.get_rank()
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        device = torch.device("cuda", local_rank)
        world_size = dist.get_world_size()
        assert config.batch_size % world_size == 0, f"batch_size ({config.batch_size}) % world_size ({world_size}) must be 0"
        torch.cuda.set_device(device)
        torch.manual_seed(config.seed * world_size + rank)  # repro seed
    else:
        rank, world_size = 0, 1
        device = torch.device(config.device)

    # --- Determine run directory ---
    resume_step = 0
    if config.dit_resume_checkpoint is not None:
        ckpt_data = torch.load(config.dit_resume_checkpoint, map_location=device)
        resume_step = ckpt_data["step"]
        # Infer run_dir from checkpoint path: .../checkpoints/0005000.pt -> ...
        run_dir = os.path.dirname(os.path.dirname(os.path.abspath(config.dit_resume_checkpoint)))
        ckpt_dir = os.path.join(run_dir, "checkpoints")
        if rank == 0:
            print(f"Resuming from step {resume_step}: {config.dit_resume_checkpoint}")
            print(f"Experiment directory: {run_dir}")
    else:
        ckpt_data = None
        if config.run_name:
            run_id = config.run_name
        else:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M")
            safe_name = config.dit_model_name.replace("/", "-")
            run_id = f"dit_{safe_name}_{timestamp}_{str(uuid.uuid4())[:8]}"
        run_dir = os.path.join(config.output_dir, run_id)
        ckpt_dir = os.path.join(run_dir, "checkpoints")
        if rank == 0:
            if os.path.exists(run_dir):
                backup = run_dir + "_old_" + datetime.now().strftime("%Y%m%d_%H%M%S")
                os.rename(run_dir, backup)
                print(f"Moved existing run dir to {backup}")
            os.makedirs(ckpt_dir)
            config.save_json(os.path.join(run_dir, "config.json"))
        if config.use_ddp:
            dist.barrier()
        if rank == 0:
            print(f"Run ID: {run_id}")
            print(f"Experiment directory: {run_dir}")

    # --- Models ---
    model = construct_dit_model(config, learn_sigma=config.dit_learn_sigma).to(device)
    if config.use_ddp:
        model = DDP(model, device_ids=[local_rank])
    ema = deepcopy(model.module if config.use_ddp else model).to(device)
    ema.eval()
    for p in ema.parameters():
        p.requires_grad_(False)

    # --- Optimizer (same as original DiT: AdamW, lr=1e-4, no weight decay) ---
    optimizer = optim.AdamW(model.parameters(), lr=config.dit_lr, weight_decay=0)

    # --- Load checkpoint state ---
    unwrapped = model.module if config.use_ddp else model
    if ckpt_data is not None:
        # Full resume: restore model + EMA + optimizer
        unwrapped.load_state_dict(ckpt_data["model"])
        ema.load_state_dict(ckpt_data["ema"])
        optimizer.load_state_dict(ckpt_data["opt"])
    elif config.dit_init_checkpoint is not None:
        # Warm-start from pretrained weights
        from models import _load_dit_weights
        _load_dit_weights(unwrapped, config.dit_init_checkpoint, device=device)
        if config.dit_init_resume_opt:
            # Also restore optimizer + EMA state (but keep step = 0)
            init_ckpt = torch.load(config.dit_init_checkpoint, map_location=device)
            ema.load_state_dict(init_ckpt["ema"])
            optimizer.load_state_dict(init_ckpt["opt"])
            del init_ckpt
            if rank == 0:
                print(f"Initialized DiT weights + optimizer + EMA from {config.dit_init_checkpoint}")
        else:
            update_ema(ema, unwrapped, decay=0)
            if rank == 0:
                print(f"Initialized DiT weights from {config.dit_init_checkpoint}")
    else:
        update_ema(ema, unwrapped, decay=0)  # initialize EMA = model

    param_count = sum(p.numel() for p in unwrapped.parameters())
    if rank == 0:
        print(f"DiT parameters: {param_count:,}")

    # --- Noise rater (frozen, used only for noise selection) ---
    noise_rater = construct_noise_rater(config).to(device)
    if config.noise_rater_checkpoint is not None:
        noise_rater.load_state_dict(
            torch.load(config.noise_rater_checkpoint, map_location=device)
        )
        if rank == 0:
            print(f"Loaded noise rater from {config.noise_rater_checkpoint}")
    noise_rater.eval()
    for p in noise_rater.parameters():
        p.requires_grad_(False)

    is_dummy = isinstance(noise_rater, DummyNoiseRater)
    K = config.num_noise_samples
    loss_profile = None  # initialized on first profile_every interval

    # --- Diffusion ---
    diffusion = create_diffusion(
        timestep_respacing="",
        diffusion_steps=config.diffusion_steps,
        learn_sigma=config.dit_learn_sigma,
    )

    # --- Dataset (no val split — matches original DiT) ---
    distributed_arg = (rank, world_size) if config.use_ddp else False
    train_loader, _, needs_vae = get_dataset_loaders(config, need_val=False, distributed=distributed_arg)
    vae = create_vae(config, device=device) if needs_vae else None
    train_iterator = iter(train_loader)

    # --- Logging setup ---
    csv_path = os.path.join(run_dir, "train_loss.csv")
    loss_history = []
    if resume_step > 0 and os.path.exists(csv_path):
        if rank == 0:
            with open(csv_path, mode="r") as f:
                reader = csv.reader(f)
                next(reader)  # skip header
                for row in reader:
                    loss_history.append(float(row[1]))
            print(f"Loaded {len(loss_history)} previous loss entries from CSV")
    else:
        if rank == 0:
            with open(csv_path, mode="w", newline="") as f:
                csv.writer(f).writerow(["step", "loss"])

    running_loss = 0.0
    log_steps = 0
    start_time = time()

    if rank == 0:
        print(
            f"Starting DiT training:\n"
            f"  Model: {config.dit_model_name} "
            f"(learn_sigma={config.dit_learn_sigma})\n"
            f"  Noise rater: {config.noise_rater_model_name} "
            f"({'dummy/random' if is_dummy else 'trained'})\n"
            f"  K={K} noise candidates per sample\n"
            f"  LR={config.dit_lr}, Batch={config.batch_size}\n"
            f"  Total steps: {config.dit_total_steps}\n"
            f"  Device: {device}"
        )

    model.train()
    data_epoch = 0

    start_step = resume_step + 1
    for step in tqdm(range(start_step, config.dit_total_steps + 1), desc="Training DiT",
                     initial=resume_step, total=config.dit_total_steps, disable=(rank != 0)):
        # --- Get batch ---
        try:
            x_0, y = next(train_iterator)
        except StopIteration:
            if config.use_ddp and hasattr(train_loader.sampler, "set_epoch"):
                train_loader.sampler.set_epoch(data_epoch)
                data_epoch += 1
            train_iterator = iter(train_loader)
            x_0, y = next(train_iterator)

        x_0 = x_0.to(device)
        y = y.to(device)
        if vae is not None:
            x_0 = encode_to_latents(vae, x_0)
        B = x_0.shape[0]

        # --- Sample timesteps ---
        t = torch.randint(0, diffusion.num_timesteps, (B,), device=device)

        # --- Recompute loss profile for stage-adaptive rater ---
        if config.profile_every > 0 and (step - 1) % config.profile_every == 0:
            loss_profile = compute_loss_profile(
                model, diffusion, train_loader, config.loss_profile_bins,
                num_batches=10, device=device, vae=vae,
            )
            if rank == 0:
                tqdm.write(f"  [Step {step}] Updated loss profile: {loss_profile.tolist()}")

        # --- Sample K noise candidates and let rater pick one ---
        if config.rater_ratio < 1.0 and not is_dummy:
            n_rater = int(B * config.rater_ratio)
            rater_noises = torch.randn(n_rater * K, *x_0.shape[1:], device=device)
            rater_noise = select_noise(noise_rater, diffusion, rater_noises, x_0[:n_rater], t[:n_rater], y[:n_rater], K, loss_profile=loss_profile)
            random_noise = torch.randn(B - n_rater, *x_0.shape[1:], device=device)
            noise = torch.cat([rater_noise, random_noise], dim=0)
        else:
            all_noises = torch.randn(B * K, *x_0.shape[1:], device=device)
            noise = select_noise(noise_rater, diffusion, all_noises, x_0, t, y, K, loss_profile=loss_profile)

        # --- Standard DiT training loss (identical to DiT/train.py) ---
        model_kwargs = dict(y=y)
        loss_dict = diffusion.training_losses(model, x_0, t, model_kwargs, noise=noise)
        loss = loss_dict["loss"].mean()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        update_ema(ema, unwrapped, decay=config.dit_ema_decay)

        # --- Logging ---
        loss_val = loss.item()
        running_loss += loss_val
        log_steps += 1
        loss_history.append(loss_val)

        if rank == 0:
            with open(csv_path, mode="a", newline="") as f:
                csv.writer(f).writerow([step, loss_val])

        if step % config.dit_log_every == 0:
            avg_loss = running_loss / log_steps
            if config.use_ddp:
                torch.cuda.synchronize()
                avg_t = torch.tensor(avg_loss, device=device)
                dist.all_reduce(avg_t, op=dist.ReduceOp.SUM)
                avg_loss = avg_t.item() / world_size
            elapsed = time() - start_time
            steps_per_sec = log_steps / elapsed
            if rank == 0:
                tqdm.write(
                    f"  [Step {step}/{config.dit_total_steps}] "
                    f"Loss: {avg_loss:.4f}, "
                    f"Steps/sec: {steps_per_sec:.2f}"
                )
            running_loss = 0.0
            log_steps = 0
            start_time = time()

        # --- Checkpoint + loss plot ---
        if step % config.dit_ckpt_every == 0:
            if rank == 0:
                ckpt = {
                    "model": unwrapped.state_dict(),
                    "ema": ema.state_dict(),
                    "opt": optimizer.state_dict(),
                    "step": step,
                    "config": {
                        "dit_model_name": config.dit_model_name,
                        "image_size": config.image_size,
                        "num_classes": config.num_classes,
                        "dit_learn_sigma": config.dit_learn_sigma,
                        "num_noise_samples": config.num_noise_samples,
                    },
                }
                ckpt_path = os.path.join(ckpt_dir, f"{step:07d}.pt")
                torch.save(ckpt, ckpt_path)
                _save_loss_plot(loss_history, K, run_dir)
                tqdm.write(f"  Saved checkpoint & loss plot at step {step}")
            if config.use_ddp:
                dist.barrier()

    # --- Save final checkpoint + plot ---
    if rank == 0:
        final_ckpt = {
            "model": unwrapped.state_dict(),
            "ema": ema.state_dict(),
            "opt": optimizer.state_dict(),
            "step": config.dit_total_steps,
            "config": {
                "dit_model_name": config.dit_model_name,
                "image_size": config.image_size,
                "num_classes": config.num_classes,
                "dit_learn_sigma": config.dit_learn_sigma,
                "num_noise_samples": config.num_noise_samples,
            },
        }
        final_path = os.path.join(ckpt_dir, "final.pt")
        torch.save(final_ckpt, final_path)
        _save_loss_plot(loss_history, K, run_dir)
        print(f"Saved final checkpoint to {final_path}")
        print("\nTraining complete!")
    if config.use_ddp:
        dist.destroy_process_group()
    return model, ema


def _save_loss_plot(loss_history, K, run_dir):
    """Save / overwrite the loss curve plot."""
    if len(loss_history) == 0:
        return
    plt.figure(figsize=(10, 5))
    plt.plot(loss_history, alpha=0.3, label="per-step")
    window = min(100, len(loss_history) // 5 + 1)
    if window > 1:
        smoothed = np.convolve(
            loss_history, np.ones(window) / window, mode="valid"
        )
        plt.plot(range(window - 1, len(loss_history)), smoothed,
                 label=f"smoothed (w={window})")
    plt.xlabel("Step")
    plt.ylabel("Loss")
    plt.title(f"DiT Training Loss (K={K})")
    plt.legend()
    plt.grid(True, linestyle=":")
    plot_path = os.path.join(run_dir, "train_loss.png")
    plt.savefig(plot_path, bbox_inches="tight", dpi=150)
    plt.close()
