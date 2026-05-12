import os
import csv
import sys
import uuid
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.optim as optim

# Disable optimized SDPA backends that don't support create_graph=True
# (needed for differentiable inner loop / second-order gradients)
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)

from tqdm import tqdm

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from torch.func import functional_call, grad as func_grad, jvp as func_jvp

# Import local modules FIRST (before touching sys.path)
import random as _random

from models import construct_inner_model
from rater import construct_noise_rater
from profiling import compute_loss_profile
from config import NoiseRaterConfig
from inner_optim import sgd_update, adam_update
from datasets import get_dataset_loaders, create_vae, encode_to_latents

# Now add DiT to path for the diffusion package (no name collision with local modules)
_dit_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'DiT')
if _dit_path not in sys.path:
    sys.path.insert(0, _dit_path)

from diffusion import create_diffusion  # noqa: E402


@dataclass
class LoggingContext:
    run_id: str
    outer_loss: list[float] = field(default_factory=list)


def mean_flat(tensor):
    """Take the mean over all non-batch dimensions."""
    return tensor.mean(dim=list(range(1, len(tensor.shape))))


def call_with_fast(model, fast_params, *args):
    """
    Call model with fast (differentiable) params, replacing the original params.

    Handles DiT's mix of trainable params, frozen params (e.g. pos_embed),
    and buffers correctly: only the trainable params in fast_params are overridden.
    """
    all_state = {}
    all_state.update(dict(model.named_buffers()))
    all_state.update(dict(model.named_parameters()))
    # Override trainable params with fast versions
    all_state.update(fast_params)
    return functional_call(model, all_state, args, strict=False)


# ---------------------------------------------------------------------------
# MixFlow-MG: forward-over-reverse differentiation for bilevel optimization
# (Kemaev et al., "Scalable Meta-Learning via Mixed-Mode Differentiation", 2025)
# ---------------------------------------------------------------------------

def _make_fwdrev_inner_grad(inner_model, param_names):
    """
    Create a gradient function with forward-over-reverse backward (MixFlow-MG).

    Replaces the default reverse-over-reverse Hessian-vector product in bilevel
    optimization with jvp(grad(L)) — significantly more memory-efficient and
    can be up to 25% faster in wall-clock time.

    Returns:
        compute_grad(fast_params, weights, x_t, t_rep, y_rep, noises)
            -> (grads_dict, inner_loss_scalar)
    """
    n_params = len(param_names)
    diff_argnums = tuple(range(n_params + 1))

    class _FwdRevGrad(torch.autograd.Function):
        @staticmethod
        def forward(ctx, *flat_inputs):
            # flat_inputs: (*param_values, weights, x_t, t_rep, y_rep, noises)
            param_values = flat_inputs[:n_params]
            weights = flat_inputs[n_params]
            x_t, t_rep, y_rep, noises = flat_inputs[n_params + 1:]

            ctx.save_for_backward(*flat_inputs)

            with torch.enable_grad():
                pv = tuple(p.detach().requires_grad_(True) for p in param_values)
                fp = dict(zip(param_names, pv))
                eps_pred = call_with_fast(inner_model, fp, x_t, t_rep, y_rep)
                if hasattr(inner_model, 'learn_sigma') and inner_model.learn_sigma:
                    C = noises.shape[1]
                    eps_pred = eps_pred[:, :C]
                per_loss = mean_flat((noises - eps_pred) ** 2)
                loss_val = (per_loss * weights).sum()
                grads = torch.autograd.grad(loss_val, pv)

            inner_loss = loss_val.detach()
            ctx.mark_non_differentiable(inner_loss)
            return (*tuple(g.detach() for g in grads), inner_loss)

        @staticmethod
        def backward(ctx, *all_cotangents):
            cotangents = all_cotangents[:n_params]

            saved = ctx.saved_tensors
            param_values = saved[:n_params]
            weights = saved[n_params]
            x_t, t_rep, y_rep, noises = saved[n_params + 1:]

            def loss_fn(*pvs_and_w):
                pvs = pvs_and_w[:n_params]
                w = pvs_and_w[n_params]
                fp = dict(zip(param_names, pvs))
                eps_pred = call_with_fast(inner_model, fp, x_t, t_rep, y_rep)
                if hasattr(inner_model, 'learn_sigma') and inner_model.learn_sigma:
                    C = noises.shape[1]
                    eps_pred = eps_pred[:, :C]
                per_loss = mean_flat((noises - eps_pred) ** 2)
                return (per_loss * w).sum()

            grad_fn = func_grad(loss_fn, argnums=diff_argnums)
            primals = (*param_values, weights)
            tangents = (*cotangents, torch.zeros_like(weights))
            _, hvp = func_jvp(grad_fn, primals, tangents)

            return (*hvp[:n_params], hvp[n_params], None, None, None, None)

    def compute_grad(fast_params, weights, x_t, t_rep, y_rep, noises):
        param_values = tuple(fast_params[name] for name in param_names)
        results = _FwdRevGrad.apply(*param_values, weights, x_t, t_rep, y_rep, noises)
        grads_dict = dict(zip(param_names, results[:n_params]))
        inner_loss_val = results[n_params].item()
        return grads_dict, inner_loss_val

    return compute_grad


# ---------------------------------------------------------------------------
# Inner loop: differentiable SGD with noise-rater-weighted diffusion loss
# ---------------------------------------------------------------------------

def inner_unroll_differentiable(
    config: NoiseRaterConfig,
    inner_model: nn.Module,
    noise_rater: nn.Module,
    diffusion,
    prefetched_batches: list,
    T: int,
    vae=None,
    use_mixflow_mg=True,
    loss_profile=None,
):
    """
    Run T differentiable SGD steps on the inner DiT model.

    For each training batch:
      1. Sample one timestep t per data point
      2. Sample K different noises per data point
      3. Noise rater scores each noise → softmax weights across K per sample
      4. Compute weighted diffusion loss and differentiable SGD update

    When use_mixflow_mg=True (default), uses forward-over-reverse differentiation
    (jvp(grad(L))) for the Hessian-vector products in the outer backward pass,
    replacing the default reverse-over-reverse mode for significantly lower memory.
    Set use_mixflow_mg=False to fall back to standard reverse-over-reverse.

    Args:
        prefetched_batches: list of (x_0, y) tuples, length >= T.
            All inner models share the same batches so the only source of
            diversity across the population is the model initialisation.

    Returns the fast params and inner metrics.
    """
    inner_model.train()
    noise_rater.train()

    # Initialize fast params from inner model's TRAINABLE parameters only
    # (DiT has frozen params like pos_embed that should not be updated)
    fast_params = {
        name: p.clone().detach().requires_grad_(True)
        for name, p in inner_model.named_parameters()
        if p.requires_grad
    }

    param_names = list(fast_params.keys())

    # Inner optimizer: default SGD (back-compat). Adam/AdamW require T=1 (memory)
    # and cannot use MixFlow-MG (its HVP formula is derived only for SGD).
    inner_opt = getattr(config, "inner_optimizer", "sgd")
    inner_wd = getattr(config, "inner_weight_decay", 0.0)
    # m_state / v_state only allocated for adam/adamw; SGD path never touches them.
    m_state = v_state = None
    if inner_opt != "sgd":
        assert T == 1, (
            f"inner_optimizer={inner_opt!r} requires inner_steps=1 (got {T}); "
            f"activations scale linearly with T under reverse-over-reverse."
        )
        use_mixflow_mg = False
        m_state = {name: torch.zeros_like(p) for name, p in fast_params.items()}
        v_state = {name: torch.zeros_like(p) for name, p in fast_params.items()}

    fwdrev_grad = _make_fwdrev_inner_grad(inner_model, param_names) if use_mixflow_mg else None

    K = config.num_noise_samples
    tau = 0.5  # softmax temperature

    # Accumulators for monitoring metrics (detached, no graph impact)
    _inner_losses = []
    _ratings_means = []
    _ratings_stds = []
    _weights_maxs = []
    _weights_entropies = []

    for t_iter in range(T):
        # --- Use prefetched train batch (shared across all inner models) ---
        x_0, y = prefetched_batches[t_iter]

        x_0 = x_0.to(config.device)
        y = y.to(config.device)
        if vae is not None:
            x_0 = encode_to_latents(vae, x_0)
        B = x_0.shape[0]

        # --- Sample one timestep per data point (full range for inner training) ---
        t = torch.randint(0, diffusion.num_timesteps, (B,), device=config.device)

        # --- Replicate each sample K times for multiple noise samples ---
        # After this, the batch looks like:
        #   [img0_noise0, img0_noise1, ..., img0_noiseK-1,
        #    img1_noise0, img1_noise1, ..., img1_noiseK-1, ...]
        x_0_rep = x_0.repeat_interleave(K, dim=0)  # [B*K, C, H, W]
        t_rep = t.repeat_interleave(K, dim=0)       # [B*K]
        y_rep = y.repeat_interleave(K, dim=0)       # [B*K]

        # --- Sample K different noises per data point ---
        noises = torch.randn_like(x_0_rep)          # [B*K, C, H, W]

        # --- Forward diffusion: q_sample (before rater, since rater takes x_t) ---
        x_t = diffusion.q_sample(x_0_rep, t_rep, noise=noises)  # [B*K, C, H, W]

        # --- Noise rater scores each noised latent ---
        raw_ratings = noise_rater(x_t, t_rep, noises, y_rep, x_0_rep, loss_profile=loss_profile)  # [B*K]
        ratings = raw_ratings.view(B, K)                  # [B, K]

        ratings = ratings - ratings.mean(dim=1, keepdim=True)
        ratings = ratings / (ratings.std(dim=1, keepdim=True) + 1e-6)
        
        weights = torch.softmax(ratings / tau, dim=1)     # [B, K]

        # --- Collect monitoring metrics (detached) ---
        with torch.no_grad():
            rr = raw_ratings.view(B, K)
            _ratings_means.append(rr.mean().item())
            _ratings_stds.append(rr.std().item())
            _weights_maxs.append(weights.max(dim=1).values.mean().item())
            w_clamped = weights.clamp(min=1e-8)
            _weights_entropies.append(-(w_clamped * w_clamped.log()).sum(dim=1).mean().item())

        weights = weights.view(B * K) / B                  # [B*K], mean over samples

        # --- Differentiable SGD step ---
        if fwdrev_grad is not None:
            # MixFlow-MG: gradient with fwd-over-rev HVP backward
            grads_dict, inner_loss_val = fwdrev_grad(
                fast_params, weights, x_t, t_rep, y_rep, noises,
            )
            _inner_losses.append(inner_loss_val)

            # Gradient clipping (per-tensor clamp)
            if config.grad_clip_norm is not None and config.grad_clip_norm > 0:
                grads_dict = {
                    name: torch.clamp(g, -config.grad_clip_norm, config.grad_clip_norm)
                    for name, g in grads_dict.items()
                }

            # Gradient normalization (stage-invariant step size)
            if config.normalize_inner_grad:
                total_norm = torch.sqrt(sum(g.pow(2).sum() for g in grads_dict.values()))
                grads_dict = {
                    name: g / (total_norm + 1e-8)
                    for name, g in grads_dict.items()
                }

            # Inner update — MixFlow-MG branch is SGD-only (enforced by assert above)
            fast_params = sgd_update(fast_params, grads_dict, config.inner_lr)
        else:
            # Standard reverse-over-reverse (Algorithm 1)

            # --- Inner DiT forward with fast params ---
            eps_pred = call_with_fast(inner_model, fast_params, x_t, t_rep, y_rep)

            # Handle learned-sigma models (output is [B*K, 2*C, H, W])
            if hasattr(inner_model, 'learn_sigma') and inner_model.learn_sigma:
                C = x_0.shape[1]
                eps_pred = eps_pred[:, :C]

            # --- Per-noise MSE loss ---
            per_loss = mean_flat((noises - eps_pred) ** 2)  # [B*K]

            # --- Weighted loss (weights pre-scaled by 1/B, so .sum() gives mean over samples) ---
            inner_loss = (per_loss * weights).sum()

            _inner_losses.append(inner_loss.detach().item())

            grads = torch.autograd.grad(
                inner_loss, list(fast_params.values()),
                create_graph=True, retain_graph=True,
            )

            # Gradient clipping (per-tensor clamp)
            if config.grad_clip_norm is not None and config.grad_clip_norm > 0:
                grads = [
                    torch.clamp(g, -config.grad_clip_norm, config.grad_clip_norm)
                    for g in grads
                ]

            # Gradient normalization (stage-invariant step size)
            if config.normalize_inner_grad:
                total_norm = torch.sqrt(sum(g.pow(2).sum() for g in grads))
                grads = [g / (total_norm + 1e-8) for g in grads]

            # Convert list → dict once, right before the helper call
            grads_dict = dict(zip(param_names, grads))

            # Inner update — dispatch on config.inner_optimizer
            if inner_opt == "sgd":
                fast_params = sgd_update(fast_params, grads_dict, config.inner_lr)
            else:
                # inner_opt ∈ {"adam", "adamw"}; adamw just turns on weight_decay
                wd = inner_wd if inner_opt == "adamw" else 0.0
                fast_params, m_state, v_state = adam_update(
                    fast_params, m_state, v_state,
                    grads_dict,
                    lr=config.inner_lr, step=t_iter + 1,
                    weight_decay=wd,
                )

    def _avg(lst):
        return sum(lst) / len(lst) if lst else 0.0

    inner_metrics = {
        "inner_loss": _avg(_inner_losses),
        "ratings_mean": _avg(_ratings_means),
        "ratings_std": _avg(_ratings_stds),
        "weights_max": _avg(_weights_maxs),
        "weights_entropy": _avg(_weights_entropies),
    }

    return fast_params, inner_metrics


# ---------------------------------------------------------------------------
# Outer loop: evaluate fast params on clean val set, update noise rater
# ---------------------------------------------------------------------------

def outer_loop_step(
    config: NoiseRaterConfig,
    logging_context: LoggingContext,
    noise_rater,
    outer_optimizer,
    inner_models,
    diffusion,
    train_iterator,
    val_iterator,
    train_loader,
    val_loader,
    vae=None,
    world_size=1,
    loss_profiles=None,
):
    """
    One meta-update step:
      1. Inner-unroll each model in the population
      2. Evaluate on a shared val batch (standard diffusion loss, no weighting)
      3. Backprop through to update noise_rater
    """
    noise_rater.train()
    for m in inner_models:
        m.train()

    # --- Get one shared val batch ---
    try:
        outer_x0, outer_y = next(val_iterator)
    except StopIteration:
        val_iterator = iter(val_loader)
        outer_x0, outer_y = next(val_iterator)

    outer_x0 = outer_x0.to(config.device)
    outer_y = outer_y.to(config.device)
    if vae is not None:
        outer_x0 = encode_to_latents(vae, outer_x0)
    B = outer_x0.shape[0]

    # Sample timesteps for outer eval (optionally restricted to a subrange)
    t_low = int(config.timestep_min_frac * diffusion.num_timesteps)
    t_high = int(config.timestep_max_frac * diffusion.num_timesteps) or diffusion.num_timesteps
    outer_t = torch.randint(t_low, t_high, (B,), device=config.device)

    M = config.num_outer_noise_samples

    # --- Prefetch training batches (shared across all inner models) ---
    # All inner models unroll on the same data so the only diversity comes
    # from model initialisation (e.g. different checkpoint stages).
    prefetched_batches = []
    for _ in range(config.inner_steps):
        try:
            batch = next(train_iterator)
        except StopIteration:
            train_iterator = iter(train_loader)
            batch = next(train_iterator)
        prefetched_batches.append(batch)

    # --- Inner unroll + outer eval for each model in the population ---
    outer_losses = []
    all_inner_metrics = []
    for i, model in enumerate(inner_models):
        lp = loss_profiles[i] if loss_profiles is not None else None
        fast_params, inner_metrics = inner_unroll_differentiable(
            config, model, noise_rater, diffusion,
            prefetched_batches, config.inner_steps,
            vae=vae,
            loss_profile=lp,
        )
        all_inner_metrics.append(inner_metrics)

        # Evaluate on val batch using fast params, averaged over M noise samples
        model.eval()
        noise_losses = []
        for _ in range(M):
            outer_noise = torch.randn_like(outer_x0)
            outer_xt = diffusion.q_sample(outer_x0, outer_t, noise=outer_noise)
            outer_eps_pred = call_with_fast(model, fast_params, outer_xt, outer_t, outer_y)

            if hasattr(model, 'learn_sigma') and model.learn_sigma:
                C = outer_x0.shape[1]
                outer_eps_pred = outer_eps_pred[:, :C]

            noise_losses.append(mean_flat((outer_noise - outer_eps_pred) ** 2).mean())

        outer_loss = torch.stack(noise_losses).mean()
        outer_losses.append(outer_loss)

        # Online inner-state accumulation: write fast_params back into inner_model
        # so the next meta_step's inner_unroll starts from the post-unroll state.
        if config.sync_fast_to_inner:
            with torch.no_grad():
                for name, p in model.named_parameters():
                    if name in fast_params:
                        p.copy_(fast_params[name].detach())

    average_outer_loss = torch.mean(torch.stack(outer_losses))

    # --- Meta-step: update noise rater ---
    outer_optimizer.zero_grad()
    for outer_loss in outer_losses:
        (outer_loss / len(outer_losses)).backward()

    # All-reduce rater gradients across GPUs (each GPU evaluated on different val shard)
    if world_size > 1:
        for param in noise_rater.parameters():
            if param.grad is not None:
                dist.all_reduce(param.grad, op=dist.ReduceOp.SUM)
                param.grad /= world_size

    rater_grad_norm = torch.nn.utils.clip_grad_norm_(
        noise_rater.parameters(), 1.0
    ).item()
    outer_optimizer.step()

    # --- Aggregate metrics across inner models ---
    def _avg_key(dicts, key):
        return sum(d[key] for d in dicts) / len(dicts)

    # All-reduce outer loss for consistent logging across GPUs
    outer_loss_val = average_outer_loss.item()
    if world_size > 1:
        loss_tensor = torch.tensor(outer_loss_val, device=config.device)
        dist.all_reduce(loss_tensor, op=dist.ReduceOp.SUM)
        outer_loss_val = loss_tensor.item() / world_size

    step_metrics = {
        "outer_loss": outer_loss_val,
        "inner_loss": _avg_key(all_inner_metrics, "inner_loss"),
        "ratings_mean": _avg_key(all_inner_metrics, "ratings_mean"),
        "ratings_std": _avg_key(all_inner_metrics, "ratings_std"),
        "weights_max": _avg_key(all_inner_metrics, "weights_max"),
        "weights_entropy": _avg_key(all_inner_metrics, "weights_entropy"),
        "rater_grad_norm": rater_grad_norm,
    }

    logging_context.outer_loss.append(step_metrics["outer_loss"])
    return step_metrics, train_iterator, val_iterator


# ---------------------------------------------------------------------------
# Main meta-training orchestrator
# ---------------------------------------------------------------------------

def run_meta_training(config: NoiseRaterConfig):
    """
    Initializes models and runs the main meta-training loop.

    With use_ddp=True (launch via torchrun), all GPUs run identical inner_unroll
    (same training data, same CUDA RNG → identical fast_params) while each GPU
    evaluates a different validation shard. Rater gradients are all-reduced,
    making this strictly equivalent to a single-GPU run with world_size× larger
    validation batch.
    """
    # --- DDP setup ---
    if config.use_ddp:
        dist.init_process_group("nccl")
        rank = dist.get_rank()
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        device = torch.device("cuda", local_rank)
        world_size = dist.get_world_size()
        torch.cuda.set_device(device)
        config.device = str(device)
    else:
        rank, world_size = 0, 1
        device = torch.device(config.device)

    if config.run_name:
        run_id = config.run_name
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M")
        safe_name = config.dit_model_name.replace("/", "-")
        run_id = f"noise_{safe_name}_{timestamp}_{str(uuid.uuid4())[:8]}"

    logging_context = LoggingContext(run_id=run_id)

    run_dir = os.path.join(config.output_dir, run_id)
    if rank == 0:
        if os.path.exists(run_dir):
            backup = run_dir + "_old_" + datetime.now().strftime("%Y%m%d_%H%M%S")
            os.rename(run_dir, backup)
            print(f"Moved existing run dir to {backup}")
        print(f"Run ID: {run_id}")
        os.makedirs(run_dir)
        config.save_json(os.path.join(run_dir, "config.json"))
    if config.use_ddp:
        dist.barrier()

    # --- Setup noise rater and optimizer ---
    noise_rater = construct_noise_rater(config).to(device)
    if config.noise_rater_checkpoint is not None:
        noise_rater.load_state_dict(
            torch.load(config.noise_rater_checkpoint, map_location=device)
        )
        if rank == 0:
            print(f"Warm-started noise rater from {config.noise_rater_checkpoint}")
    outer_optimizer = optim.Adam(noise_rater.parameters(), lr=config.outer_lr)

    # --- EMA of noise rater (optional) ---
    use_ema = config.rater_ema_decay > 0
    if use_ema:
        ema_rater = deepcopy(noise_rater).eval()
        for p in ema_rater.parameters():
            p.requires_grad_(False)

    # --- Create diffusion process (same schedule as standard DiT training) ---
    diffusion = create_diffusion(
        timestep_respacing="",
        diffusion_steps=config.diffusion_steps,
        learn_sigma=True,
    )

    # --- Dataset ---
    # Train: NOT distributed — all GPUs see identical data for identical fast_params
    # Val: distributed — each GPU evaluates a different shard
    val_distributed = (rank, world_size) if config.use_ddp else False
    train_loader, val_loader, needs_vae = get_dataset_loaders(
        config, val_distributed=val_distributed,
    )
    vae = create_vae(config, device=device) if needs_vae else None
    train_iterator = iter(train_loader)
    val_iterator = iter(val_loader)

    inner_models = None
    current_loss_profiles = None  # will be populated when loss_profile_bins > 0

    if rank == 0:
        print(
            f"Starting meta-training:\n"
            f"  Inner model: {config.dit_model_name}\n"
            f"  Noise rater: {config.noise_rater_model_name}\n"
            f"  Noise samples per data point (K): {config.num_noise_samples}\n"
            f"  Population: {config.num_inner_models} models, "
            f"refresh every {config.meta_refresh_steps} steps\n"
            f"  Inner steps (T): {config.inner_steps}, "
            f"Batch size: {config.batch_size}\n"
            f"  Device: {device}"
            f"{'  (DDP: ' + str(world_size) + ' GPUs, effective val batch = ' + str(world_size) + '×' + str(config.val_batch_size) + ')' if config.use_ddp else ''}"
        )

    # --- Incremental CSV logging (rank 0 only) ---
    csv_columns = [
        "meta_step", "outer_loss", "inner_loss",
        "ratings_mean", "ratings_std",
        "weights_max", "weights_entropy",
        "rater_grad_norm",
    ]
    csv_path = os.path.join(run_dir, "metrics.csv")
    csv_file = None
    csv_writer = None
    if rank == 0 and config.log:
        csv_file = open(csv_path, mode="w", newline="")
        csv_writer = csv.DictWriter(csv_file, fieldnames=csv_columns)
        csv_writer.writeheader()

    for meta_step in tqdm(range(config.meta_steps), desc="Meta-Training", disable=(rank != 0)):
        # --- Sync CUDA RNG so inner_unroll is identical across GPUs ---
        # All GPUs get the same timesteps and noises → identical fast_params
        torch.cuda.manual_seed(config.seed + meta_step)

        # --- Periodically refresh inner model population ---
        need_refresh = (
            inner_models is None
            or (config.meta_refresh_steps > 0 and meta_step % config.meta_refresh_steps == 0)
        )
        if need_refresh:
            if rank == 0:
                tqdm.write(
                    f"\n[Meta-Step {meta_step}] Refreshing inner model population..."
                )
            # Same seed → same init across GPUs
            torch.manual_seed(config.seed + meta_step)
            pool = config.dit_init_checkpoint_pool or [None]
            _rng = _random.Random(config.seed + meta_step)
            inner_models = [
                construct_inner_model(config, init_checkpoint=_rng.choice(pool)).to(device)
                for _ in range(config.num_inner_models)
            ]
            # Restore CUDA RNG for inner_unroll
            torch.cuda.manual_seed(config.seed + meta_step)

            # Compute per-model loss profiles for stage-adaptive rater
            if config.loss_profile_bins > 0:
                current_loss_profiles = [
                    compute_loss_profile(
                        model, diffusion, train_loader,
                        config.loss_profile_bins, num_batches=10, device=device, vae=vae,
                    )
                    for model in inner_models
                ]

        step_metrics, train_iterator, val_iterator = outer_loop_step(
            config, logging_context,
            noise_rater, outer_optimizer,
            inner_models, diffusion,
            train_iterator, val_iterator,
            train_loader, val_loader,
            vae=vae,
            world_size=world_size,
            loss_profiles=current_loss_profiles,
        )

        if use_ema:
            with torch.no_grad():
                for ep, rp in zip(ema_rater.parameters(), noise_rater.parameters()):
                    ep.mul_(config.rater_ema_decay).add_(rp.data, alpha=1 - config.rater_ema_decay)

        if rank == 0:
            # --- Write metrics to CSV incrementally ---
            if csv_writer is not None:
                row = {"meta_step": meta_step}
                row.update({k: f"{v:.6f}" for k, v in step_metrics.items()})
                csv_writer.writerow(row)
                csv_file.flush()

            # --- Periodic checkpoint ---
            if config.checkpoint_every > 0 and (meta_step + 1) % config.checkpoint_every == 0:
                save_model = ema_rater if use_ema else noise_rater
                ckpt_path = os.path.join(run_dir, f"noise_rater_step{meta_step + 1}.pt")
                torch.save(save_model.state_dict(), ckpt_path)
                tqdm.write(f"  Saved {'EMA ' if use_ema else ''}checkpoint to {ckpt_path}")

            if (meta_step + 1) % 10 == 0:
                tqdm.write(
                    f"  [Step {meta_step + 1}/{config.meta_steps}] "
                    f"outer={step_metrics['outer_loss']:.4f}  "
                    f"inner={step_metrics['inner_loss']:.4f}  "
                    f"r_mean={step_metrics['ratings_mean']:.4f}  "
                    f"r_std={step_metrics['ratings_std']:.4f}  "
                    f"w_max={step_metrics['weights_max']:.3f}  "
                    f"w_ent={step_metrics['weights_entropy']:.3f}  "
                    f"grad={step_metrics['rater_grad_norm']:.8f}"
                )

    if csv_file is not None:
        csv_file.close()
        if rank == 0:
            print(f"Saved metrics log to {csv_path}")

    # --- Save checkpoint (rank 0 only) ---
    if rank == 0:
        if config.save_checkpoint:
            save_model = ema_rater if use_ema else noise_rater
            checkpoint_path = os.path.join(run_dir, "noise_rater.pt")
            torch.save(save_model.state_dict(), checkpoint_path)
            print(f"Saved {'EMA ' if use_ema else ''}noise rater checkpoint to {checkpoint_path}")

        if config.save_inner_model and inner_models is not None:
            if len(inner_models) == 1:
                inner_path = os.path.join(run_dir, "inner_model.pt")
                sd = inner_models[0].state_dict()
                torch.save({"model": sd, "ema": sd}, inner_path)
                print(f"Saved inner model to {inner_path}")
            else:
                for i, m in enumerate(inner_models):
                    inner_path = os.path.join(run_dir, f"inner_model_{i}.pt")
                    sd = m.state_dict()
                    torch.save({"model": sd, "ema": sd}, inner_path)
                    print(f"Saved inner model {i} to {inner_path}")

        # --- Plot loss curve ---
        if len(logging_context.outer_loss) > 0:
            plt.figure(figsize=(10, 5))
            plt.plot(logging_context.outer_loss)
            plt.xlabel("Meta Step")
            plt.ylabel("Outer Loss")
            plt.title("Noise Rater Meta-Training Loss")
            plt.grid(True, linestyle=":")
            plot_path = os.path.join(run_dir, "outer_loss.png")
            plt.savefig(plot_path, bbox_inches="tight", dpi=150)
            plt.close()
            print(f"Saved loss plot to {plot_path}")

        print("\n✅ Meta-training complete!")

    if config.use_ddp:
        dist.destroy_process_group()

    return noise_rater

