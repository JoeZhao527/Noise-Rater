import json
import os
import random

import numpy as np
import torch
import yaml


def seed_everything(seed: int):
    """Set all random seeds for reproducibility across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class NoiseRaterConfig:
    def __init__(
        self,
        # Dataset
        dataset_name="dummy",           # "dummy" for random latents, "imagefolder" for real images
        data_path=None,                 # Path to ImageFolder dataset (required for "imagefolder")
        image_size=256,                 # Input image size (latent_size = image_size // 8)
        num_classes=1000,               # Number of classes for DiT conditioning
        vae="ema",                      # VAE variant: "ema" or "mse"
        num_dummy_samples=1000,         # Number of samples for dummy dataset
        # Models
        dit_model_name="DiT-Nano",      # Inner model: "DiT-Nano", "DiT-S/2", "DiT-S/8", etc.
        noise_rater_model_name="DummyNoiseRater",
        # Diffusion
        num_noise_samples=2,            # K: number of noise samples per data point
        num_outer_noise_samples=4,      # M: noise samples for outer (val) loss estimation
        diffusion_steps=1000,           # Total diffusion timesteps
        timestep_min_frac=0.0,          # Min timestep frac [0,1], e.g. 0 = full range
        timestep_max_frac=1.0,          # Max timestep frac [0,1], e.g. 0.3 = sample 0~30% only
        # Meta-learning
        batch_size=4,
        val_batch_size=None,            # Validation batch size (None = same as batch_size)
        train_split_ratio=0.9,
        inner_lr=1e-4,
        outer_lr=1e-3,
        meta_steps=100,
        inner_steps=1,
        inner_optimizer="sgd",          # "sgd" | "adam" | "adamw" (adam/adamw require inner_steps=1, disables MixFlow-MG)
        inner_weight_decay=0.0,         # Only used when inner_optimizer=="adamw"
        meta_refresh_steps=10,
        grad_clip_norm=1.0,
        normalize_inner_grad=False,     # Normalize inner gradients to unit norm (stage-invariant step size)
        rater_ema_decay=0.0,            # EMA decay for noise rater (0 = disabled)
        num_inner_models=2,
        sync_fast_to_inner=False,       # After each outer step, copy fast_params into inner_model (online inner-state accumulation)
        save_inner_model=False,         # Save inner_model(s) state_dict at end of meta-training
        device="cuda" if torch.cuda.is_available() else "cpu",
        # Logging
        save_checkpoint=False,
        checkpoint_every=0,             # Save checkpoint every N meta-steps (0 = disabled)
        output_dir="experiments",       # Base directory for experiment outputs
        log=False,
        # DiT training (used by train_dit.py, ignored by meta-training)
        dit_lr=1e-4,
        dit_total_steps=10000,
        dit_ema_decay=0.9999,
        dit_log_every=100,
        dit_ckpt_every=5000,
        dit_learn_sigma=True,
        noise_rater_checkpoint=None,     # Path to a trained noise rater .pt to load
        rater_ratio=1.0,                 # Fraction of batch using rater noise selection (rest uses random)
        dit_init_checkpoint=None,        # Path to pretrained DiT .pt for weight init (inner models / fine-tune)
        dit_init_resume_opt=False,       # Also load optimizer+EMA from dit_init_checkpoint (keep step=0)
        dit_resume_checkpoint=None,      # Path to DiT checkpoint to resume training from
        use_ddp=False,                   # Use torchrun + DDP for multi-GPU
        seed=0,                          # Random seed for reproducibility
        run_name=None,                   # Custom run name (must not already exist)
        # Stage-adaptive noise rater
        loss_profile_bins=0,             # Timestep bin count for stage conditioning (0 = disabled)
        dit_init_checkpoint_pool=None,   # List of checkpoint paths for random refresh
        profile_every=0,                 # Recompute loss profile every N DiT training steps (0 = disabled)
    ):
        # Dataset
        self.dataset_name = dataset_name
        self.data_path = data_path
        self.image_size = image_size
        self.latent_size = image_size // 8
        self.latent_channels = 4
        self.num_classes = num_classes
        self.vae = vae
        self.num_dummy_samples = num_dummy_samples

        # Models
        self.dit_model_name = dit_model_name
        self.noise_rater_model_name = noise_rater_model_name

        # Diffusion
        self.num_noise_samples = num_noise_samples
        self.num_outer_noise_samples = num_outer_noise_samples
        self.diffusion_steps = diffusion_steps
        self.timestep_min_frac = timestep_min_frac
        self.timestep_max_frac = timestep_max_frac

        # Meta-learning
        self.batch_size = batch_size
        self.val_batch_size = val_batch_size
        self.train_split_ratio = train_split_ratio
        self.inner_lr = inner_lr
        self.outer_lr = outer_lr
        self.meta_steps = meta_steps
        self.inner_steps = inner_steps
        self.inner_optimizer = inner_optimizer
        self.inner_weight_decay = inner_weight_decay
        self.meta_refresh_steps = meta_refresh_steps
        self.grad_clip_norm = grad_clip_norm
        self.normalize_inner_grad = normalize_inner_grad
        self.rater_ema_decay = rater_ema_decay
        self.num_inner_models = num_inner_models
        self.sync_fast_to_inner = sync_fast_to_inner
        self.save_inner_model = save_inner_model
        self.device = device

        # Logging
        self.save_checkpoint = save_checkpoint
        self.checkpoint_every = checkpoint_every
        self.output_dir = output_dir
        self.log = log

        # DiT training
        self.dit_lr = dit_lr
        self.dit_total_steps = dit_total_steps
        self.dit_ema_decay = dit_ema_decay
        self.dit_log_every = dit_log_every
        self.dit_ckpt_every = dit_ckpt_every
        self.dit_learn_sigma = dit_learn_sigma
        self.noise_rater_checkpoint = noise_rater_checkpoint
        self.rater_ratio = rater_ratio
        self.dit_init_checkpoint = dit_init_checkpoint
        self.dit_init_resume_opt = dit_init_resume_opt
        self.dit_resume_checkpoint = dit_resume_checkpoint
        self.use_ddp = use_ddp
        self.seed = seed
        self.run_name = run_name

        # Stage-adaptive
        self.loss_profile_bins = loss_profile_bins
        self.dit_init_checkpoint_pool = dit_init_checkpoint_pool
        self.profile_every = profile_every

    @classmethod
    def from_yaml(cls, path):
        """Load config from a YAML file. Only known fields are applied."""
        with open(path, "r") as f:
            data = yaml.safe_load(f) or {}
        # Flatten one level of nesting (e.g. dataset: {image_size: 32} -> image_size=32)
        flat = {}
        for k, v in data.items():
            if isinstance(v, dict):
                flat.update(v)
            else:
                flat[k] = v
        return cls(**flat)

    @classmethod
    def load(cls, path):
        """Load config from YAML or JSON based on file extension."""
        if path.endswith(".json"):
            return cls.from_json(path)
        return cls.from_yaml(path)

    @classmethod
    def from_json(cls, path):
        """Load config from a JSON file (as saved by save_json)."""
        with open(path, "r") as f:
            data = json.load(f) or {}
        # Filter to only known __init__ parameters
        import inspect
        valid_keys = set(inspect.signature(cls.__init__).parameters.keys()) - {"self"}
        filtered = {k: v for k, v in data.items() if k in valid_keys}
        return cls(**filtered)

    def to_dict(self):
        return {k: v for k, v in self.__dict__.items() if not k.startswith('_')}

    def save_json(self, path):
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2, default=str)

    def save_yaml(self, path):
        with open(path, "w") as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False)

