import os
import importlib.util

import torch
import torch.nn as nn

# ---------------------------------------------------------------------------
# Load DiT classes via importlib to avoid module name collision
# (both this file and DiT's file are called "models.py")
# ---------------------------------------------------------------------------
_dit_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'DiT')

_spec = importlib.util.spec_from_file_location(
    "dit_models_module",
    os.path.join(_dit_dir, "models.py"),
    submodule_search_locations=[],
)
_dit_models_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_dit_models_mod)

DiT = _dit_models_mod.DiT
DiT_models = _dit_models_mod.DiT_models


def construct_dit_model(config, learn_sigma=False):
    """
    Construct a DiT model.

    Args:
        config: NoiseRaterConfig
        learn_sigma: whether to predict variance (True for standard DiT training,
                     False for meta-learning inner models)
    """
    if config.dit_model_name in DiT_models:
        return DiT_models[config.dit_model_name](
            input_size=config.latent_size,
            num_classes=config.num_classes,
            learn_sigma=learn_sigma,
        )
    elif config.dit_model_name == "DiT-Nano":
        return DiT(
            input_size=config.latent_size,
            patch_size=max(config.latent_size // 4, 2),
            in_channels=config.latent_channels,
            hidden_size=128,
            depth=2,
            num_heads=4,
            mlp_ratio=4.0,
            class_dropout_prob=0.0,
            num_classes=config.num_classes,
            learn_sigma=learn_sigma,
        )
    else:
        raise ValueError(f"Unknown DiT model: {config.dit_model_name}")


def _load_dit_weights(model, checkpoint_path, device="cpu"):
    """
    Load DiT weights from a checkpoint file.

    Accepts either a raw state_dict or a training checkpoint dict with a "model" key.
    Mismatched keys (e.g. from learn_sigma differences) are silently ignored.
    """
    ckpt = torch.load(checkpoint_path, map_location=device)
    state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state_dict, strict=True)
    return model


def construct_inner_model(config, init_checkpoint=None):
    """Construct a DiT for meta-learning inner loop (always learn_sigma=True)."""
    model = construct_dit_model(config, learn_sigma=True)
    if init_checkpoint is not None:
        _load_dit_weights(model, init_checkpoint, device=config.device)
    return model
