import glob
import json
import os

import yaml


class EvalConfig:
    def __init__(
        self,
        # Experiments
        experiment_dirs=None,
        steps="all",
        # Model
        model="DiT-S/2",
        image_size=256,
        num_classes=1000,
        vae="mse",
        learn_sigma=True,
        # FID sampling
        run_fid=True,
        num_fid_samples=50000,
        cfg_scale=1.0,
        sampler="ddim",
        eta=0.0,
        num_sampling_steps=250,
        per_proc_batch_size=32,
        nproc_per_node=1,
        global_seed=0,
        ref_images_dir="data/imagenet/val_256_cropped",
        # Grid sampling
        run_grid=False,
        grid_cfg_scale=1.0,
        grid_num_sampling_steps=250,
        grid_seed=0,
        # Validation loss
        run_val_loss=False,
        val_data_path=None,
        val_batch_size=64,
        val_seed=42,
        # Precision/Recall (Kynkäänniemi 2019, VGG16 features)
        # Paper default: |Φ| = 50000, k = 3.
        run_pr=False,
        pr_num_samples=50000,
        pr_nearest_k=3,
        pr_batch_size=50,
        pr_seed=0,
        # Optional: init-noise selection at sample time via a frozen rater.
        noise_rater_checkpoint=None,
        noise_rater_model_name="DiTRater_tc_nox0",
        noise_rater_K=4,
        # Output
        output_base_dir="analysis/dit_times/results",
        cleanup_samples=True,
        skip_existing=True,
        device="cuda",
    ):
        self.experiment_dirs = experiment_dirs or []
        self.steps = steps

        self.model = model
        self.image_size = image_size
        self.num_classes = num_classes
        self.vae = vae
        self.learn_sigma = learn_sigma

        self.run_fid = run_fid
        self.num_fid_samples = num_fid_samples
        self.cfg_scale = cfg_scale
        self.sampler = sampler
        self.eta = eta
        self.num_sampling_steps = num_sampling_steps
        self.per_proc_batch_size = per_proc_batch_size
        self.nproc_per_node = nproc_per_node
        self.global_seed = global_seed
        self.ref_images_dir = ref_images_dir

        self.run_grid = run_grid
        self.grid_cfg_scale = grid_cfg_scale
        self.grid_num_sampling_steps = grid_num_sampling_steps
        self.grid_seed = grid_seed

        self.run_val_loss = run_val_loss
        self.val_data_path = val_data_path
        self.val_batch_size = val_batch_size
        self.val_seed = val_seed

        self.run_pr = run_pr
        self.pr_num_samples = pr_num_samples
        self.pr_nearest_k = pr_nearest_k
        self.pr_batch_size = pr_batch_size
        self.pr_seed = pr_seed

        self.noise_rater_checkpoint = noise_rater_checkpoint
        self.noise_rater_model_name = noise_rater_model_name
        self.noise_rater_K = noise_rater_K

        self.output_base_dir = output_base_dir
        self.cleanup_samples = cleanup_samples
        self.skip_existing = skip_existing
        self.device = device

    def resolve_checkpoints(self, experiment_dir):
        """Return sorted list of checkpoint paths for the given experiment.

        If ``self.steps`` is ``"all"``, discovers every ``*.pt`` file under
        ``<experiment_dir>/checkpoints/``.  Otherwise treats ``self.steps`` as
        a list of integer step numbers and formats each as ``{step:07d}.pt``.
        Missing checkpoint files are silently skipped with a warning.
        """
        ckpt_dir = os.path.join(experiment_dir, "checkpoints")
        if self.steps == "all":
            paths = sorted(glob.glob(os.path.join(ckpt_dir, "*.pt")))
            if not paths:
                print(f"Warning: no checkpoints found in {ckpt_dir}")
            return paths

        paths = []
        for step in self.steps:
            p = os.path.join(ckpt_dir, f"{int(step):07d}.pt")
            if os.path.isfile(p):
                paths.append(p)
            else:
                print(f"Warning: checkpoint not found: {p}")
        return paths

    @classmethod
    def from_yaml(cls, path):
        """Load config from a YAML file. Only known fields are applied."""
        with open(path, "r") as f:
            data = yaml.safe_load(f) or {}
        flat = {}
        for k, v in data.items():
            if isinstance(v, dict):
                flat.update(v)
            else:
                flat[k] = v
        return cls(**flat)

    def to_dict(self):
        return {k: v for k, v in self.__dict__.items() if not k.startswith("_")}

    def save_json(self, path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2, default=str)
