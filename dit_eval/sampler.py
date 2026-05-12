import glob
import os
import random
import shutil
import subprocess
import sys


_PROJECT_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")

def get_master_port():
    # Derive a stable port from SLURM job ID if available, else random
    slurm_job_id = os.environ.get("SLURM_JOB_ID")
    if slurm_job_id:
        master_port = str(20000 + int(slurm_job_id) % 10000)
    else:
        master_port = str(random.randint(20000, 30000))
    
    return master_port

def generate_fid_samples(config, ckpt_path, sample_dir):
    """Generate images for FID evaluation via ``torchrun DiT/sample_ddp.py``.

    Returns the path to the subdirectory containing the generated PNG files.
    """
    os.makedirs(sample_dir, exist_ok=True)

    master_port = get_master_port()

    cmd = [
        sys.executable, "-m", "torch.distributed.run",
        f"--nproc_per_node={config.nproc_per_node}",
        f"--master_port={master_port}",
        os.path.join(_PROJECT_ROOT, "DiT", "sample_ddp.py"),
        "--model", config.model,
        "--ckpt", os.path.abspath(ckpt_path),
        "--image-size", str(config.image_size),
        "--num-classes", str(config.num_classes),
        "--num-fid-samples", str(config.num_fid_samples),
        "--cfg-scale", str(config.cfg_scale),
        "--vae", config.vae,
        "--sample-dir", os.path.abspath(sample_dir),
        "--per-proc-batch-size", str(config.per_proc_batch_size),
        "--sampler", config.sampler,
        "--eta", str(config.eta),
        "--num-sampling-steps", str(config.num_sampling_steps),
        "--global-seed", str(config.global_seed),
    ]

    # Optional: rater-assisted init-noise selection at inference time.
    if getattr(config, "noise_rater_checkpoint", None):
        cmd += [
            "--noise_rater_checkpoint", os.path.abspath(config.noise_rater_checkpoint),
            "--noise_rater_model_name", getattr(config, "noise_rater_model_name", "DiTRater_tc_nox0"),
            "--noise_rater_K", str(getattr(config, "noise_rater_K", 4)),
        ]

    env = os.environ.copy()
    env["MASTER_PORT"] = master_port

    print(f"Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True, cwd=_PROJECT_ROOT, env=env)

    # Find the generated subdirectory (pattern from sample_ddp.py)
    model_str = config.model.replace("/", "-")
    step_name = os.path.basename(ckpt_path).replace(".pt", "")
    pattern = os.path.join(sample_dir, f"{model_str}-{step_name}*")
    matches = sorted(glob.glob(pattern))
    if not matches:
        raise FileNotFoundError(
            f"Could not find generated samples matching {pattern}"
        )
    return matches[0]


def generate_grid_samples(config, ckpt_path, output_path):
    """Generate a grid of sample images via ``DiT/sample.py``.

    Saves the result to ``output_path``.
    """
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    cmd = [
        sys.executable,
        os.path.join(_PROJECT_ROOT, "DiT", "sample.py"),
        "--model", config.model,
        "--ckpt", os.path.abspath(ckpt_path),
        "--vae", config.vae,
        "--cfg-scale", str(config.grid_cfg_scale),
        "--num-sampling-steps", str(config.grid_num_sampling_steps),
        "--seed", str(config.grid_seed),
    ]

    print(f"Generating grid for {os.path.basename(ckpt_path)}...")
    subprocess.run(cmd, check=True, cwd=os.path.join(_PROJECT_ROOT, "DiT"))

    # sample.py writes to DiT/sample.png
    tmp_path = os.path.join(_PROJECT_ROOT, "DiT", "sample.png")
    if os.path.isfile(tmp_path):
        shutil.move(tmp_path, output_path)
        print(f"  -> {output_path}")
    else:
        raise FileNotFoundError(f"Expected output at {tmp_path} not found")
