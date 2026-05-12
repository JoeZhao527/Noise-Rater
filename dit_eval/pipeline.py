"""Main evaluation pipeline: iterate experiments x checkpoints."""
import os
import shutil

from .sampler import generate_fid_samples, generate_grid_samples
from .fid import compute_fid
from .pr import compute_precision_recall
from .val_loss import compute_val_losses


def _extract_step(ckpt_path):
    return os.path.basename(ckpt_path).replace(".pt", "")


def run_evaluation(config):
    """Run the full evaluation pipeline for all configured experiments.

    For each experiment directory:
      - FID: generate samples -> compute FID -> cleanup (per checkpoint)
      - Grid: generate visualization grid (per checkpoint)
      - Val Loss: compute validation loss (all checkpoints, VAE encoding shared)
    Finally aggregates results into a summary CSV.
    """
    for exp_dir in config.experiment_dirs:
        exp_name = os.path.basename(exp_dir)
        results_dir = os.path.join(config.output_base_dir, exp_name)
        ckpt_paths = config.resolve_checkpoints(exp_dir)

        if not ckpt_paths:
            print(f"No checkpoints found for {exp_dir}, skipping.")
            continue

        print(f"\n{'=' * 60}")
        print(f"Experiment: {exp_name}")
        print(f"Checkpoints: {len(ckpt_paths)}")
        print(f"Results dir: {results_dir}")
        print(f"{'=' * 60}")

        # --- FID / PR (share one sampling pass per checkpoint) ---
        if config.run_fid or config.run_pr:
            fid_dir = os.path.join(results_dir, "fid")
            pr_dir = os.path.join(results_dir, "pr")
            if config.run_fid:
                os.makedirs(fid_dir, exist_ok=True)
            if config.run_pr:
                os.makedirs(pr_dir, exist_ok=True)

            for ckpt_path in ckpt_paths:
                step = _extract_step(ckpt_path)
                fid_output = os.path.join(fid_dir, f"fid_{step}.json")
                pr_output = os.path.join(pr_dir, f"pr_{step}.json")

                need_fid = config.run_fid and not (
                    config.skip_existing and os.path.exists(fid_output)
                )
                need_pr = config.run_pr and not (
                    config.skip_existing and os.path.exists(pr_output)
                )

                if not (need_fid or need_pr):
                    if config.run_fid:
                        print(f"  Skipping FID for step {step} (already exists)")
                    if config.run_pr:
                        print(f"  Skipping PR for step {step} (already exists)")
                    continue

                labels = [n for n, on in (("FID", need_fid), ("PR", need_pr)) if on]
                print(f"\n--- {'/'.join(labels)}: step {step} ---")
                sample_dir = os.path.join(results_dir, "samples")
                samples_subdir = None
                try:
                    samples_subdir = generate_fid_samples(
                        config, ckpt_path, sample_dir,
                    )
                    if need_fid:
                        compute_fid(
                            config.ref_images_dir, samples_subdir, fid_output,
                            device=config.device,
                        )
                    if need_pr:
                        compute_precision_recall(
                            config.ref_images_dir, samples_subdir, pr_output,
                            k=config.pr_nearest_k,
                            num_samples=config.pr_num_samples,
                            batch_size=config.pr_batch_size,
                            seed=config.pr_seed,
                            device=config.device,
                        )
                finally:
                    if config.cleanup_samples and samples_subdir:
                        shutil.rmtree(samples_subdir, ignore_errors=True)
                        # sample_ddp.py also creates a .npz alongside the PNG dir
                        npz_path = samples_subdir + ".npz"
                        if os.path.isfile(npz_path):
                            os.remove(npz_path)
                        # Remove parent sample_dir if empty
                        try:
                            os.rmdir(sample_dir)
                        except OSError:
                            pass

        # --- Grid ---
        if config.run_grid:
            grid_dir = os.path.join(results_dir, "samples")
            os.makedirs(grid_dir, exist_ok=True)

            for ckpt_path in ckpt_paths:
                step = _extract_step(ckpt_path)
                grid_output = os.path.join(grid_dir, f"sample_{step}.png")

                if config.skip_existing and os.path.exists(grid_output):
                    print(f"  Skipping grid for step {step} (already exists)")
                    continue

                generate_grid_samples(config, ckpt_path, grid_output)

        # --- Val Loss ---
        if config.run_val_loss:
            val_loss_dir = os.path.join(results_dir, "val_loss")
            compute_val_losses(config, ckpt_paths, val_loss_dir)

    print("\nEvaluation complete.")
