"""
Collect inner_model.pt from each cycle of an alternating run into a unified
checkpoints/ directory, re-keying as {"model": sd, "ema": sd} so the DiT
sample_ddp.py / find_model loader accepts them.

Usage (run from project root):
    python dit_eval/collect_inner_models.py \
        --base-dir noise_rater/experiments/alt_100k_init_sync_refresh_0 \
        --steps-per-cycle 20000

Produces:
    <base-dir>/inner/checkpoints/0020000.pt
    <base-dir>/inner/checkpoints/0040000.pt
    ...

Then point eval at experiment_dir = "<base-dir>/inner".
"""
import argparse
import glob
import os
import re

import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", required=True,
                        help="Alternating run base dir (contains cycle_*/rater/inner_model.pt)")
    parser.add_argument("--steps-per-cycle", type=int, required=True,
                        help="Cumulative step naming: cycle_i -> (i+1)*steps")
    parser.add_argument("--out-subdir", default="inner/checkpoints",
                        help="Subdirectory under base-dir holding the unified ckpts")
    args = parser.parse_args()

    out_dir = os.path.join(args.base_dir, args.out_subdir)
    os.makedirs(out_dir, exist_ok=True)

    cycle_dirs = sorted(
        glob.glob(os.path.join(args.base_dir, "cycle_*")),
        key=lambda p: int(re.search(r"cycle_(\d+)$", p).group(1)),
    )

    if not cycle_dirs:
        print(f"No cycle_* dirs found under {args.base_dir}")
        return

    for cycle_dir in cycle_dirs:
        idx = int(re.search(r"cycle_(\d+)$", cycle_dir).group(1))
        src = os.path.join(cycle_dir, "rater", "inner_model.pt")
        if not os.path.isfile(src):
            print(f"  [cycle {idx}] missing {src}, skipping")
            continue

        ckpt = torch.load(src, map_location="cpu", weights_only=False)
        if isinstance(ckpt, dict) and "model" in ckpt:
            sd = ckpt["model"]
        else:
            sd = ckpt
        out_ckpt = {"model": sd, "ema": sd}

        cum_step = (idx + 1) * args.steps_per_cycle
        dst = os.path.join(out_dir, f"{cum_step:07d}.pt")
        torch.save(out_ckpt, dst)
        print(f"  [cycle {idx}] {src} -> {dst}")

    print(f"\nDone. Unified inner checkpoints in: {out_dir}")


if __name__ == "__main__":
    main()
