"""Aggregate FID and val-loss results across experiments into a summary CSV."""
import csv
import glob
import json
import os
import re


def _parse_step(filename):
    m = re.search(r"(\d{7})", filename)
    return int(m.group(1)) if m else None


def collect_results(config):
    """Collect all FID and val-loss results for the configured experiments.

    Returns a list of dicts, each with keys:
        experiment, step, fid (optional), val_loss_0.0_1.0 (optional), ...
    """
    rows = []
    for exp_dir in config.experiment_dirs:
        exp_name = os.path.basename(exp_dir)
        results_dir = os.path.join(config.output_base_dir, exp_name)

        # Collect FID values
        fid_by_step = {}
        fid_dir = os.path.join(results_dir, "fid")
        if os.path.isdir(fid_dir):
            for fid_file in sorted(glob.glob(os.path.join(fid_dir, "fid_*.json"))):
                step = _parse_step(os.path.basename(fid_file))
                if step is None:
                    continue
                with open(fid_file) as f:
                    fid_by_step[step] = json.load(f)["fid"]

        # Collect val-loss values
        val_loss_by_step = {}
        val_dir = os.path.join(results_dir, "val_loss")
        if os.path.isdir(val_dir):
            import numpy as np
            for npz_file in sorted(glob.glob(os.path.join(val_dir, "val_loss_*.npz"))):
                step = _parse_step(os.path.basename(npz_file))
                if step is None:
                    continue
                data = np.load(npz_file)
                val_loss_by_step[step] = {
                    k: float(data[k].mean()) for k in data.files
                }

        # Collect precision/recall values
        pr_by_step = {}
        pr_dir = os.path.join(results_dir, "pr")
        if os.path.isdir(pr_dir):
            for pr_file in sorted(glob.glob(os.path.join(pr_dir, "pr_*.json"))):
                step = _parse_step(os.path.basename(pr_file))
                if step is None:
                    continue
                with open(pr_file) as f:
                    d = json.load(f)
                pr_by_step[step] = {
                    "precision": d["precision"],
                    "recall": d["recall"],
                }

        # Merge into rows
        all_steps = sorted(set(fid_by_step) | set(val_loss_by_step) | set(pr_by_step))
        for step in all_steps:
            row = {"experiment": exp_name, "step": step}
            if step in fid_by_step:
                row["fid"] = fid_by_step[step]
            if step in val_loss_by_step:
                row.update(val_loss_by_step[step])
            if step in pr_by_step:
                row.update(pr_by_step[step])
            rows.append(row)

    return rows


def save_summary(rows, output_path):
    """Save summary rows as CSV."""
    if not rows:
        print("No results to save.")
        return

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    fieldnames = list(rows[0].keys())
    # Ensure all keys across rows are included
    for row in rows:
        for k in row:
            if k not in fieldnames:
                fieldnames.append(k)

    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Summary saved: {output_path} ({len(rows)} rows)")


if __name__ == "__main__":
    import argparse
    import sys

    _script_dir = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.path.join(_script_dir, ".."))

    from dit_eval.eval_config import EvalConfig

    parser = argparse.ArgumentParser(description="Aggregate evaluation results into summary CSV")
    parser.add_argument("--config", type=str, required=True, help="Path to eval YAML config")
    parser.add_argument("--output", type=str, default=None, help="Output CSV path (default: <output_base_dir>/summary.csv)")
    args = parser.parse_args()

    config = EvalConfig.from_yaml(args.config)
    rows = collect_results(config)
    output_path = args.output or os.path.join(config.output_base_dir, "summary.csv")
    save_summary(rows, output_path)
