import argparse
import os
import sys

# Ensure the project root is on sys.path so `dit_eval` is importable
_script_dir = os.path.dirname(os.path.abspath(__file__))
_project_root = os.path.join(_script_dir, "..")
sys.path.insert(0, _project_root)

from dit_eval.eval_config import EvalConfig
from dit_eval.pipeline import run_evaluation


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate DiT checkpoints (FID / grid samples / val loss)"
    )
    parser.add_argument(
        "--config", type=str, required=True,
        help="Path to evaluation YAML config file",
    )
    parser.add_argument(
        "--experiment-dir", type=str, default=None,
        help="Override config to evaluate a single experiment directory",
    )
    parser.add_argument(
        "--steps", type=int, nargs="+", default=None,
        help="Override config.steps with these checkpoint step numbers",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    config = EvalConfig.from_yaml(args.config)
    if args.experiment_dir:
        config.experiment_dirs = [args.experiment_dir]
    if args.steps is not None:
        config.steps = args.steps
    for exp_dir in config.experiment_dirs:
        config.save_json(
            os.path.join(config.output_base_dir, os.path.basename(exp_dir), "eval_config.json")
        )
    run_evaluation(config)
