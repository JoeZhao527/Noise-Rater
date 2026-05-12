import argparse

from train_dit import run_dit_training
from config import NoiseRaterConfig, seed_everything


def parse_args():
    parser = argparse.ArgumentParser(
        description='Train DiT with noise-rater noise selection'
    )
    parser.add_argument('--config', type=str, required=True,
                        help='Path to YAML config file')
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    config = NoiseRaterConfig.load(args.config)
    seed_everything(config.seed)
    run_dit_training(config)
