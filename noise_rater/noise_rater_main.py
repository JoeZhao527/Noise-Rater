import argparse

from noise_rater import run_meta_training
from config import NoiseRaterConfig, seed_everything


def parse_args():
    parser = argparse.ArgumentParser(
        description='Noise Rater Meta-Learning for Diffusion Models'
    )
    parser.add_argument('--config', type=str, required=True,
                        help='Path to YAML config file')
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    config = NoiseRaterConfig.load(args.config)
    seed_everything(config.seed)
    run_meta_training(config)
