# NoiseRater: Meta-Learned Noise Valuation for Diffusion Model Training

Meta-learning framework for learning optimal noise selection in diffusion model training. Instead of using random Gaussian noise, a learned noise rater scores candidate noises and selects the best one per training sample, improving diffusion model convergence.

<p align="center"><img src="figures/main_figure.png" width="80%"></p>

## Method

Standard diffusion training samples noise randomly. NoiseRater learns a noise scoring function via bilevel optimization:

- **Inner loop**: Train the DiT model with noise-rater-weighted diffusion loss (differentiable SGD)
- **Outer loop**: Evaluate the trained DiT on a validation set and backpropagate through the inner loop to update the noise rater

## Setup

```bash
# Install dependencies
conda create -n noiserater python=3.11
conda activate noiserater
pip install -r requirements
pip install timm tqdm matplotlib pyyaml pytorch-fid diffusers

# Prepare ImageNet (ImageFolder format)
# data/imagenet/train/{class_id}/xxx.JPEG
```

## Pipeline

```bash
cd noise_rater
```

### Train Baseline DiT

Train a standard DiT model to get checkpoints for noise rater training.

```bash
torchrun --nproc_per_node=4 train_dit_main.py --config configs/dit_s2.yaml
```

### Stage 1: Train Noise Rater

Train the noise rater via meta-learning, using DiT checkpoints from *Train Baseline DiT* as inner models.

```bash
torchrun --nproc_per_node=4 noise_rater_main.py --config configs/rater/dit_s2_400k.yaml
```

### Stage 2: Train DiT with Noise Rater

Resume DiT training (or train from scratch) with the learned noise rater selecting optimal noise.

```bash
torchrun --nproc_per_node=4 train_dit_main.py --config configs/diffusion/dit_s2/K4.yaml
```
