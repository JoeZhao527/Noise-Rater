from .cnn import CNNNoiseRater
from .dit import DiTNoiseRater
from .dummy import DummyNoiseRater
from .noise_norm import NoiseNormRater
from .svd import SVDNoiseRater

# ---------------------------------------------------------------------------
# Valid noise rater names and constructor
# ---------------------------------------------------------------------------

NOISE_RATER_NAMES = [
    "DummyNoiseRater",
    "NoiseNormMax", "NoiseNormMin",
    "SVD_xt_t", "SVD_xt_c", "SVD_xt_tc",
    "SVD_noise_t", "SVD_noise_c", "SVD_noise_tc",
    "CNN_xt_none", "CNN_xt_t", "CNN_xt_c", "CNN_xt_tc",
    "CNN_noise_none", "CNN_noise_t", "CNN_noise_c", "CNN_noise_tc",
    "DiTRater_none", "DiTRater_t", "DiTRater_c", "DiTRater_tc",
    "DiTRater_tcs",
    # _nox0 variants: zero the x_0 input so the x_0 stream becomes learnable prompt tokens.
    "DiTRater_none_nox0", "DiTRater_t_nox0", "DiTRater_c_nox0", "DiTRater_tc_nox0",
    "DiTRater_tcs_nox0",
]

_SVD_CONDITIONS = ('t', 'c', 'tc')
_CNN_CONDITIONS = ('none', 't', 'c', 'tc')
_DIT_CONDITIONS = ('none', 't', 'c', 'tc')


def construct_noise_rater(config):
    """Construct a noise rater model from config.noise_rater_model_name."""
    name = config.noise_rater_model_name

    if name == "DummyNoiseRater":
        return DummyNoiseRater()

    if name == "NoiseNormMax":
        return NoiseNormRater(mode="max")
    if name == "NoiseNormMin":
        return NoiseNormRater(mode="min")

    if name.startswith("SVD_"):
        parts = name.split("_")
        assert len(parts) == 3, f"Invalid SVD rater name: {name}. Expected SVD_{{xt|noise}}_{{t|c|tc}}"
        svd_target = 'x_t' if parts[1] == 'xt' else 'noise'
        condition = parts[2]
        assert condition in _SVD_CONDITIONS, f"Invalid condition: {condition}"
        return SVDNoiseRater(
            svd_target=svd_target,
            condition=condition,
            in_channels=config.latent_channels,
            resolution=config.latent_size,
            num_classes=config.num_classes,
        )

    if name.startswith("CNN_"):
        parts = name.split("_")
        assert len(parts) == 3, f"Invalid CNN rater name: {name}. Expected CNN_{{xt|noise}}_{{none|t|c|tc}}"
        cnn_target = 'x_t' if parts[1] == 'xt' else 'noise'
        condition = parts[2]
        assert condition in _CNN_CONDITIONS, f"Invalid condition: {condition}"
        return CNNNoiseRater(
            cnn_target=cnn_target,
            condition=condition,
            in_channels=config.latent_channels,
            num_classes=config.num_classes,
        )

    if name.startswith("DiTRater_"):
        suffix = name[len("DiTRater_"):]
        # Optional '_nox0' trailing tag → zero the x_0 stream input.
        use_x0 = True
        if suffix.endswith("_nox0"):
            use_x0 = False
            suffix = suffix[: -len("_nox0")]
        # 'tcs' = 'tc' condition + stage (loss profile) conditioning
        if suffix == "tcs":
            condition = "tc"
            loss_profile_bins = getattr(config, "loss_profile_bins", 0) or 10
        else:
            condition = suffix
            loss_profile_bins = 0
            assert condition in _DIT_CONDITIONS, f"Invalid condition: {condition}"
        return DiTNoiseRater(
            condition=condition,
            use_x0=use_x0,
            in_channels=config.latent_channels,
            input_size=config.latent_size,
            num_classes=config.num_classes,
            loss_profile_bins=loss_profile_bins,
        )

    raise ValueError(
        f"Unknown noise rater: {name}. Valid names: {NOISE_RATER_NAMES}"
    )
