"""Ensure named Transformer presets honestly match their parameter labels."""

from network import BrainConfig, BrainNetwork, PRESET_PARAMETER_TARGETS, PRESETS


def test_all_preset_parameter_estimates_match_their_size_targets_within_five_percent() -> None:
    assert set(PRESETS) == set(PRESET_PARAMETER_TARGETS)
    for name, architecture in PRESETS.items():
        config = BrainConfig.preset(name, vocab_size=32_000)
        estimate = config.estimate_parameters()
        target = PRESET_PARAMETER_TARGETS[name]
        assert abs(estimate - target) / target <= 0.05, name
        assert config.d_model == architecture["d_model"]


def test_parameter_estimate_matches_real_small_model_count() -> None:
    config = BrainConfig.preset("tiny", vocab_size=1_024)
    model = BrainNetwork(config)
    assert model.num_parameters() == config.estimate_parameters()
