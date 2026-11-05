"""Offline checks for the simple Stage 1 YAML files (standard library only)."""

from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]


def read_simple_yaml(path: Path) -> dict[str, object]:
    """Read the flat key/value subset used by these Stage 1 config files."""
    result: dict[str, object] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line or ":" not in line:
            continue
        key, value = (part.strip() for part in line.split(":", 1))
        if value.lower() == "false":
            parsed: object = False
        elif value.lower() == "true":
            parsed = True
        else:
            try:
                parsed = int(value)
            except ValueError:
                try:
                    parsed = float(value)
                except ValueError:
                    parsed = value.strip('"\'')
        result[key] = parsed
    return result


class StageOneConfigTests(unittest.TestCase):
    def test_model_sizes_have_requested_shapes(self) -> None:
        expected = {
            "model_10m.yaml": (6, 6, 384, 256),
            "model_100m.yaml": (12, 12, 768, 1024),
            "model_1b.yaml": (24, 16, 2048, 2048),
        }
        for name, shape in expected.items():
            with self.subTest(config=name):
                config = read_simple_yaml(ROOT / "configs" / name)
                actual = tuple(config[key] for key in ("n_layer", "n_head", "n_embd", "block_size"))
                self.assertEqual(actual, shape)
                self.assertGreater(config["vocab_size"], 0)

    def test_teacher_outputs_are_opt_in_and_synthetic_data_is_capped(self) -> None:
        config = read_simple_yaml(ROOT / "configs" / "teacher.yaml")
        self.assertIs(config["allow_training_on_outputs"], False)
        self.assertEqual(config["max_synthetic_fraction"], 0.5)

    def test_nested_teacher_roles_are_separate_and_free_tier_only_by_default(self) -> None:
        from common.config import load_config
        config = load_config(ROOT / "configs" / "teacher.yaml")
        self.assertEqual(config["data_teacher"]["backend"], "ollama")
        self.assertEqual(config["engineer"]["backend"], "openai_compatible")
        self.assertTrue(config["engineer"]["free_tier_only"])
        self.assertEqual(config["engineer"]["cost_per_1k_tokens"], 0.0)

    def test_full_nested_configs_load(self) -> None:
        from common.config import load_config
        system = load_config(ROOT / "configs" / "system.yaml")
        train = load_config(ROOT / "configs" / "training.yaml")
        self.assertEqual(system["paths"]["data"], "data")
        self.assertEqual(system["device_preference"], ["cuda", "xpu", "cpu"])
        self.assertEqual(train["grad_accumulation_steps"], 8)


if __name__ == "__main__":
    unittest.main()
