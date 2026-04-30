import tempfile
from pathlib import Path
import unittest

from hybrid3dgs.config import load_config


class ConfigLoadTest(unittest.TestCase):
    def test_load_config_reads_custom_schedule(self) -> None:
        config_text = """
        {
          "dataset_path": "/tmp/scene",
          "model_path": "outputs/example",
          "train": {
            "densify_schedule": "cosine",
            "opacity_reg": 0.0002
          }
        }
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = Path(tmpdir) / "config.json"
            config_path.write_text(config_text, encoding="utf-8")

            config = load_config(config_path)

            self.assertEqual(config.train.densify_schedule, "cosine")
            self.assertAlmostEqual(config.train.opacity_reg, 0.0002)


if __name__ == "__main__":
    unittest.main()
