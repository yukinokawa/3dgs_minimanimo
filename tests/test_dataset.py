import tempfile
from pathlib import Path
import unittest

from hybrid3dgs.dataset import validate_colmap_scene


class DatasetValidationTest(unittest.TestCase):
    def test_validate_colmap_scene_accepts_minimal_layout(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "scene"
            images = root / "images"
            sparse_zero = root / "sparse" / "0"
            images.mkdir(parents=True)
            sparse_zero.mkdir(parents=True)

            (images / "0001.png").write_bytes(b"")
            (sparse_zero / "cameras.txt").write_text("", encoding="utf-8")
            (sparse_zero / "images.txt").write_text("", encoding="utf-8")
            (sparse_zero / "points3D.txt").write_text("", encoding="utf-8")

            report = validate_colmap_scene(root)

            self.assertTrue(report.is_valid)
            self.assertEqual(report.image_count, 1)


if __name__ == "__main__":
    unittest.main()
