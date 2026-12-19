import tempfile
import unittest
from pathlib import Path

import numpy as np
import pillow_heif
import scipy
from PIL import Image

import photomosaic


class FoundationTests(unittest.TestCase):
    def test_required_dependencies_and_package_import(self):
        self.assertEqual(photomosaic.__version__, "0.1.0")
        self.assertTrue(hasattr(pillow_heif, "register_heif_opener"))
        self.assertTrue(hasattr(scipy, "__version__"))

    def test_synthetic_png_fixture_round_trip(self):
        pixels = np.zeros((8, 8, 3), dtype=np.uint8)
        pixels[:, :4, 0] = 255
        pixels[:, 4:, 2] = 255

        with tempfile.TemporaryDirectory() as temp_dir:
            fixture = Path(temp_dir) / "synthetic.png"
            Image.fromarray(pixels).save(fixture)

            with Image.open(fixture) as image:
                reopened = np.asarray(image.convert("RGB"))

        self.assertEqual(reopened.shape, (8, 8, 3))
        np.testing.assert_array_equal(reopened[:, :4, 0], np.full((8, 4), 255))
        np.testing.assert_array_equal(reopened[:, 4:, 2], np.full((8, 4), 255))


if __name__ == "__main__":
    unittest.main()
