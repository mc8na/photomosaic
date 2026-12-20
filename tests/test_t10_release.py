import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

import photomosaic


class T10ReleaseTests(unittest.TestCase):
    def test_12_megapixel_png_export_with_bounded_strips(self):
        target = np.zeros((24, 32, 3), dtype=np.uint8)
        target[:, :, 0] = np.arange(32, dtype=np.uint8)
        sources = tuple(
            photomosaic.SourceImage(
                f"source-{index}",
                np.full((24, 32, 3), (index * 31, index * 17, index * 11), dtype=np.uint8),
            )
            for index in range(8)
        )
        layout = photomosaic.build_layout(
            target,
            [(32, 24)] * len(sources),
            4000,
            3000,
            settings=photomosaic.LayoutSettings(tile_shape="square"),
        )
        preview = photomosaic.build_preview_data(layout, "target", target, sources)
        render_settings = photomosaic.RenderSettings(
            dpi=300,
            strip_height=64,
            max_render_memory_bytes=256 * 1024 * 1024,
        )
        estimate = photomosaic.estimate_render_resources(preview, render_settings)

        self.assertEqual((estimate.width, estimate.height), (4000, 3000))
        self.assertEqual(estimate.strip_height, 64)
        self.assertEqual(estimate.strip_pixels, 4000 * 64)
        self.assertLessEqual(
            estimate.strip_rgb_bytes * 5 + 64 * 1024 * 1024,
            render_settings.max_render_memory_bytes,
        )

        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "large-smoke.png"
            result = photomosaic.render_print(
                preview,
                sources,
                destination,
                settings=render_settings,
            )

            self.assertEqual((result.width, result.height), (4000, 3000))
            self.assertGreater(result.png_bytes, 0)
            with Image.open(destination) as image:
                self.assertEqual(image.size, (4000, 3000))
                self.assertEqual(image.mode, "RGB")
                self.assertIn("dpi", image.info)
                self.assertEqual(image.info.get("srgb"), 0)


if __name__ == "__main__":
    unittest.main()