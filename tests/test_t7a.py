import tempfile
import threading
import unittest
from pathlib import Path

from PIL import Image
import numpy as np

import photomosaic
from photomosaic import cli


class T7aTests(unittest.TestCase):
    def test_large_inventory_is_bounded_and_full_arrays_can_be_released(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = []
            for index in range(1001):
                path = root / f"photo-{index:04d}.png"
                Image.new("RGB", (4, 4), (index % 255, 40, 80)).save(path)
                paths.append(path)

            pool = photomosaic.ImagePool(limits=photomosaic.PoolLimits(
                max_files_per_import=1200,
                max_pool_count=1200,
                analysis_resource_pixels=100_000,
            ))
            try:
                imported = pool.import_files(paths, include_duplicates=True)
                self.assertEqual(len(imported), 1001)
                self.assertEqual(len(pool.usable), 1001)
                self.assertTrue(all(item.record.rgb_srgb is None for item in pool.usable))
                released = pool.release_full_resolution()
                self.assertEqual(released, 0)
                self.assertTrue(all(item.record.rgb_srgb is None for item in pool.usable))
                first = pool.usable[0]
                rgb = first.load_full_resolution()
                self.assertEqual(rgb.shape, (4, 4, 3))
            finally:
                pool.cache.cleanup()

    def test_changed_and_invalid_sources_are_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.png"
            bad = root / "bad.png"
            Image.new("RGB", (8, 8), (20, 40, 60)).save(source)
            bad.write_bytes(b"not an image")
            pool = photomosaic.ImagePool()
            try:
                items = pool.import_files([source, bad])
                items[0].verify()
                source.write_bytes(b"changed")
                with self.assertRaises(photomosaic.ImageError):
                    items[0].verify()
                self.assertFalse(items[1].record.success)
                self.assertIn(items[1].record.error.code, ("unsupported_format", "corrupt_input"))
            finally:
                pool.cache.cleanup()

    def test_cache_key_and_invalidation_cover_source_and_settings(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.png"
            Image.new("RGB", (8, 8), (10, 20, 30)).save(source)
            digest = photomosaic.content_hash(source)
            cache = photomosaic.PrivateAnalysisCache()
            try:
                record = photomosaic.decode_image(source)
                small = photomosaic.NormalizationSettings(thumbnail_size=32)
                large = photomosaic.NormalizationSettings(thumbnail_size=64)
                small_key = cache.cache_key(digest, small)
                large_key = cache.cache_key(digest, large)
                self.assertNotEqual(small_key, large_key)
                cache.get_or_create(record, digest, small)
                self.assertGreater(cache.invalidate(digest), 0)
            finally:
                cache.cleanup()

    def test_import_cancellation_and_folder_inventory_are_bounded(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for index in range(20):
                Image.new("RGB", (4, 4), (index, index, index)).save(root / f"{index:02d}.png")
            expanded = cli._expand_local_paths([root])
            self.assertEqual(len(expanded), 20)

            cancel = threading.Event()
            completed = []
            pool = photomosaic.ImagePool(limits=photomosaic.PoolLimits(max_files_per_import=20))
            try:
                def progress(update):
                    completed.append(update)
                    if len(completed) == 2:
                        cancel.set()
                imported = pool.import_files(expanded, cancel_event=cancel,
                                             progress_callback=progress)
                self.assertLessEqual(len(imported), 20)
                self.assertLess(len(pool.inventory), 20)
                self.assertTrue(completed[-1]["stage"] == "cancelled")
            finally:
                pool.cache.cleanup()

    def test_render_ignores_failed_inventory_items_and_only_loads_assigned_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            good = root / "good.png"
            bad = root / "bad.png"
            output = root / "mosaic.png"
            Image.new("RGB", (8, 8), (20, 40, 60)).save(good)
            bad.write_bytes(b"not an image")
            pool = photomosaic.ImagePool()
            try:
                imported = pool.import_files([good, bad], include_duplicates=True)
                usable = pool.usable
                target = photomosaic.source_from_pool_item(usable[0])
                sources = tuple(photomosaic.source_from_pool_item(item) for item in usable)
                layout = photomosaic.build_layout(
                    target.rgb, [(source.rgb.shape[1], source.rgb.shape[0]) for source in sources],
                    8, 8, photomosaic.LayoutSettings(tile_shape="square", cell_limit=1),
                )
                preview = photomosaic.build_preview_data(layout, target.source_id, target.rgb, sources)
                pool.release_full_resolution()
                result = photomosaic.render_print(preview, imported, output)
                self.assertTrue(Path(result.destination).is_file())
            finally:
                pool.cache.cleanup()

    def test_actual_cover_resize_matches_renderer_and_remainder_layout(self):
        from photomosaic import assignment
        from photomosaic import renderer

        rgb = np.arange(12 * 8 * 3, dtype=np.uint16).reshape(8, 12, 3).clip(0, 255).astype(np.uint8)
        crop = photomosaic.compute_crop(12, 8, 1.0, "center")
        cropped = rgb[crop.bounds.y0:crop.bounds.y1, crop.bounds.x0:crop.bounds.x1]
        scored = assignment._cover_resize_for_cell(cropped, 5, 3)
        rendered = renderer._cover_resize(cropped, 5, 3)
        np.testing.assert_array_equal(scored, rendered)

        layout = photomosaic.build_layout(
            rgb, [(12, 8), (10, 7), (9, 9)], 13, 9,
            photomosaic.LayoutSettings(tile_shape="square", cell_limit=4),
        )
        for row in range(layout.grid.rows):
            row_cells = [cell for cell in layout.cells if cell.row == row]
            self.assertEqual(sum(cell.width for cell in row_cells), layout.output_width)
        for column in range(layout.grid.columns):
            column_cells = [cell for cell in layout.cells if cell.column == column]
            self.assertEqual(sum(cell.height for cell in column_cells), layout.output_height)


if __name__ == "__main__":
    unittest.main()
