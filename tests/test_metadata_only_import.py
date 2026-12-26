import tempfile
import unittest
import json
import hashlib
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

import photomosaic


class MetadataOnlyImportTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def save_image(self, name="image.png", size=(16, 12), color=(30, 80, 160)):
        path = self.root / name
        Image.fromarray(np.full((size[1], size[0], 3), color, dtype=np.uint8)).save(path)
        return path

    def test_metadata_only_import_decodes_cold_and_writes_metadata_only(self):
        source = self.save_image()
        cache = photomosaic.PrivateAnalysisCache(storage_limit=1024 * 1024)
        pool = photomosaic.ImagePool(cache=cache)
        try:
            with patch("photomosaic.pool.decode_image", wraps=photomosaic.decode_image) as decode:
                with patch("photomosaic.pool.probe_image", wraps=photomosaic.probe_image) as probe:
                    item = pool.import_files([source], metadata_only=True)[0]
            decode.assert_called_once()
            probe.assert_called_once()
            self.assertTrue(item.record.success, item.record.error)
            self.assertEqual(item.record.metadata.original_size, (16, 12))
            self.assertIsNone(item.record.rgb_srgb)
            self.assertIsNone(item.thumbnail)
            self.assertGreater(cache.cache_bytes, 0)
            entry = next(path for path in cache.entries_dir.iterdir() if path.is_dir())
            self.assertTrue((entry / "metadata.json").is_file())
            self.assertFalse((entry / "thumbnail.png").exists())
            np.testing.assert_array_equal(
                item.load_full_resolution()[0, 0],
                np.array((30, 80, 160), dtype=np.uint8),
            )
        finally:
            pool.cache.cleanup()

    def test_metadata_only_cache_quota_preserves_cache_error(self):
        source = self.save_image("quota.png")
        cache = photomosaic.PrivateAnalysisCache(storage_limit=1)
        pool = photomosaic.ImagePool(cache=cache)
        try:
            with patch("photomosaic.pool.decode_image", wraps=photomosaic.decode_image):
                item = pool.import_files([source], metadata_only=True)[0]
            self.assertFalse(item.record.success)
            self.assertEqual(item.record.error.code, "session_storage_limit")
            self.assertEqual(cache.cache_bytes, 0)
        finally:
            pool.cache.cleanup()

    def test_malformed_cached_metadata_is_a_miss_not_a_success(self):
        source = self.save_image("malformed-cache.png")
        cache_root = self.root / "malformed-cache"
        first_cache = photomosaic.PrivateAnalysisCache(persistent_root=cache_root,
                                                       storage_limit=1024 * 1024)
        first_pool = photomosaic.ImagePool(cache=first_cache)
        first_pool.import_files([source])
        first_cache.cleanup()

        metadata_path = next(
            path / "metadata.json"
            for path in cache_root.joinpath("analysis-cache").iterdir()
            if path.is_dir() and (path / "metadata.json").is_file()
        )
        payload = json.loads(metadata_path.read_text("utf-8"))
        payload["record"]["size"] = [0, 12]
        metadata_path.write_text(json.dumps(payload), encoding="utf-8")

        second_cache = photomosaic.PrivateAnalysisCache(persistent_root=cache_root,
                                                        storage_limit=1024 * 1024)
        second_pool = photomosaic.ImagePool(cache=second_cache)
        try:
            with patch("photomosaic.pool.probe_image", wraps=photomosaic.probe_image) as probe:
                with patch("photomosaic.pool.decode_image", wraps=photomosaic.decode_image) as decode:
                    item = second_pool.import_files([source], metadata_only=True)[0]
            probe.assert_called_once()
            decode.assert_called_once()
            self.assertTrue(item.record.success, item.record.error)
            self.assertIsNone(item.thumbnail)
        finally:
            second_pool.cache.cleanup()

    def test_metadata_only_reuses_cached_metadata_without_pixels_or_probe(self):
        source = self.save_image("cached.png")
        cache_root = self.root / "persistent-cache"
        first_cache = photomosaic.PrivateAnalysisCache(persistent_root=cache_root,
                                                       storage_limit=1024 * 1024)
        first_pool = photomosaic.ImagePool(cache=first_cache)
        first_pool.import_files([source])

        second_cache = photomosaic.PrivateAnalysisCache(persistent_root=cache_root,
                                                        storage_limit=1024 * 1024)
        second_pool = photomosaic.ImagePool(cache=second_cache)
        try:
            with patch("photomosaic.pool.os.utime", wraps=__import__("os").utime) as touch:
                with patch("photomosaic.pool.decode_image") as decode:
                    with patch("photomosaic.pool.probe_image") as probe:
                        item = second_pool.import_files([source], metadata_only=True)[0]
            decode.assert_not_called()
            probe.assert_not_called()
            touch.assert_called_once()
            self.assertTrue(item.record.success, item.record.error)
            self.assertIsNone(item.record.rgb_srgb)
            self.assertIsNone(item.thumbnail)
            self.assertEqual(second_pool.import_profile["cache_hits"], 1)
            self.assertEqual(second_pool.import_profile["cache_misses"], 0)
        finally:
            second_pool.cache.cleanup()
            first_pool.cache.cleanup()

    def test_cli_cold_then_warm_metadata_across_fresh_cache_instances(self):
        source = self.save_image("cli-cold-warm.png")
        cache_root = self.root / "cli-metadata-cache"

        cold_cache = photomosaic.PrivateAnalysisCache(
            persistent_root=cache_root, storage_limit=1024 * 1024,
        )
        cold_pool = photomosaic.ImagePool(cache=cold_cache)
        cold_item = cold_pool.import_files([source], metadata_only=True)[0]
        self.assertTrue(cold_item.record.success, cold_item.record.error)
        self.assertIsNone(cold_item.thumbnail)
        cold_cache.cleanup()

        warm_cache = photomosaic.PrivateAnalysisCache(
            persistent_root=cache_root, storage_limit=1024 * 1024,
        )
        warm_pool = photomosaic.ImagePool(cache=warm_cache)
        try:
            with patch("photomosaic.pool.probe_image") as probe:
                with patch("photomosaic.pool.decode_image") as decode:
                    warm_item = warm_pool.import_files([source], metadata_only=True)[0]
            probe.assert_not_called()
            decode.assert_not_called()
            self.assertTrue(warm_item.record.success, warm_item.record.error)
            self.assertIsNone(warm_item.record.rgb_srgb)
            self.assertIsNone(warm_item.thumbnail)
            self.assertEqual(warm_pool.import_profile["cache_hits"], 1)
        finally:
            warm_pool.cache.cleanup()

    def test_browser_import_after_metadata_only_cold_creates_thumbnail(self):
        source = self.save_image("browser-after-cli.png")
        cache_root = self.root / "browser-regeneration"
        cli_cache = photomosaic.PrivateAnalysisCache(
            persistent_root=cache_root, storage_limit=1024 * 1024,
        )
        cli_pool = photomosaic.ImagePool(cache=cli_cache)
        cli_item = cli_pool.import_files([source], metadata_only=True)[0]
        self.assertTrue(cli_item.record.success, cli_item.record.error)
        cli_cache.cleanup()

        browser_cache = photomosaic.PrivateAnalysisCache(
            persistent_root=cache_root, storage_limit=1024 * 1024,
        )
        browser_pool = photomosaic.ImagePool(cache=browser_cache)
        try:
            item = browser_pool.import_files([source])[0]
            self.assertTrue(item.record.success, item.record.error)
            self.assertIsNotNone(item.thumbnail)
            entry = next(path for path in browser_cache.entries_dir.iterdir()
                         if path.is_dir())
            self.assertTrue((entry / "thumbnail.png").is_file())
        finally:
            browser_pool.cache.cleanup()

    def test_metadata_only_does_not_read_thumbnail_for_old_browser_entry(self):
        source = self.save_image("old-browser-entry.png")
        cache_root = self.root / "old-browser-entry"
        normal_cache = photomosaic.PrivateAnalysisCache(
            persistent_root=cache_root, storage_limit=1024 * 1024,
        )
        normal_pool = photomosaic.ImagePool(cache=normal_cache)
        normal_pool.import_files([source])
        normal_cache.cleanup()

        metadata_cache = photomosaic.PrivateAnalysisCache(
            persistent_root=cache_root, storage_limit=1024 * 1024,
        )
        metadata_pool = photomosaic.ImagePool(cache=metadata_cache)
        try:
            with patch("PIL.Image.open") as image_open:
                item = metadata_pool.import_files([source], metadata_only=True)[0]
            image_open.assert_not_called()
            self.assertTrue(item.record.success, item.record.error)
            self.assertIsNone(item.thumbnail)
        finally:
            metadata_pool.cache.cleanup()

    def test_metadata_only_source_verification_and_clear_cache(self):
        source = self.save_image("verified.png")
        cache_root = self.root / "verification-cache"
        cache = photomosaic.PrivateAnalysisCache(
            persistent_root=cache_root, storage_limit=1024 * 1024,
        )
        pool = photomosaic.ImagePool(cache=cache)
        item = pool.import_files([source], metadata_only=True)[0]
        item.verify()
        self.assertTrue(source.is_file())

        Image.new("RGB", (16, 12), (250, 1, 2)).save(source)
        with self.assertRaisesRegex(photomosaic.ImageError, "changed after import"):
            item.verify()

        cache.clear()
        self.assertEqual(cache.cache_bytes, 0)
        self.assertFalse(any(cache.entries_dir.iterdir()))
        cache.cleanup()

    def test_descriptor_corruption_and_legacy_entries_are_cache_misses(self):
        cache = photomosaic.PrivateAnalysisCache(storage_limit=1024 * 1024)
        try:
            self.assertTrue(cache.put_descriptor(("test", 1), b"a" * 384, "hash-1"))
            entry = next(path for path in cache.entries_dir.iterdir()
                         if path.name.startswith("descriptor-"))
            payload_path = entry / "descriptor.bin"
            metadata_path = entry / "metadata.json"
            digest_payload = json.loads(metadata_path.read_text("utf-8"))
            self.assertEqual(
                digest_payload["payload_sha256"],
                hashlib.sha256(b"a" * 384).hexdigest(),
            )

            corrupted = bytearray(payload_path.read_bytes())
            corrupted[len(corrupted) // 2] = 0x7f
            payload_path.write_bytes(corrupted)
            self.assertIsNone(cache.get_descriptor(("test", 1)))
            self.assertFalse(entry.exists())

            self.assertTrue(cache.put_descriptor(("test", 2), b"b" * 384, "hash-2"))
            legacy_entry = next(path for path in cache.entries_dir.iterdir()
                                if path.name.startswith("descriptor-"))
            legacy_metadata = legacy_entry / "metadata.json"
            payload = json.loads(legacy_metadata.read_text("utf-8"))
            payload.pop("payload_sha256", None)
            legacy_metadata.write_text(json.dumps(payload), encoding="utf-8")
            self.assertIsNone(cache.get_descriptor(("test", 2)))
        finally:
            cache.cleanup()

    def test_browser_import_path_preserves_full_decode_behavior(self):
        source = self.save_image("browser.png")
        pool = photomosaic.ImagePool()
        try:
            with patch("photomosaic.pool.decode_image", wraps=photomosaic.decode_image) as decode:
                item = pool.import_files([source])[0]
            decode.assert_called_once()
            self.assertTrue(item.record.success, item.record.error)
            self.assertIsNotNone(item.thumbnail)
            self.assertIsNone(item.record.rgb_srgb)
            rgb = item.load_full_resolution()
            self.assertEqual(rgb.shape[:2], (12, 16))
        finally:
            pool.cache.cleanup()


if __name__ == "__main__":
    unittest.main()
