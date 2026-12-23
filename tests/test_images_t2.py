import hashlib
import os
import threading
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

import photomosaic
import photomosaic.pool as pool_module


class T2PoolAndCacheTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def save_image(self, name="image.png", size=(8, 6), color=(100, 120, 140)):
        path = self.root / name
        Image.fromarray(np.full((size[1], size[0], 3), color, dtype=np.uint8)).save(path)
        return path

    def test_exact_duplicates_can_be_excluded_or_included(self):
        first = self.save_image("first.png")
        second = self.root / "second.png"
        second.write_bytes(first.read_bytes())

        excluded = photomosaic.ImagePool()
        try:
            with patch("photomosaic.pool.decode_image", wraps=photomosaic.decode_image) as decode:
                items = excluded.import_files([first, second])
            decode.assert_called_once()
            self.assertEqual(len(excluded.duplicate_groups), 1)
            self.assertTrue(items[0].duplicate is False)
            self.assertTrue(items[1].duplicate)
            self.assertEqual(len(excluded.records), 1)

            digest = items[0].content_hash
            excluded.set_duplicate_inclusion(digest, True)
            self.assertEqual(len(excluded.records), 2)
            excluded.set_duplicate_inclusion(digest, False)
            self.assertEqual(len(excluded.records), 1)
        finally:
            excluded.cache.cleanup()

    def test_changed_source_content_changes_cache_key_and_thumbnail(self):
        source = self.save_image("source.png", color=(10, 20, 30))
        settings = photomosaic.NormalizationSettings(thumbnail_size=32)
        cache = photomosaic.PrivateAnalysisCache(storage_limit=1024 * 1024)
        try:
            record = photomosaic.decode_image(source)
            digest = photomosaic.content_hash(source)
            thumb_one, _, key_one = cache.get_or_create(record, digest, settings)

            Image.fromarray(np.full((6, 8, 3), (200, 210, 220), dtype=np.uint8)).save(source)
            changed_digest = photomosaic.content_hash(source)
            changed_record = photomosaic.decode_image(source)
            thumb_two, _, key_two = cache.get_or_create(changed_record, changed_digest, settings)

            self.assertNotEqual(digest, changed_digest)
            self.assertNotEqual(key_one, key_two)
            self.assertFalse(np.array_equal(thumb_one, thumb_two))
            self.assertEqual(cache.invalidate(changed_digest), 1)
        finally:
            cache.cleanup()

    def test_changed_normalization_settings_change_cache_key(self):
        source = self.save_image("settings.png")
        record = photomosaic.decode_image(source)
        digest = photomosaic.content_hash(source)
        cache = photomosaic.PrivateAnalysisCache(storage_limit=1024 * 1024)
        try:
            _, _, first = cache.get_or_create(record, digest, photomosaic.NormalizationSettings(thumbnail_size=32))
            _, _, second = cache.get_or_create(record, digest, photomosaic.NormalizationSettings(thumbnail_size=64))
            self.assertNotEqual(first, second)
        finally:
            cache.cleanup()

    def test_broken_files_do_not_stop_other_files(self):
        broken = self.root / "broken.jpg"
        broken.write_bytes(b"not an image")
        good = self.save_image("good.png")
        pool = photomosaic.ImagePool()
        try:
            pool.import_files([broken, good])
            self.assertEqual(len(pool.errors), 1)
            self.assertEqual(len(pool.records), 1)
            self.assertIsNotNone(pool.errors[0].record.error)
        finally:
            pool.cache.cleanup()

    def test_mpo_import_creates_eligible_record_and_thumbnail(self):
        source = self.root / "stereo.mpo"
        primary = Image.new("RGB", (8, 6), (240, 10, 10))
        secondary = Image.new("RGB", (8, 6), (10, 10, 240))
        primary.save(source, format="MPO", save_all=True, append_images=[secondary])
        pool = photomosaic.ImagePool()
        try:
            items = pool.import_files([source])
            self.assertTrue(items[0].record.success, items[0].record.error)
            self.assertEqual(items[0].record.format, "mpo")
            self.assertEqual(len(pool.records), 1)
            self.assertIsNotNone(items[0].thumbnail)
            self.assertGreater(int(items[0].thumbnail[:, :, 0].min()), 200)
            self.assertLess(int(items[0].thumbnail[:, :, 2].max()), 50)
        finally:
            pool.cache.cleanup()

    def test_jpeg_and_mpo_import_keep_first_frame_and_cache_metadata(self):
        jpeg = self.root / "ordinary.jpg"
        Image.new("RGB", (12, 8), (20, 120, 220)).save(jpeg, format="JPEG")
        mpo = self.root / "stereo-cache.mpo"
        Image.new("RGB", (8, 6), (240, 10, 10)).save(
            mpo, format="MPO", save_all=True,
            append_images=[Image.new("RGB", (8, 6), (10, 10, 240))],
        )
        cache = photomosaic.PrivateAnalysisCache(storage_limit=1024 * 1024)
        settings = photomosaic.NormalizationSettings()
        first = photomosaic.ImagePool(cache=cache, settings=settings)
        second = photomosaic.ImagePool(cache=cache, settings=settings)
        try:
            first_items = first.import_files([jpeg, mpo])
            with patch("photomosaic.pool.decode_image") as decode:
                second_items = second.import_files([jpeg, mpo])
            decode.assert_not_called()
            self.assertTrue(all(item.record.success for item in first_items + second_items))
            self.assertEqual(second_items[0].record.format, "jpeg")
            self.assertEqual(second_items[1].record.format, "mpo")
            self.assertEqual(second_items[1].record.metadata.frame_count, 2)
            self.assertEqual([item.thumbnail.tolist() for item in first_items],
                             [item.thumbnail.tolist() for item in second_items])
        finally:
            cache.cleanup()

    def test_source_change_during_hash_probe_or_decode_is_rejected(self):
        real_sha256 = hashlib.sha256

        def mutate(source):
            state = source.stat()
            os.utime(source, ns=(state.st_atime_ns, state.st_mtime_ns + 1_000_000_000))

        for stage in ("hash", "probe", "decode"):
            with self.subTest(stage=stage):
                source = self.save_image(f"changed-{stage}.png")
                pool = photomosaic.ImagePool()
                try:
                    if stage == "hash":
                        class MutatingDigest:
                            def __init__(self):
                                self.digest = real_sha256()
                                self.changed = False

                            def update(self, value):
                                self.digest.update(value)
                                if not self.changed:
                                    self.changed = True
                                    mutate(source)

                            def hexdigest(self):
                                return self.digest.hexdigest()

                        context = patch("photomosaic.pool.hashlib.sha256", side_effect=MutatingDigest)
                    elif stage == "probe":
                        original = pool_module.probe_image

                        def changing_probe(*args, **kwargs):
                            mutate(source)
                            return original(*args, **kwargs)

                        context = patch("photomosaic.pool.probe_image", side_effect=changing_probe)
                    else:
                        original = pool_module.decode_image

                        def changing_decode(*args, **kwargs):
                            mutate(source)
                            return original(*args, **kwargs)

                        context = patch("photomosaic.pool.decode_image", side_effect=changing_decode)
                    with context:
                        item = pool.import_files([source])[0]
                    self.assertFalse(item.record.success)
                    self.assertEqual(item.record.error.code, "corrupt_input")
                finally:
                    pool.cache.cleanup()

    def test_import_cancellation_stops_before_next_source(self):
        first = self.save_image("cancel-first.png")
        second = self.save_image("cancel-second.png")
        cancellation = threading.Event()
        progress = []
        pool = photomosaic.ImagePool()
        try:
            def on_progress(update):
                progress.append(update)
                if update.get("stage") == "importing" and update.get("completed") == 1:
                    cancellation.set()

            items = pool.import_files([first, second], cancel_event=cancellation,
                                      progress_callback=on_progress)
            self.assertEqual(len(items), 1)
            self.assertEqual(progress[-1]["stage"], "cancelled")
        finally:
            pool.cache.cleanup()

    def test_private_permissions_and_cleanup(self):
        cache = photomosaic.PrivateAnalysisCache(session_dir=self.root / "private")
        source = self.save_image("private-image.png")
        record = photomosaic.decode_image(source)
        cache.get_or_create(record, photomosaic.content_hash(source), photomosaic.NormalizationSettings())

        if os.name != "nt":
            self.assertEqual(os.stat(cache.root).st_mode & 0o777, 0o700)
            self.assertEqual(os.stat(cache.entries_dir).st_mode & 0o777, 0o700)
            for entry in cache.entries_dir.iterdir():
                if entry.is_dir():
                    self.assertEqual(os.stat(entry).st_mode & 0o777, 0o700)
                    for file in entry.iterdir():
                        self.assertEqual(os.stat(file).st_mode & 0o777, 0o600)

        cache.cleanup()
        self.assertTrue(cache.root.exists())
        self.assertFalse(cache.entries_dir.exists())

    def test_file_pool_and_analysis_resource_limits(self):
        first = self.save_image("one.png", size=(10, 10))
        second = self.save_image("two.png", size=(10, 10))
        third = self.save_image("three.png", size=(10, 10))

        pool = photomosaic.ImagePool(limits=photomosaic.PoolLimits(
            max_files_per_import=2,
            max_pool_count=2,
            max_file_bytes=1,
            per_file_decoded_pixels=100,
            analysis_resource_pixels=20,
            session_storage_bytes=1024 * 1024,
        ))
        try:
            pool.import_files([first, second, third])
            self.assertTrue(any(item.record.error and item.record.error.code == "pool_limit" for item in pool.inventory))
            byte_limited = photomosaic.ImagePool(limits=photomosaic.PoolLimits(max_file_bytes=1))
            try:
                items = byte_limited.import_files([first])
                self.assertEqual(items[0].record.error.code, "pool_limit")
            finally:
                byte_limited.cache.cleanup()

            analysis = photomosaic.ImagePool(limits=photomosaic.PoolLimits(analysis_resource_pixels=20))
            try:
                items = analysis.import_files([first])
                self.assertFalse(items[0].record.success)
                self.assertEqual(items[0].record.error.code, "analysis_resource_limit")
            finally:
                analysis.cache.cleanup()
        finally:
            pool.cache.cleanup()

    def test_repeated_import_cannot_bypass_pool_count_limit(self):
        first = self.save_image("pool-one.png")
        second = self.save_image("pool-two.png")
        third = self.save_image("pool-three.png")
        pool = photomosaic.ImagePool(limits=photomosaic.PoolLimits(max_pool_count=2))
        try:
            pool.import_files([first, second])
            rejected = pool.import_files([third])
            self.assertEqual(len(pool.inventory), 2)
            self.assertEqual(rejected[0].record.error.code, "pool_limit")
        finally:
            pool.cache.cleanup()

    def test_analysis_limit_is_checked_before_decode(self):
        source = self.save_image("large-analysis.png", size=(100, 100))
        pool = photomosaic.ImagePool(limits=photomosaic.PoolLimits(analysis_resource_pixels=20))
        try:
            with patch("photomosaic.pool.decode_image") as decode:
                items = pool.import_files([source])
            decode.assert_not_called()
            self.assertEqual(items[0].record.error.code, "analysis_resource_limit")
        finally:
            pool.cache.cleanup()

    def test_import_probes_snapshot_only_once_before_decode(self):
        source = self.save_image("single-probe.png")
        pool = photomosaic.ImagePool()
        try:
            with patch("photomosaic.pool.probe_image", wraps=photomosaic.probe_image) as probe:
                items = pool.import_files([source])
            self.assertTrue(items[0].record.success, items[0].record.error)
            probe.assert_called_once()
        finally:
            pool.cache.cleanup()

    def test_source_reload_reuses_import_probe_metadata(self):
        source = self.save_image("reload-probe.png", color=(25, 100, 210))
        pool = photomosaic.ImagePool()
        try:
            item = pool.import_files([source])[0]
            with patch("photomosaic.images.probe_image") as probe, patch("photomosaic.pool.decode_image") as decode:
                rgb = item.load_full_resolution()
            probe.assert_not_called()
            decode.assert_not_called()
            np.testing.assert_array_equal(rgb[0, 0], np.array((25, 100, 210), dtype=np.uint8))
        finally:
            pool.cache.cleanup()

    def test_changed_source_is_rejected_before_cached_pixels_are_used(self):
        source = self.save_image("changed-cache-source.png", color=(25, 100, 210))
        pool = photomosaic.ImagePool()
        try:
            item = pool.import_files([source])[0]
            Image.fromarray(np.full((6, 8, 3), (220, 30, 40), dtype=np.uint8)).save(source)
            with self.assertRaises(photomosaic.ImageError) as raised:
                item.load_full_resolution()
            self.assertIn("changed", str(raised.exception).lower())
        finally:
            pool.cache.cleanup()

    def test_normalized_pixels_survive_cache_reload_and_key_modes_are_separate(self):
        source = self.save_image("normalized-cache.png", color=(25, 100, 210))
        record = photomosaic.decode_image(source)
        digest = photomosaic.content_hash(source)
        cache = photomosaic.PrivateAnalysisCache(storage_limit=1024 * 1024)
        try:
            baseline = photomosaic.NormalizationSettings(thumbnail_size=32)
            thumbnail, _, baseline_key = cache.get_or_create(record, digest, baseline)
            cached = cache.get_cached(digest, baseline, str(source))
            self.assertIsNotNone(thumbnail)
            self.assertIsNotNone(cached)
            np.testing.assert_array_equal(cached[1].rgb_srgb, record.rgb_srgb)

            rotated = photomosaic.NormalizationSettings(
                thumbnail_size=32, orientation_mode="stored-orientation",
            )
            plain = photomosaic.NormalizationSettings(
                thumbnail_size=32, color_mode="plain",
            )
            _, _, rotated_key = cache.get_or_create(record, digest, rotated)
            _, _, plain_key = cache.get_or_create(record, digest, plain)
            self.assertNotEqual(baseline_key, rotated_key)
            self.assertNotEqual(baseline_key, plain_key)
            self.assertEqual(cache.invalidate(digest), 3)
        finally:
            cache.cleanup()

    def test_duplicate_cache_reused_across_paths(self):
        first = self.save_image("cache-one.png")
        second = self.root / "cache-two.png"
        second.write_bytes(first.read_bytes())
        first_record = photomosaic.decode_image(first)
        second_record = photomosaic.decode_image(second)
        digest = photomosaic.content_hash(first)
        cache = photomosaic.PrivateAnalysisCache(storage_limit=1024 * 1024)
        try:
            _, _, first_key = cache.get_or_create(first_record, digest, photomosaic.NormalizationSettings(thumbnail_size=32))
            thumbnail, _, second_key = cache.get_or_create(second_record, digest, photomosaic.NormalizationSettings(thumbnail_size=32))
            self.assertEqual(first_key, second_key)
            self.assertIsNotNone(thumbnail)
        finally:
            cache.cleanup()

    def test_broken_duplicate_files_are_grouped(self):
        first = self.root / "broken-one.jpg"
        second = self.root / "broken-two.jpg"
        first.write_bytes(b"broken duplicate")
        second.write_bytes(b"broken duplicate")
        pool = photomosaic.ImagePool()
        try:
            pool.import_files([first, second])
            digest = first.read_bytes()
            self.assertEqual(len(pool.duplicate_groups), 1)
            group = next(iter(pool.duplicate_groups.values()))
            self.assertEqual(len(group.paths), 2)
            self.assertEqual(pool.errors[0].record.error.code, "unsupported_format")
        finally:
            pool.cache.cleanup()

    def test_corrupt_cache_entry_is_rebuilt(self):
        source = self.save_image("corrupt-cache.png")
        record = photomosaic.decode_image(source)
        digest = photomosaic.content_hash(source)
        settings = photomosaic.NormalizationSettings(thumbnail_size=32)
        cache = photomosaic.PrivateAnalysisCache(storage_limit=1024 * 1024)
        try:
            cache.get_or_create(record, digest, settings)
            entry = next(path for path in cache.entries_dir.iterdir() if path.is_dir())
            (entry / "thumbnail.png").write_bytes(b"not a png")
            thumbnail, _, result = cache.get_or_create(record, digest, settings)
            self.assertIsNotNone(thumbnail)
            self.assertIsNotNone(result)
        finally:
            cache.cleanup()

    def test_cache_write_error_is_per_file(self):
        source = self.save_image("cache-error.png")
        record = photomosaic.decode_image(source)
        digest = photomosaic.content_hash(source)
        pool = photomosaic.ImagePool(cache=photomosaic.PrivateAnalysisCache(storage_limit=1024 * 1024))
        try:
            with patch("photomosaic.pool._png_bytes", side_effect=MemoryError("cache allocation failed")):
                items = pool.import_files([source])
            self.assertFalse(items[0].record.success)
            self.assertEqual(items[0].record.error.code, "cache_error")
        finally:
            pool.cache.cleanup()

    def test_session_storage_limit_and_cleanup(self):
        source = self.save_image("storage.png")
        cache = photomosaic.PrivateAnalysisCache(storage_limit=1)
        try:
            record = photomosaic.decode_image(source)
            thumbnail, _, result = cache.get_or_create(record, photomosaic.content_hash(source), photomosaic.NormalizationSettings())
            self.assertIsNone(thumbnail)
            self.assertEqual(result, "session_storage_limit")
        finally:
            cache.cleanup()
        self.assertFalse(cache.root.exists())


if __name__ == "__main__":
    unittest.main()
