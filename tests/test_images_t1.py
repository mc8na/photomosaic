import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageCms, ImageOps

import pillow_heif
import photomosaic


class T1ImageTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def save_synthetic(self, name="image.png", size=(3, 2), alpha=False):
        arr = np.zeros((size[1], size[0], 4 if alpha else 3), dtype=np.uint8)
        arr[..., 0] = 255
        arr[..., 1] = np.arange(size[0] * size[1], dtype=np.uint32).reshape(size[1], size[0]).astype(np.uint8)
        arr[..., 2] = 32
        if alpha:
            arr[..., 3] = 128
        path = self.root / name
        mode = "RGBA" if alpha else "RGB"
        Image.fromarray(arr).save(path)
        return path

    def test_supported_pillow_formats_and_p6_ppm(self):
        cases = (
            ("test.png", "PNG"),
            ("test.jpg", "JPEG"),
            ("test.tiff", "TIFF"),
            ("test.webp", "WEBP"),
        )
        for name, _format in cases:
            with self.subTest(name=name):
                path = self.save_synthetic(name)
                record = photomosaic.decode_image(path)
                self.assertTrue(record.success, record.error)
                self.assertEqual(record.rgb_srgb.shape, (2, 3, 3))

        ppm = self.root / "test.ppm"
        ppm.write_bytes(b"P6\n3 2\n255\n" + bytes([255, 0, 32]) * 6)
        record = photomosaic.decode_image(ppm)
        self.assertTrue(record.success, record.error)
        self.assertEqual(record.format, "ppm")

        p5 = self.root / "test-p5.ppm"
        p5.write_bytes(b"P5\n3 2\n255\n" + bytes(6))
        record = photomosaic.decode_image(p5)
        self.assertFalse(record.success)
        self.assertEqual(record.error.code, "unsupported_format")

    def test_all_eight_exif_orientations(self):
        pixels = np.zeros((2, 3, 3), dtype=np.uint8)
        pixels[..., 0] = np.arange(3, dtype=np.uint8)
        pixels[..., 1] = np.arange(3, 5, dtype=np.uint8)[:1].reshape(1, 1)
        pixels[0, :, 2] = 200
        original = Image.fromarray(pixels)

        for orientation in range(1, 9):
            with self.subTest(orientation=orientation):
                path = self.root / f"orientation-{orientation}.png"
                exif = original.getexif()
                exif[274] = orientation
                original.save(path, exif=exif)

                record = photomosaic.decode_image(path)
                self.assertTrue(record.success, record.error)
                self.assertEqual(record.metadata.exif_orientation, orientation)
                self.assertTrue(record.policy.orientation_applied)

                exif_image = original.copy()
                exif_image.getexif()[274] = orientation
                expected = np.asarray(ImageOps.exif_transpose(exif_image), dtype=np.uint8)
                np.testing.assert_array_equal(record.rgb_srgb, expected)

    def test_transparency_composites_in_linear_light_over_white(self):
        path = self.root / "alpha.png"
        Image.fromarray(np.array([[[255, 0, 0, 128]]], dtype=np.uint8)).save(path)
        record = photomosaic.decode_image(path)
        self.assertTrue(record.success, record.error)
        red = record.rgb_srgb[0, 0]
        self.assertGreater(red[0], 220)
        self.assertGreater(red[1], 180)
        self.assertLess(red[1], 190)
        self.assertGreater(red[2], 180)
        self.assertLess(red[2], 190)
        self.assertIn("linear sRGB", record.policy.transparency)

    def test_untagged_is_explicit_srgb_assumption(self):
        path = self.save_synthetic("untagged.png")
        record = photomosaic.decode_image(path)
        self.assertTrue(record.success)
        self.assertEqual(record.policy.color_profile, "untagged")
        self.assertIn("sRGB", record.policy.untagged_assumption)

    def test_malformed_icc_is_error_without_approval_and_fallback_is_disclosed(self):
        path = self.save_synthetic("bad-icc.jpg")
        image = Image.open(path)
        image.save(path, icc_profile=b"not a valid ICC profile")

        rejected = photomosaic.decode_image(path)
        self.assertFalse(rejected.success)
        self.assertEqual(rejected.error.code, "malformed_metadata")

        approved = photomosaic.decode_image(path, approved_color_fallback=True)
        self.assertTrue(approved.success, approved.error)
        self.assertTrue(approved.policy.color_fallback_approved)
        self.assertIn("fallback", approved.policy.color_policy)

    def test_valid_icc_profile_converts_to_srgb(self):
        path = self.save_synthetic("icc.png")
        srgb_profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        image = Image.open(path)
        image.save(path, icc_profile=srgb_profile)

        record = photomosaic.decode_image(path)
        self.assertTrue(record.success, record.error)
        self.assertTrue(record.metadata.icc_profile_present)
        self.assertEqual(record.policy.color_profile, "icc")
        self.assertIn("sRGB", record.policy.color_policy)

    def test_valid_icc_profile_preserves_alpha_before_linear_compositing(self):
        path = self.root / "icc-alpha.png"
        srgb_profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        rgba = Image.fromarray(np.array([[[255, 0, 0, 128]]], dtype=np.uint8))
        rgba.save(path, icc_profile=srgb_profile)

        record = photomosaic.decode_image(path)
        self.assertTrue(record.success, record.error)
        red = record.rgb_srgb[0, 0]
        self.assertGreater(red[0], 220)
        self.assertGreater(red[1], 180)
        self.assertLess(red[1], 190)
        self.assertGreater(red[2], 180)
        self.assertLess(red[2], 190)
        self.assertIn("linear sRGB", record.policy.transparency)

    def test_tagged_wide_gamut_profile_converts_to_srgb_and_original_is_unchanged(self):
        profile_paths = (
            Path("/System/Library/ColorSync/Profiles/Display P3.icc"),
            Path("/System/Library/ColorSync/Profiles/AdobeRGB1998.icc"),
        )
        profile_path = next((path for path in profile_paths if path.is_file()), None)
        if profile_path is None:
            self.skipTest("No local RGB wide-gamut ICC profile available")

        path = self.save_synthetic("wide-gamut.png")
        image = Image.open(path)
        image.save(path, icc_profile=profile_path.read_bytes())

        source_before = path.read_bytes()
        record = photomosaic.decode_image(path)
        self.assertTrue(record.success, record.error)
        self.assertTrue(record.metadata.icc_profile_present)
        self.assertIn("converted to sRGB", record.policy.color_policy)
        self.assertEqual(path.read_bytes(), source_before)

    def test_corrupt_and_unknown_files_are_per_file_errors(self):
        corrupt = self.root / "corrupt.jpg"
        corrupt.write_bytes(b"not an image")
        record = photomosaic.decode_image(corrupt)
        self.assertFalse(record.success)
        self.assertIn(record.error.code, ("unsupported_format", "corrupt_input"))

        unknown = self.root / "unknown.xyz"
        unknown.write_bytes(b"unknown")
        record = photomosaic.decode_image(unknown)
        self.assertFalse(record.success)
        self.assertEqual(record.error.code, "unsupported_format")

        avif = self.root / "test.avif"
        avif.write_bytes(b"\x00\x00\x00\x18ftypavif\x00\x00\x00\x00avif")
        record = photomosaic.decode_image(avif)
        self.assertFalse(record.success)
        self.assertEqual(record.error.code, "unsupported_format")

        heic = self.root / "test.heic"
        heic.write_bytes(b"\x00\x00\x00\x18ftypheic\x00\x00\x00\x00heic")
        record = photomosaic.decode_image(heic)
        self.assertIn(record.error.code, ("unavailable_codec", "corrupt_input"))

    def test_pillow_bomb_warning_does_not_add_a_hidden_limit(self):
        path = self.save_synthetic("normal-size.png", size=(10, 10))
        with patch.object(Image, "MAX_IMAGE_PIXELS", 20):
            record = photomosaic.decode_image(path, decoded_pixel_limit=100)
        self.assertTrue(record.success, record.error)

    def test_memory_and_codec_failures_are_per_file_errors(self):
        path = self.save_synthetic("codec.png")
        with patch("PIL.Image.open", side_effect=RuntimeError("codec unavailable")):
            record = photomosaic.decode_image(path)
        self.assertFalse(record.success)
        self.assertEqual(record.error.code, "corrupt_input")

        with patch("PIL.Image.open", side_effect=MemoryError("out of memory")):
            record = photomosaic.decode_image(path)
        self.assertFalse(record.success)
        self.assertEqual(record.error.code, "memory_error")

    def test_missing_file_and_configurable_pixel_limit(self):
        missing = photomosaic.decode_image(self.root / "missing.png")
        self.assertFalse(missing.success)
        self.assertEqual(missing.error.code, "missing_file")

        path = self.save_synthetic("large.png", size=(3, 2))
        record = photomosaic.decode_image(path, decoded_pixel_limit=5)
        self.assertFalse(record.success)
        self.assertEqual(record.error.code, "pixel_limit")

    def test_multiframe_tiff_uses_first_frame_and_reports_choice(self):
        path = self.root / "frames.tiff"
        first = Image.fromarray(np.full((2, 3, 3), [255, 0, 0], dtype=np.uint8))
        second = Image.fromarray(np.full((2, 3, 3), [0, 0, 255], dtype=np.uint8))
        first.save(path, save_all=True, append_images=[second])

        record = photomosaic.decode_image(path)
        self.assertTrue(record.success, record.error)
        self.assertGreater(record.metadata.frame_count, 1)
        self.assertEqual(record.metadata.selected_frame, 0)
        self.assertIn("first displayed frame", record.policy.first_frame_policy)
        np.testing.assert_array_equal(record.rgb_srgb[:, :, 0], np.full((2, 3), 255))

    def test_mpo_uses_primary_image_with_orientation_and_pixel_limit(self):
        path = self.root / "stereo.mpo"
        first = Image.new("RGB", (3, 2), (240, 10, 10))
        second = Image.new("RGB", (3, 2), (10, 10, 240))
        exif = first.getexif()
        exif[274] = 6
        first.save(path, format="MPO", save_all=True, append_images=[second], exif=exif)
        original = path.read_bytes()

        probe = photomosaic.probe_image(path)
        self.assertTrue(probe.success, probe.error)
        self.assertEqual(probe.format, "mpo")
        self.assertEqual(probe.metadata.frame_count, 2)

        record = photomosaic.decode_image(path)
        self.assertTrue(record.success, record.error)
        self.assertEqual(record.metadata.selected_frame, 0)
        self.assertEqual(record.size, (2, 3))
        self.assertTrue(record.policy.orientation_applied)
        self.assertGreater(int(record.rgb_srgb[:, :, 0].min()), 200)
        self.assertLess(int(record.rgb_srgb[:, :, 2].max()), 50)
        self.assertEqual(path.read_bytes(), original)

        limited = photomosaic.decode_image(path, decoded_pixel_limit=5)
        self.assertFalse(limited.success)
        self.assertEqual(limited.error.code, "pixel_limit")

    def test_nclx_metadata_is_not_silently_misrepresented(self):
        srgb = photomosaic.images._nclx_policy({"nclx_profile": {
            "color_primaries": 1,
            "transfer_characteristics": 13,
            "matrix_coefficients": 0,
        }})
        self.assertIn("sRGB", srgb[0])
        self.assertIsNone(srgb[1])

        malformed = photomosaic.images._nclx_policy({"nclx_profile": {
            "color_primaries": 9,
            "transfer_characteristics": 16,
            "matrix_coefficients": 9,
        }})
        self.assertIn("unsupported", malformed[0])
        self.assertIsNotNone(malformed[1])

    def test_heif_synthetic_when_local_encoder_supports_it(self):
        if not pillow_heif.is_supported:
            self.skipTest("pillow-heif support function unavailable")
        path = self.root / "synthetic.heic"
        image = Image.fromarray(np.full((4, 6, 3), [80, 120, 160], dtype=np.uint8))
        exif = image.getexif()
        exif[274] = 6
        image.info["exif"] = exif.tobytes()
        try:
            pillow_heif.from_pillow(image).save(path)
        except (RuntimeError, ValueError, OSError) as exc:
            self.skipTest(f"local HEIF encoder unavailable: {exc}")

        record = photomosaic.decode_image(path)
        self.assertTrue(record.success, record.error)
        self.assertIn(record.format, ("heif", "heic"))
        self.assertEqual(record.size, (4, 6))
        self.assertEqual(record.metadata.exif_orientation, 6)
        self.assertTrue(record.policy.orientation_applied)
        self.assertIn(record.policy.color_policy, (
            "untagged image; assumed sRGB",
            "NCLX IEC 61966-2-1/sRGB metadata",
        ))


if __name__ == "__main__":
    unittest.main()
