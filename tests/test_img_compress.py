import json
import os
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import img_compress


FAKE_MOGRIFY = r'''#!/usr/bin/env python3
import json
import os
import sys

args = sys.argv[1:]
if args[:2] == ["-list", "format"]:
    print("      JPEG* JPEG rw- Joint Photographic Experts Group")
    print("       JPG* JPEG rw- Joint Photographic Experts Group")
    print("       PNG* PNG rw- Portable Network Graphics")
    print("      APNG VIDEO rw+ Animated Portable Network Graphics")
    print("       GIF* GIF rw+ Graphics Interchange Format")
    print("      TIFF* TIFF rw+ Tagged Image File Format")
    print("      HEIC HEIC r-- High Efficiency Image Format")
    print("       PDF PDF rw+ Portable Document Format")
    print("       SVG SVG rw+ Scalable Vector Graphics")
    raise SystemExit(0)

with open(os.environ["MOGRIFY_LOG"], "a", encoding="utf-8") as log:
    log.write(" ".join(args[:-1]) + "\n")

image_path = args[-1]
if "-monitor" in args:
    print(f"Resize/Image/{image_path}: 50% complete", file=sys.stderr, flush=True)
    print(f"Save/Image/{image_path}: 100% complete", file=sys.stderr, flush=True)
with open(image_path, encoding="utf-8") as image_file:
    image = json.load(image_file)
if image.get("fail_mogrify"):
    print("simulated mogrify failure", file=sys.stderr)
    raise SystemExit(1)

for frame in image["frames"]:
    width, height = frame
    if width > 1200:
        frame[1] = round(height * 1200 / width)
        frame[0] = 1200
if image.get("bad_output"):
    image["unreadable"] = True

with open(image_path, "w", encoding="utf-8") as image_file:
    json.dump(image, image_file)
'''

FAKE_MAGICK = r'''#!/usr/bin/env python3
import json
import sys

args = sys.argv[1:]
if not args or args[0] != "identify":
    raise SystemExit(2)

image_path = args[-1]
try:
    with open(image_path, encoding="utf-8") as image_file:
        image = json.load(image_file)
except Exception as error:
    print(str(error), file=sys.stderr)
    raise SystemExit(1)
if image.get("unreadable"):
    print("simulated unreadable image", file=sys.stderr)
    raise SystemExit(1)

for width, height in image["frames"]:
    print(f"{width} {height}")
'''


class ImageCompressTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.bin_directory = self.root / "bin"
        self.bin_directory.mkdir()
        self.mogrify_log = self.root / "mogrify.log"

        self._write_executable(self.bin_directory / "mogrify", FAKE_MOGRIFY)
        self._write_executable(self.bin_directory / "magick", FAKE_MAGICK)

        self.environment = patch.dict(
            os.environ,
            {
                "PATH": f"{self.bin_directory}{os.pathsep}{os.environ['PATH']}",
                "MOGRIFY_LOG": str(self.mogrify_log),
            },
        )
        self.environment.start()
        self.addCleanup(self.environment.stop)

    def tearDown(self):
        self.temporary_directory.cleanup()

    @staticmethod
    def _write_executable(path, contents):
        path.write_text(contents, encoding="utf-8")
        path.chmod(0o755)

    @staticmethod
    def _write_image(path, frames):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"frames": frames}), encoding="utf-8")

    def test_recursively_recodes_supported_animation_and_preserves_frames(self):
        source = self.root / "album" / "nested" / "animation.apng"
        self._write_image(source, [[2400, 1600], [1800, 900]])
        small_source = self.root / "album" / "small.jpg"
        self._write_image(small_source, [[640, 480]])

        status = img_compress.compress_images(str(self.root / "album"))

        recoded = source.with_name("animation_recode.apng")
        small_recoded = small_source.with_name("small_recode.jpg")
        nested_archive = source.parent / "images.zip"
        parent_archive = small_source.parent / "images.zip"
        self.assertEqual(status, 0)
        self.assertFalse(source.exists())
        self.assertFalse(recoded.exists())
        self.assertTrue(nested_archive.is_file())
        with zipfile.ZipFile(nested_archive) as archive:
            result = json.loads(archive.read(recoded.name))
        self.assertEqual(len(result["frames"]), 2)
        self.assertEqual([frame[0] for frame in result["frames"]], [1200, 1200])
        self.assertFalse(small_source.exists())
        self.assertFalse(small_recoded.exists())
        with zipfile.ZipFile(parent_archive) as archive:
            small_result = json.loads(archive.read(small_recoded.name))
        self.assertEqual(
            small_result["frames"], [[640, 480]]
        )
        mogrify_arguments = self.mogrify_log.read_text(encoding="utf-8")
        self.assertIn("-resize 1200x>", mogrify_arguments)
        self.assertIn("-quality 80%", mogrify_arguments)

    def test_skips_marked_images_and_sources_with_an_existing_recoded_output(self):
        marked = self.root / "album" / "already_recode.jpg"
        existing_source = self.root / "album" / "photo.jpg"
        existing_output = self.root / "album" / "photo_recode.jpg"
        self._write_image(marked, [[2000, 1000]])
        self._write_image(existing_source, [[2000, 1000]])
        self._write_image(existing_output, [[1200, 600]])
        original_output = existing_output.read_bytes()

        status = img_compress.compress_images(str(self.root / "album"))

        self.assertEqual(status, 0)
        self.assertFalse(marked.exists())
        self.assertFalse(existing_source.exists())
        self.assertFalse(existing_output.exists())
        with zipfile.ZipFile(self.root / "album" / "images.zip") as archive:
            self.assertEqual(
                archive.namelist(),
                ["already_recode.jpg", "photo.jpg", "photo_recode.jpg"],
            )
            self.assertEqual(archive.read("photo_recode.jpg"), original_output)
        self.assertFalse(self.mogrify_log.exists())

    def test_archives_failed_sources_and_continues_processing_other_images(self):
        failed_source = self.root / "album" / "broken.jpg"
        unverifiable_source = self.root / "album" / "unverifiable.png"
        good_source = self.root / "album" / "good.gif"
        failed_source.parent.mkdir(parents=True, exist_ok=True)
        failed_data = {"frames": [[1800, 1200]], "fail_mogrify": True}
        failed_source.write_text(json.dumps(failed_data), encoding="utf-8")
        self._write_image(unverifiable_source, [[1600, 900]])
        unverifiable_data = {"frames": [[1600, 900]], "bad_output": True}
        unverifiable_source.write_text(json.dumps(unverifiable_data), encoding="utf-8")
        self._write_image(good_source, [[2000, 1500], [1000, 500]])

        status = img_compress.compress_images(str(self.root / "album"))

        self.assertEqual(status, 1)
        self.assertFalse(failed_source.exists())
        self.assertFalse(unverifiable_source.exists())
        self.assertFalse(good_source.exists())
        self.assertFalse(good_source.with_name("good_recode.gif").exists())
        with zipfile.ZipFile(self.root / "album" / "images.zip") as archive:
            self.assertEqual(
                archive.namelist(),
                ["broken.jpg", "good_recode.gif", "unverifiable.png"],
            )
            self.assertEqual(
                len(json.loads(archive.read("good_recode.gif"))["frames"]), 2
            )

    def test_ignores_read_only_and_document_or_vector_formats(self):
        album = self.root / "album"
        unsupported = [
            album / "camera.heic",
            album / "document.pdf",
            album / "drawing.svg",
        ]
        for path in unsupported:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("not a raster image", encoding="utf-8")

        status = img_compress.compress_images(str(album))

        self.assertEqual(status, 0)
        self.assertTrue(all(path.exists() for path in unsupported))
        self.assertFalse(self.mogrify_log.exists())

    def test_archives_direct_images_per_folder_and_removes_them_afterward(self):
        album = self.root / "album"
        photo = album / "photo.jpg"
        video = album / "clip.mp4"
        nested_photo = album / "aa" / "nested.gif"
        self._write_image(photo, [[1800, 1200]])
        video.parent.mkdir(parents=True, exist_ok=True)
        video.write_bytes(b"video data")
        self._write_image(nested_photo, [[2000, 1000]])

        status = img_compress.compress_images(str(album))

        parent_archive = album / "images.zip"
        nested_archive = album / "aa" / "images.zip"
        self.assertEqual(status, 0)
        self.assertTrue(zipfile.is_zipfile(parent_archive))
        self.assertTrue(zipfile.is_zipfile(nested_archive))
        with zipfile.ZipFile(parent_archive) as archive:
            self.assertEqual(archive.namelist(), ["photo_recode.jpg"])
            self.assertIsNone(archive.testzip())
        with zipfile.ZipFile(nested_archive) as archive:
            self.assertEqual(archive.namelist(), ["nested_recode.gif"])
            self.assertIsNone(archive.testzip())
        self.assertFalse(photo.exists())
        self.assertFalse(photo.with_name("photo_recode.jpg").exists())
        self.assertFalse(nested_photo.exists())
        self.assertFalse(nested_photo.with_name("nested_recode.gif").exists())
        self.assertTrue(video.is_file())

    def test_keeps_recoded_image_when_zip_cannot_be_created(self):
        source = self.root / "album" / "photo.jpg"
        self._write_image(source, [[1800, 1200]])
        original_mkstemp = tempfile.mkstemp

        def fail_zip_creation(*args, **kwargs):
            if kwargs.get("suffix") == ".zip":
                raise OSError("simulated disk full")
            return original_mkstemp(*args, **kwargs)

        with patch.object(
            img_compress.tempfile, "mkstemp", side_effect=fail_zip_creation
        ):
            status = img_compress.compress_images(str(self.root / "album"))

        recoded = source.with_name("photo_recode.jpg")
        self.assertEqual(status, 1)
        self.assertFalse(source.exists())
        self.assertTrue(recoded.is_file())
        self.assertFalse((source.parent / "images.zip").exists())

    def test_does_not_overwrite_an_existing_images_archive(self):
        album = self.root / "album"
        source = album / "photo.jpg"
        album.mkdir(parents=True)
        existing_archive = album / "images.zip"
        with zipfile.ZipFile(existing_archive, "w") as archive:
            archive.writestr("previous.txt", "preserve")
        old_archive_contents = existing_archive.read_bytes()
        self._write_image(source, [[1800, 1200]])

        status = img_compress.compress_images(str(album))

        next_archive = album / "images_2.zip"
        self.assertEqual(status, 0)
        self.assertEqual(existing_archive.read_bytes(), old_archive_contents)
        self.assertFalse(source.exists())
        self.assertFalse(source.with_name("photo_recode.jpg").exists())
        with zipfile.ZipFile(next_archive) as archive:
            self.assertEqual(archive.namelist(), ["photo_recode.jpg"])
            self.assertIsNone(archive.testzip())

    def test_reports_image_processing_and_zip_progress(self):
        source = self.root / "album" / "photo.jpg"
        self._write_image(source, [[1800, 1200]])
        events = []

        status = img_compress.compress_images(
            str(self.root / "album"), progress_callback=events.append
        )

        self.assertEqual(status, 0)
        self.assertTrue(
            any(
                event.stage == "image"
                and event.status == "progress"
                and event.percent == 50
                for event in events
            )
        )
        self.assertTrue(
            any(
                event.stage == "zip"
                and event.status == "progress"
                and event.completed == 1
                and event.total == 1
                for event in events
            )
        )

    def test_pipeline_mode_keeps_each_recode_file_available_for_checkpointing(self):
        album = self.root / "album"
        source = album / "photo.jpg"
        self._write_image(source, [[1800, 1200]])
        events = []

        status = img_compress.compress_images(
            str(album), progress_callback=events.append, archive=False
        )

        self.assertEqual(status, 0)
        self.assertTrue((album / "photo_recode.jpg").is_file())
        self.assertFalse((album / "images.zip").exists())
        self.assertTrue(
            any(event.stage == "image" and event.status == "completed" for event in events)
        )
        self.assertFalse(any(event.stage == "zip" for event in events))


if __name__ == "__main__":
    unittest.main()
