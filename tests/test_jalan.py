import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rich.console import Console

import jalan
from media_progress import ProgressEvent


class JalanTests(unittest.TestCase):
    def test_runs_video_converter_before_image_compressor_for_each_folder(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            list_file = root / "list.txt"
            paths = ["/tmp/first folder", "/tmp/second-folder"]
            list_file.write_text("\n".join(paths) + "\n", encoding="utf-8")
            events = []

            def convert_videos(path, progress_callback=None, **kwargs):
                events.append(f"video:{path}")

            def compress_images(path, progress_callback=None):
                events.append(f"image:{path}")

            jalan.process_file(
                str(list_file),
                console=Console(file=io.StringIO(), force_terminal=False),
                video_converter=convert_videos,
                image_compressor=compress_images,
            )

            self.assertEqual(
                events,
                [
                    "video:/tmp/first folder",
                    "image:/tmp/first folder",
                    "video:/tmp/second-folder",
                    "image:/tmp/second-folder",
                ],
            )

    def test_displays_folder_file_totals_active_files_and_zip_progress(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            media_folder = root / "album"
            media_folder.mkdir()
            video_file = media_folder / "clip.mp4"
            image_file = media_folder / "photo.jpg"
            video_file.write_bytes(b"video")
            image_file.write_bytes(b"image")

            bin_directory = root / "bin"
            bin_directory.mkdir()
            mogrify = bin_directory / "mogrify"
            mogrify.write_text(
                "#!/usr/bin/env python3\n"
                "print(' JPG* JPEG rw- Joint Photographic Experts Group')\n",
                encoding="utf-8",
            )
            mogrify.chmod(0o755)

            list_file = root / "list.txt"
            list_file.write_text(f"{media_folder}\n", encoding="utf-8")
            console = Console(
                file=io.StringIO(), force_terminal=False, width=120, record=True
            )

            def convert_videos(path, progress_callback=None, **kwargs):
                progress_callback(
                    ProgressEvent(str(video_file), "video", "started", percent=0)
                )
                progress_callback(
                    ProgressEvent(str(video_file), "video", "progress", percent=45)
                )
                progress_callback(
                    ProgressEvent(str(video_file), "video", "completed", percent=100)
                )

            def compress_images(path, progress_callback=None):
                progress_callback(
                    ProgressEvent(str(image_file), "image", "started", percent=0)
                )
                progress_callback(
                    ProgressEvent(str(image_file), "image", "progress", percent=62)
                )
                progress_callback(
                    ProgressEvent(str(image_file), "image", "completed", percent=100)
                )
                progress_callback(
                    ProgressEvent(
                        str(image_file), "zip", "started", completed=0, total=1
                    )
                )
                progress_callback(
                    ProgressEvent(
                        str(image_file),
                        "zip",
                        "progress",
                        percent=100,
                        completed=1,
                        total=1,
                    )
                )

            with patch.dict(
                os.environ,
                {"PATH": f"{bin_directory}{os.pathsep}{os.environ['PATH']}"},
            ):
                jalan.process_file(
                    str(list_file),
                    console=console,
                    video_converter=convert_videos,
                    image_compressor=compress_images,
                )

            output = console.export_text()
            self.assertIn("Folder 1/1", output)
            self.assertIn("album", output)
            self.assertIn("2/2", output)
            self.assertIn("clip.mp4", output)
            self.assertIn("photo.jpg", output)
            self.assertIn("ZIP", output)

    def test_counts_recode_marked_media_as_skipped_items(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            media_folder = root / "album"
            media_folder.mkdir()
            video_file = media_folder / "clip_recode.mp4"
            image_file = media_folder / "photo_recode.jpg"
            video_file.write_bytes(b"video")
            image_file.write_bytes(b"image")

            bin_directory = root / "bin"
            bin_directory.mkdir()
            mogrify = bin_directory / "mogrify"
            mogrify.write_text(
                "#!/usr/bin/env python3\n"
                "print(' JPG* JPEG rw- Joint Photographic Experts Group')\n",
                encoding="utf-8",
            )
            mogrify.chmod(0o755)

            list_file = root / "list.txt"
            list_file.write_text(f"{media_folder}\n", encoding="utf-8")
            console = Console(
                file=io.StringIO(), force_terminal=False, width=120, record=True
            )

            def convert_videos(path, progress_callback=None, **kwargs):
                progress_callback(
                    ProgressEvent(str(video_file), "video", "skipped", percent=100)
                )

            def compress_images(path, progress_callback=None):
                progress_callback(
                    ProgressEvent(str(image_file), "image", "skipped", percent=100)
                )
                progress_callback(
                    ProgressEvent(
                        str(image_file), "zip", "started", completed=0, total=1
                    )
                )
                progress_callback(
                    ProgressEvent(
                        str(image_file),
                        "zip",
                        "completed",
                        percent=100,
                        completed=1,
                        total=1,
                    )
                )

            with patch.dict(
                os.environ,
                {"PATH": f"{bin_directory}{os.pathsep}{os.environ['PATH']}"},
            ):
                jalan.process_file(
                    str(list_file),
                    console=console,
                    video_converter=convert_videos,
                    image_compressor=compress_images,
                )

            output = console.export_text()
            self.assertIn("2/2", output)
            self.assertIn("Skipped video: clip_recode.mp4", output)
            self.assertIn("Skipped image: photo_recode.jpg", output)


if __name__ == "__main__":
    unittest.main()
