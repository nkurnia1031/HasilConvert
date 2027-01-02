import io
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from rich.console import Console

import jalan
from handoff import load_handoff, save_handoff
from media_progress import ProgressEvent


class JalanTests(unittest.TestCase):
    def test_catatan_handoff_requires_all_7z_volume_parts(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            backup_root = Path(temporary_directory)
            archive_dir = backup_root / "Album"
            archive_dir.mkdir()
            first = archive_dir / "group 1.7z.001"
            third = archive_dir / "group 1.7z.003"
            first.write_bytes(b"first")
            third.write_bytes(b"third")
            parts = [
                {"path": "Album/group 1.7z.001", "size_bytes": first.stat().st_size},
                {"path": "Album/group 1.7z.003", "size_bytes": third.stat().st_size},
            ]

            self.assertFalse(jalan._verified_archive_parts(parts, str(backup_root)))

            second = archive_dir / "group 1.7z.002"
            second.write_bytes(b"second")
            parts.insert(
                1,
                {"path": "Album/group 1.7z.002", "size_bytes": second.stat().st_size},
            )
            self.assertTrue(jalan._verified_archive_parts(parts, str(backup_root)))

    def test_archive_batch_requires_drive_parts_to_match_source_sizes(self):
        import shutil

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            batch_dir = root / "batch"
            batch_dir.mkdir()
            (batch_dir / "group 1.7z.001").write_bytes(b"first volume")
            (batch_dir / "group 1.7z.002").write_bytes(b"second volume")
            real_move = shutil.move

            def truncate_second_volume(source, destination):
                result = real_move(source, destination)
                if source.endswith(".002"):
                    Path(destination).write_bytes(b"short")
                return result

            with patch.object(jalan.shutil, "move", side_effect=truncate_second_volume):
                moved_parts = jalan._move_archive_batch_to_drive(
                    str(batch_dir), str(root / "drive"), "", before_parts=[]
                )

            self.assertEqual(moved_parts, [])

    def test_source_fingerprint_changes_when_content_changes_with_same_size_and_mtime(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            source_dir = Path(temporary_directory)
            source_file = source_dir / "clip.ts"
            source_file.write_bytes(b"first")
            original_stat = source_file.stat()
            original_fingerprint = jalan._source_fingerprint(
                str(source_dir), (source_file.name,)
            )

            source_file.write_bytes(b"other")
            os.utime(
                source_file,
                ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns),
            )

            self.assertEqual(source_file.stat().st_size, original_stat.st_size)
            self.assertEqual(source_file.stat().st_mtime_ns, original_stat.st_mtime_ns)
            self.assertNotEqual(
                jalan._source_fingerprint(str(source_dir), (source_file.name,)),
                original_fingerprint,
            )

    def test_loose_video_is_checkpointed_and_skipped_after_verified_upload(self):
        import shutil
        import subprocess

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source_dir = root / "colab_belum"
            work_dir = root / "colab_work"
            backup_root = root / "drive_hasil"
            source_dir.mkdir()
            work_dir.mkdir()
            source_video = source_dir / "clip.ts"
            source_video.write_bytes(b"video source")
            (work_dir / ".pass").write_text("shared secret\n", encoding="utf-8")
            converter_calls = []

            def fake_video_converter(path, progress_callback=None, **kwargs):
                converter_calls.append(Path(path).name)
                recode = Path(path).with_name("clip_recode.mp4")
                recode.write_bytes(b"converted video")
                Path(path).unlink()
                progress_callback(
                    ProgressEvent(str(Path(path)), "video", "completed", percent=100)
                )

            def fake_7z(command, cwd=None, **kwargs):
                if command[0] != "7z":
                    return subprocess.CompletedProcess(command, 0, stdout="")
                Path(cwd, f"{command[2]}.001").write_bytes(b"encrypted archive")
                shutil.rmtree(Path(cwd, command[3]))
                return subprocess.CompletedProcess(command, 0)

            def run_once():
                with patch.object(
                    jalan.img_compress,
                    "get_supported_image_extensions",
                    return_value=set(),
                ), patch.object(
                    jalan.convert,
                    "convert_ts_to_mp4",
                    side_effect=fake_video_converter,
                ), patch.object(
                    jalan, "run_7z", side_effect=fake_7z
                ), redirect_stdout(io.StringIO()):
                    return jalan.run_colab_pipeline(
                        str(source_dir),
                        str(work_dir),
                        backup_root=str(backup_root),
                        backup=True,
                        cleanup_source=False,
                        shutdown=False,
                        quiet=True,
                        video_converter=fake_video_converter,
                        image_compressor=lambda *args, **kwargs: None,
                    )

            self.assertTrue(run_once())
            self.assertTrue((backup_root / "group 1.7z.001").is_file())
            state = load_handoff(source_dir / ".handoff" / "state.enc", "shared secret")
            record = next(iter(state["sources"].values()))
            self.assertEqual(record["status"], "uploaded")

            self.assertTrue(run_once())
            self.assertEqual(converter_calls, ["clip.ts"])

    def test_captures_normal_script_output_inside_log_panel(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            media_folder = root / "album"
            media_folder.mkdir()
            list_file = root / "list.txt"
            list_file.write_text(f"{media_folder}\n", encoding="utf-8")
            console = Console(
                file=io.StringIO(), force_terminal=False, width=120, record=True
            )

            def convert_videos(path, progress_callback=None, **kwargs):
                print("SIMULATED_VIDEO_OUTPUT")

            def compress_images(path, progress_callback=None):
                print("SIMULATED_IMAGE_OUTPUT")

            leaked_stdout = io.StringIO()
            leaked_stderr = io.StringIO()
            with redirect_stdout(leaked_stdout), redirect_stderr(leaked_stderr):
                jalan.process_file(
                    str(list_file),
                    console=console,
                    video_converter=convert_videos,
                    image_compressor=compress_images,
                )

            output = console.export_text()
            self.assertEqual(leaked_stdout.getvalue(), "")
            self.assertEqual(leaked_stderr.getvalue(), "")
            self.assertIn("Process log", output)
            self.assertIn("SIMULATED_VIDEO_OUTPUT", output)
            self.assertIn("SIMULATED_IMAGE_OUTPUT", output)
            self.assertEqual(output.count("SIMULATED_VIDEO_OUTPUT"), 1)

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
            self.assertIn("source 1/1", output)
            self.assertIn("Folders finished", output)
            self.assertIn("Video files", output)
            self.assertIn("Photo files", output)
            self.assertIn("album", output)
            self.assertIn("1/1", output)
            self.assertIn("photo.jpg", output)
            self.assertIn("ZIP", output)

    def test_tracks_nested_directories_separately_and_shows_absolute_active_path(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            media_folder = root / "album"
            active_folder = media_folder / "nested" / "active"
            active_folder.mkdir(parents=True)
            video_files = [active_folder / f"clip-{index}.mp4" for index in range(1, 6)]
            image_files = [active_folder / f"photo-{index}.jpg" for index in range(1, 4)]
            for path in video_files + image_files:
                path.write_bytes(b"media")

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
                file=io.StringIO(), force_terminal=False, width=180, record=True
            )

            def convert_videos(path, progress_callback=None, **kwargs):
                for video_path in video_files:
                    progress_callback(
                        ProgressEvent(str(video_path), "video", "completed", percent=100)
                    )

            def compress_images(path, progress_callback=None):
                for image_path in image_files:
                    progress_callback(
                        ProgressEvent(str(image_path), "image", "completed", percent=100)
                    )
                progress_callback(
                    ProgressEvent(
                        str(image_files[-1]),
                        "zip",
                        "completed",
                        percent=100,
                        completed=len(image_files),
                        total=len(image_files),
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
            self.assertIn("Folders finished", output)
            self.assertIn("Folder 3/3", output)
            self.assertIn("3/3", output)
            self.assertIn("Video files", output)
            self.assertIn("Photo files", output)
            self.assertIn("5/5", output)
            self.assertIn("3/3", output)
            self.assertIn(str(image_files[-1]), output)

    def test_shows_video_and_photo_totals_for_active_folder_during_video_stage(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            media_folder = root / "album"
            media_folder.mkdir()
            video_files = [media_folder / f"clip-{index}.mp4" for index in range(10)]
            image_files = [media_folder / f"photo-{index}.jpg" for index in range(100)]
            for path in video_files + image_files:
                path.write_bytes(b"media")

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
            observations = []

            def convert_videos(path, progress_callback=None, **kwargs):
                for video_path in video_files[:5]:
                    progress_callback(
                        ProgressEvent(
                            str(video_path), "video", "completed", percent=100
                        )
                    )
                dashboard = progress_callback.__self__
                observations.append(
                    (
                        dashboard.video_progress.tasks[0].fields["count_label"],
                        dashboard.image_progress.tasks[0].fields["count_label"],
                    )
                )

            def compress_images(path, progress_callback=None):
                return 0

            with patch.dict(
                os.environ,
                {"PATH": f"{bin_directory}{os.pathsep}{os.environ['PATH']}"},
            ):
                jalan.process_file(
                    str(list_file),
                    console=Console(file=io.StringIO(), force_terminal=False),
                    video_converter=convert_videos,
                    image_compressor=compress_images,
                )

            self.assertEqual(observations, [("5/10 files", "0/100 files")])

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
                print(f"Skipped video: {video_file}")
                progress_callback(
                    ProgressEvent(str(video_file), "video", "skipped", percent=100)
                )

            def compress_images(path, progress_callback=None):
                print(f"Skipped image: {image_file}")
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
            self.assertIn("1/1 files", output)
            self.assertIn("Folders finished", output)
            self.assertIn(f"Skipped video: {video_file}", output)
            self.assertIn(f"Skipped image: {image_file}", output)

    def test_colab_uses_plain_line_progress_output(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            media_folder = root / "album"
            media_folder.mkdir()
            video_one = media_folder / "clip1.mp4"
            video_two = media_folder / "clip2.mp4"
            video_one.write_bytes(b"a" * 2048)
            video_two.write_bytes(b"b" * 2048)
            list_file = root / "list.txt"
            list_file.write_text(f"{media_folder}\n", encoding="utf-8")

            def convert_videos(path, progress_callback=None, **kwargs):
                video_one.write_bytes(b"a" * 1024)
                progress_callback(ProgressEvent(str(video_one), "video", "started", percent=0))
                progress_callback(ProgressEvent(str(video_one), "video", "completed", percent=100))
                progress_callback(ProgressEvent(str(video_two), "video", "skipped", percent=100))

            def compress_images(path, progress_callback=None):
                pass

            captured = io.StringIO()
            with patch.dict(os.environ, {"COLAB_GPU": "1"}), redirect_stdout(captured):
                jalan.process_file(
                    str(list_file),
                    video_converter=convert_videos,
                    image_compressor=compress_images,
                )

            output = captured.getvalue()
            self.assertIn("[1/1] Memproses (video: 2, gambar: 0)", output)
            self.assertIn("proses 1/2 skipped:0 done:1", output)
            self.assertIn("proses 2/2 skipped:1 done:1", output)
            self.assertIn("Selesai [1/1]", output)
            self.assertIn("Total penghematan: 4.00 KB -> 3.00 KB (hemat 25.0%)", output)
            self.assertNotIn("clip1.mp4", output)
            self.assertNotIn("╭", output)

    def test_groups_subfolders_and_loose_files_compresses_7z_and_overwrites_backup(self):
        import subprocess

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source_dir = root / "AlbumA"
            source_dir.mkdir()
            (source_dir / ".pass").write_text("rahasia123\n", encoding="utf-8")

            sub1 = source_dir / "part1"
            sub2 = source_dir / "part2"
            sub1.mkdir()
            sub2.mkdir()
            (sub1 / "a.mp4").write_bytes(b"x" * 600)
            (sub2 / "b.mp4").write_bytes(b"y" * 600)
            (source_dir / "loose.zip").write_bytes(b"z" * 300)

            backup_root = root / "drive_hasil"
            existing_dest = backup_root / "AlbumA"
            existing_dest.mkdir(parents=True)
            (existing_dest / "group 1.7z.001").write_bytes(b"old archive")

            sevenz_calls = []

            def fake_7z(cmd, cwd=None, **kwargs):
                sevenz_calls.append((cmd, cwd, kwargs.copy()))
                out_name = f"{cmd[2]}.001"
                Path(cwd, out_name).write_bytes(b"new archive")
                import shutil
                shutil.rmtree(Path(cwd, cmd[3]))
                return subprocess.CompletedProcess(cmd, 0)

            with patch.object(jalan, "run_7z", side_effect=fake_7z):
                ok = jalan.archive_and_backup_path(
                    str(source_dir),
                    backup_root=str(backup_root),
                    max_bytes=1000,
                    quiet=True,
                )

            self.assertTrue(ok)
            self.assertFalse(source_dir.exists())
            self.assertEqual(len(sevenz_calls), 2)
            self.assertEqual(
                sevenz_calls[0][0],
                [
                    "7z", "a", "group 1.7z", "group 1",
                    "-v2000m", "-mx=0", "-mhe=on", "-p", "-sdel",
                ],
            )
            self.assertEqual(sevenz_calls[0][2]["password"], "rahasia123")
            self.assertEqual((existing_dest / "group 1.7z.001").read_bytes(), b"new archive")
            self.assertTrue((existing_dest / "group 2.7z.001").is_file())

    def test_compress_groups_requires_a_password_when_pass_file_is_missing(self):
        import subprocess

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source_dir = root / "MyFolderName"
            group_dir = source_dir / "group 1"
            group_dir.mkdir(parents=True)
            (group_dir / "file.mp4").write_bytes(b"data")

            calls = []

            def fake_7z(cmd, cwd=None, **kwargs):
                calls.append(cmd)
                return subprocess.CompletedProcess(cmd, 0)

            with patch.object(jalan, "run_7z", side_effect=fake_7z):
                ok = jalan.compress_groups_with_7z(str(source_dir), ["group 1"])

            self.assertFalse(ok)
            self.assertEqual(calls, [])

    def test_shutdown_colab_runtime_calls_unassign(self):
        import sys
        import types

        unassign_called = []
        runtime_mod = types.SimpleNamespace(unassign=lambda: unassign_called.append(True))
        colab_mod = types.SimpleNamespace(runtime=runtime_mod)
        google_mod = types.SimpleNamespace(colab=colab_mod)

        with patch.dict(
            sys.modules,
            {"google": google_mod, "google.colab": colab_mod, "google.colab.runtime": runtime_mod},
        ), redirect_stdout(io.StringIO()):
            jalan.shutdown_colab_runtime()

        self.assertEqual(unassign_called, [True])

    def test_run_colab_pipeline_streams_copy_extract_convert_and_cleans_source(self):
        import shutil
        import subprocess

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source_dir = root / "colab_belum"
            work_dir = root / "colab"
            backup_root = root / "drive_hasil"
            source_dir.mkdir()
            work_dir.mkdir()
            (work_dir / ".pass").write_text("secret\n", encoding="utf-8")
            (source_dir / "pack.zip").write_bytes(b"zipbytes")

            events = []

            def fake_extract(filepath, password=None, interactive=True, quiet=False):
                events.append(("extract", os.path.basename(filepath), password))
                out_dir = Path(filepath).parent / "pack"
                out_dir.mkdir(exist_ok=True)
                (out_dir / "video.mp4").write_bytes(b"video")
                os.remove(filepath)
                return True

            def fake_video_converter(path, progress_callback=None, **kwargs):
                events.append(("convert", os.path.basename(path)))
                v = Path(path) / "video.mp4"
                progress_callback(ProgressEvent(str(v), "video", "completed", percent=100))

            def fake_image_compressor(path, progress_callback=None):
                events.append(("image", os.path.basename(path)))

            def fake_7z(cmd, cwd=None, **kwargs):
                if cmd[0] != "7z":
                    return subprocess.CompletedProcess(cmd, 0, stdout="")
                Path(cwd, f"{cmd[2]}.001").write_bytes(b"7zdata")
                shutil.rmtree(Path(cwd, cmd[3]))
                return subprocess.CompletedProcess(cmd, 0)

            with patch.object(
                jalan.img_compress, "get_supported_image_extensions", return_value=set()
            ), patch.object(jalan, "run_7z", side_effect=fake_7z), redirect_stdout(
                io.StringIO()
            ):
                ok = jalan.run_colab_pipeline(
                    str(source_dir),
                    str(work_dir),
                    backup_root=str(backup_root),
                    max_bytes=10_000,
                    backup=True,
                    cleanup_source=True,
                    shutdown=False,
                    quiet=True,
                    video_converter=fake_video_converter,
                    image_compressor=fake_image_compressor,
                    extractor=fake_extract,
                )

            self.assertTrue(ok)
            self.assertEqual(
                events,
                [
                    ("extract", "pack.zip", "secret"),
                    ("convert", "pack"),
                    ("image", "pack"),
                ],
            )
            self.assertEqual([item.name for item in source_dir.iterdir()], [".handoff"])
            self.assertTrue((backup_root / "pack" / "group 1.7z.001").is_file())

    def test_colab_live_display_renders_html_metrics_without_filenames(self):
        import sys
        import types

        rendered = []

        class FakeHandle:
            def update(self, obj):
                rendered.append(obj.data)

        class FakeHTML:
            def __init__(self, data):
                self.data = data

        def fake_display(obj, display_id=False):
            rendered.append(obj.data)
            return FakeHandle()

        ipython_mod = types.SimpleNamespace(get_ipython=lambda: object())
        display_mod = types.SimpleNamespace(HTML=FakeHTML, display=fake_display)

        with patch.dict(
            sys.modules,
            {"IPython": ipython_mod, "IPython.display": display_mod},
        ):
            dash = jalan.ColabLiveDisplay(total_units=4)
            dash.copy_done = 2
            dash.copy_bytes = 512 * 1024 * 1024
            dash.extract_done = 1
            dash.folders_discovered = 2
            dash.folders_done = 1
            dash.files_discovered = 10
            dash.videos_discovered = 4
            dash.images_discovered = 6
            dash.done = 5
            dash.skipped = 2
            dash.before_bytes = 1024 * 1024 * 1024
            dash.after_bytes = 512 * 1024 * 1024
            dash.refresh(force=True)

        self.assertTrue(dash.is_html)
        latest = rendered[-1]
        self.assertIn("2/4 item", latest)
        self.assertIn("1/4 item", latest)
        self.assertIn("7/10 file (folder 1/2)", latest)
        self.assertIn("4 video, 6 gambar", latest)
        self.assertIn("done 5 · skip 2 · fail 0", latest)
        self.assertIn("1.00 GB &rarr; 512.00 MB (50.0%)", latest)

    def test_main_disables_backup_on_non_colab_vm_and_enables_on_colab(self):
        import sys

        recorded = []

        def fake_process_file(file_path, **kwargs):
            recorded.append(kwargs.get("backup"))

        with patch.object(jalan, "_ensure_dependencies"), patch.object(
            jalan, "process_file", side_effect=fake_process_file
        ), patch.object(jalan, "getpass", return_value="test-password"):
            with patch.dict(os.environ, {}, clear=True), patch.object(
                sys, "argv", ["jalan.py"]
            ):
                jalan.main()
            with patch.dict(os.environ, {"COLAB_RELEASE_TAG": "1"}, clear=True), patch.object(
                sys, "argv", ["jalan.py"]
            ):
                jalan.main()

        self.assertEqual(recorded, [False, True])

    def test_compress_groups_and_archive_use_parent_or_colab_pass_file(self):
        import shutil
        import subprocess

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            parent_dir = root / "parent"
            album_dir = parent_dir / "AlbumB"
            group_dir = album_dir / "group 1"
            group_dir.mkdir(parents=True)
            (parent_dir / ".pass").write_text("\n  parent_secret  \n", encoding="utf-8")
            (group_dir / "video.mp4").write_bytes(b"data")

            calls = []

            def fake_7z(cmd, cwd=None, **kwargs):
                calls.append(cmd)
                if len(cmd) >= 4 and cmd[0] == "7z":
                    out_name = f"{cmd[2]}.001"
                    Path(cwd, out_name).write_bytes(b"7zdata")
                    target = Path(cwd, cmd[3])
                    if target.is_dir():
                        shutil.rmtree(target)
                return subprocess.CompletedProcess(cmd, 0)

            with patch.object(jalan, "run_7z", side_effect=fake_7z):
                ok_parent = jalan.compress_groups_with_7z(str(album_dir), ["group 1"])

            self.assertTrue(ok_parent)
            self.assertIn("-p", calls[0])

            colab_pass_file = root / "colab_dir" / ".pass"
            colab_pass_file.parent.mkdir(parents=True)
            colab_pass_file.write_text("colab_input_pass\n", encoding="utf-8")

            isolated_album = root / "isolated" / "AlbumC"
            part_dir = isolated_album / "part1"
            part_dir.mkdir(parents=True)
            (part_dir / "clip.mp4").write_bytes(b"clip")
            backup_root = root / "drive_out"

            calls.clear()
            with patch.object(
                jalan.img_compress, "get_supported_image_extensions", return_value=set()
            ), patch.object(jalan, "COLAB_PASS_FILE", str(colab_pass_file)), patch.object(
                jalan, "run_7z", side_effect=fake_7z
            ):
                ok_colab = jalan.archive_and_backup_path(
                    str(isolated_album),
                    backup_root=str(backup_root),
                    max_bytes=10_000,
                    quiet=True,
                )

            self.assertTrue(ok_colab)
            self.assertIn("-p", calls[0])
            self.assertTrue((backup_root / "AlbumC" / "group 1.7z.001").is_file())
            self.assertFalse((backup_root / "AlbumC" / ".pass").exists())

    def test_process_file_backup_uses_colab_pass_file(self):
        import shutil
        import subprocess

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            colab_pass_file = root / "colab_dir" / ".pass"
            colab_pass_file.parent.mkdir(parents=True)
            colab_pass_file.write_text("pass_dari_colab\n", encoding="utf-8")

            album_dir = root / "AlbumD"
            album_dir.mkdir()
            video_file = album_dir / "clip.mp4"
            video_file.write_bytes(b"video")

            list_file = root / "list.txt"
            list_file.write_text(f"{album_dir}\n", encoding="utf-8")
            backup_root = root / "drive_backup"

            sevenz_calls = []

            def fake_7z(cmd, cwd=None, **kwargs):
                if cmd[0] != "7z":
                    return subprocess.CompletedProcess(cmd, 0, stdout="")
                sevenz_calls.append(cmd)
                Path(cwd, f"{cmd[2]}.001").write_bytes(b"7zdata")
                shutil.rmtree(Path(cwd, cmd[3]))
                return subprocess.CompletedProcess(cmd, 0)

            def fake_video_converter(path, progress_callback=None, **kwargs):
                progress_callback(ProgressEvent(str(video_file), "video", "completed", percent=100))

            def fake_image_compressor(path, progress_callback=None):
                pass

            with patch.object(jalan, "COLAB_PASS_FILE", str(colab_pass_file)), patch.object(
                jalan, "run_7z", side_effect=fake_7z
            ), redirect_stdout(io.StringIO()):
                jalan.process_file(
                    str(list_file),
                    video_converter=fake_video_converter,
                    image_compressor=fake_image_compressor,
                    plain=True,
                    backup=True,
                    backup_root=str(backup_root),
                )

            self.assertEqual(len(sevenz_calls), 1)
            self.assertIn("-p", sevenz_calls[0])
            self.assertTrue((backup_root / "AlbumD" / "group 1.7z.001").is_file())

    def test_run_colab_pipeline_uses_pass_for_7z_excludes_pass_from_backup_and_preserves_work_pass(self):
        import shutil
        import subprocess

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source_dir = root / "colab_belum"
            work_dir = root / "colab"
            backup_root = root / "drive_hasil"
            source_dir.mkdir()
            work_dir.mkdir()
            (work_dir / ".pass").write_text("colab_secret\n", encoding="utf-8")

            pack1 = source_dir / "folder1"
            pack1.mkdir()
            (pack1 / "v1.mp4").write_bytes(b"video1")

            sevenz_cmds = []

            def fake_7z(cmd, cwd=None, **kwargs):
                if cmd[0] != "7z":
                    return subprocess.CompletedProcess(cmd, 0, stdout="")
                sevenz_cmds.append(cmd)
                Path(cwd, f"{cmd[2]}.001").write_bytes(b"7zdata")
                shutil.rmtree(Path(cwd, cmd[3]))
                return subprocess.CompletedProcess(cmd, 0)

            def fake_video_converter(path, progress_callback=None, **kwargs):
                for item in Path(path).glob("*.mp4"):
                    progress_callback(ProgressEvent(str(item), "video", "completed", percent=100))

            def fake_image_compressor(path, progress_callback=None):
                pass

            with patch.object(
                jalan.img_compress, "get_supported_image_extensions", return_value=set()
            ), patch.object(jalan, "run_7z", side_effect=fake_7z), redirect_stdout(
                io.StringIO()
            ):
                ok1 = jalan.run_colab_pipeline(
                    str(source_dir),
                    str(work_dir),
                    backup_root=str(backup_root),
                    max_bytes=10_000,
                    backup=True,
                    cleanup_source=True,
                    shutdown=False,
                    quiet=True,
                    video_converter=fake_video_converter,
                    image_compressor=fake_image_compressor,
                )

            self.assertTrue(ok1)
            self.assertEqual(len(sevenz_cmds), 1)
            self.assertIn("-p", sevenz_cmds[0])
            self.assertTrue((backup_root / "folder1" / "group 1.7z.001").is_file())
            self.assertFalse((backup_root / "folder1" / ".pass").exists())
            self.assertFalse((backup_root / ".pass").exists())
            self.assertTrue((work_dir / ".pass").is_file())

            # Run kedua pada sesi yang sama dengan beberapa subfolder dan loose file
            pack2 = source_dir / "Adventures"
            pack3 = source_dir / "worker-1"
            pack2.mkdir()
            pack3.mkdir()
            (pack2 / "v2.mp4").write_bytes(b"video2")
            (pack3 / "v3.mp4").write_bytes(b"video3")
            (source_dir / "loose.txt").write_bytes(b"note")
            sevenz_cmds.clear()

            with patch.object(
                jalan.img_compress, "get_supported_image_extensions", return_value=set()
            ), patch.object(jalan, "run_7z", side_effect=fake_7z), redirect_stdout(
                io.StringIO()
            ):
                ok2 = jalan.run_colab_pipeline(
                    str(source_dir),
                    str(work_dir),
                    backup_root=str(backup_root),
                    max_bytes=10_000,
                    backup=True,
                    cleanup_source=True,
                    shutdown=False,
                    quiet=True,
                    video_converter=fake_video_converter,
                    image_compressor=fake_image_compressor,
                )

            self.assertTrue(ok2)
            self.assertEqual(len(sevenz_cmds), 3)
            for cmd in sevenz_cmds:
                self.assertIn("-p", cmd)
            self.assertTrue((backup_root / "Adventures" / "group 1.7z.001").is_file())
            self.assertTrue((backup_root / "worker-1" / "group 1.7z.001").is_file())
            self.assertTrue((backup_root / "group 1.7z.001").is_file())
            self.assertFalse((backup_root / ".pass").exists())
            self.assertTrue((work_dir / ".pass").is_file())

    def test_pipeline_persists_encrypted_completion_and_skips_verified_source_unit(self):
        import shutil
        import subprocess

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source_dir = root / "colab_belum"
            work_dir = root / "colab_work"
            backup_root = root / "drive_hasil"
            source_dir.mkdir()
            work_dir.mkdir()
            (work_dir / ".pass").write_text("session_secret\n", encoding="utf-8")
            album = source_dir / "AlbumA"
            album.mkdir()
            (album / "clip.mp4").write_bytes(b"video-data")

            converter_calls = []
            sevenz_calls = []

            def fake_video_converter(path, progress_callback=None, **kwargs):
                converter_calls.append(Path(path).name)
                for item in Path(path).rglob("*.mp4"):
                    progress_callback(
                        ProgressEvent(str(item), "video", "completed", percent=100)
                    )

            def fake_image_compressor(path, progress_callback=None):
                return None

            def fake_7z(cmd, cwd=None, **kwargs):
                if cmd[0] != "7z":
                    return subprocess.CompletedProcess(cmd, 0, stdout="")
                sevenz_calls.append(cmd)
                Path(cwd, f"{cmd[2]}.001").write_bytes(b"encrypted-archive")
                shutil.rmtree(Path(cwd, cmd[3]))
                return subprocess.CompletedProcess(cmd, 0)

            def run_once():
                with patch.object(
                    jalan.img_compress, "get_supported_image_extensions", return_value=set()
                ), patch.object(jalan, "run_7z", side_effect=fake_7z), redirect_stdout(
                    io.StringIO()
                ):
                    return jalan.run_colab_pipeline(
                        str(source_dir),
                        str(work_dir),
                        backup_root=str(backup_root),
                        max_bytes=10_000,
                        backup=True,
                        cleanup_source=False,
                        shutdown=False,
                        quiet=True,
                        video_converter=fake_video_converter,
                        image_compressor=fake_image_compressor,
                    )

            self.assertTrue(run_once())
            record_path = source_dir / ".handoff" / "state.enc"
            self.assertTrue(record_path.is_file())
            self.assertNotIn(b"AlbumA", record_path.read_bytes())
            state = load_handoff(record_path, "session_secret")
            self.assertEqual(len(state["sources"]), 1)
            self.assertEqual(next(iter(state["sources"].values()))["status"], "uploaded")
            self.assertEqual(converter_calls, ["AlbumA"])
            self.assertIn("-p", sevenz_calls[0])

            self.assertTrue(run_once())
            self.assertEqual(converter_calls, ["AlbumA"])
            self.assertEqual(len(sevenz_calls), 1)

    def test_folder_parsial_resumes_without_reconverting_uploaded_files(self):
        import shutil
        import subprocess
        import time

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source_dir = root / "colab_belum"
            work_dir = root / "colab_work"
            backup_root = root / "drive_hasil"
            album = source_dir / "Album"
            work_dir.mkdir(parents=True)
            album.mkdir(parents=True)
            (work_dir / ".pass").write_text("resume_secret\n", encoding="utf-8")
            for folder_index in range(1, 6):
                child = album / str(folder_index)
                child.mkdir()
                count = 3 if folder_index == 5 else 1
                for file_index in range(count):
                    payload = b"xxxxx" if folder_index == 5 else b"xx"
                    (child / f"clip-{file_index}.ts").write_bytes(payload)

            run_number = [0]
            converted_by_run = {1: [], 2: []}
            first_partial_archive_visible = [False]
            sevenz_calls = [0]

            def fake_video_converter(path, progress_callback=None, **kwargs):
                converted = converted_by_run[run_number[0]]
                files = sorted(Path(path).rglob("*.ts"))
                for index, item in enumerate(files, start=1):
                    converted.append(item.relative_to(path).as_posix())
                    progress_callback(
                        ProgressEvent(str(item), "video", "completed", percent=100)
                    )
                    if run_number[0] == 1 and item.parent.name == "5" and index >= 6:
                        deadline = time.monotonic() + 5
                        partial_archive = backup_root / "Album" / "5" / "group 1.7z.001"
                        while time.monotonic() < deadline:
                            if (
                                partial_archive.is_file()
                                and all(not (album / str(n)).exists() for n in range(1, 5))
                            ):
                                first_partial_archive_visible[0] = True
                                break
                            time.sleep(0.02)
                        self.assertTrue(first_partial_archive_visible[0])
                        self.assertTrue((album / "5" / "clip-2.ts").is_file())

            def fake_image_compressor(path, progress_callback=None):
                return None

            def fake_7z(command, cwd=None, **kwargs):
                if command[0] != "7z":
                    return subprocess.CompletedProcess(command, 0, stdout="")
                sevenz_calls[0] += 1
                # Keep the first two checkpoints and fail the final remainder batch.
                if run_number[0] == 1 and sevenz_calls[0] == 3:
                    return subprocess.CompletedProcess(command, 1)
                Path(cwd, f"{command[2]}.001").write_bytes(b"encrypted archive")
                shutil.rmtree(Path(cwd, command[3]))
                return subprocess.CompletedProcess(command, 0)

            def run_once(number):
                run_number[0] = number
                with patch.object(
                    jalan.img_compress,
                    "get_supported_image_extensions",
                    return_value=set(),
                ), patch.object(jalan, "run_7z", side_effect=fake_7z), redirect_stdout(
                    io.StringIO()
                ):
                    return jalan.run_colab_pipeline(
                        str(source_dir),
                        str(work_dir),
                        backup_root=str(backup_root),
                        max_bytes=10,
                        backup=True,
                        cleanup_source=True,
                        shutdown=False,
                        quiet=True,
                        video_converter=fake_video_converter,
                        image_compressor=fake_image_compressor,
                    )

            self.assertFalse(run_once(1))
            self.assertTrue(first_partial_archive_visible[0])
            self.assertTrue((backup_root / "Album" / "group 1.7z.001").is_file())
            self.assertTrue((backup_root / "Album" / "5" / "group 1.7z.001").is_file())
            self.assertTrue((album / "5").is_dir())
            self.assertTrue(all(not (album / str(n)).exists() for n in range(1, 5)))
            state = load_handoff(source_dir / ".handoff" / "state.enc", "resume_secret")
            record = next(iter(state["sources"].values()))
            self.assertEqual(record["status"], "partial")
            self.assertIn("5", record["child_destinations"])
            self.assertEqual(
                sorted(record["files"]),
                [
                    "1/clip-0.ts",
                    "2/clip-0.ts",
                    "3/clip-0.ts",
                    "4/clip-0.ts",
                    "5/clip-0.ts",
                    "5/clip-1.ts",
                ],
            )

            sevenz_calls[0] = 0
            self.assertTrue(run_once(2))
            self.assertEqual(len(converted_by_run[1]), 7)
            self.assertEqual(converted_by_run[2], ["5/clip-2.ts"])
            self.assertTrue((backup_root / "Album" / "5" / "group 2.7z.001").is_file())
            self.assertFalse(album.exists())

    def test_folder_parsial_keeps_underfilled_child_group_in_child_destination(self):
        import shutil
        import subprocess

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source_dir = root / "colab_belum"
            work_dir = root / "colab_work"
            backup_root = root / "drive_hasil"
            source_dir.mkdir()
            work_dir.mkdir()
            album = source_dir / "Album"
            completed_video = album / "1" / "completed.ts"
            unfinished_video = album / "5" / "unfinished.ts"
            completed_video.parent.mkdir(parents=True)
            unfinished_video.parent.mkdir(parents=True)
            completed_video.write_bytes(b"three bytes")
            unfinished_video.write_bytes(b"five!")
            (work_dir / ".pass").write_text("shared secret\n", encoding="utf-8")

            def fake_video_converter(path, progress_callback=None, **kwargs):
                converted = Path(path) / "1" / "completed.ts"
                recode = converted.with_name("completed_recode.mp4")
                recode.write_bytes(b"small")
                converted.unlink()
                progress_callback(
                    ProgressEvent(str(converted), "video", "completed", percent=100)
                )
                raise RuntimeError("runtime ended while processing child 5")

            def fake_7z(command, cwd=None, **kwargs):
                if command[0] != "7z":
                    return subprocess.CompletedProcess(command, 0, stdout="")
                Path(cwd, f"{command[2]}.001").write_bytes(b"encrypted archive")
                shutil.rmtree(Path(cwd, command[3]))
                return subprocess.CompletedProcess(command, 0)

            with patch.object(
                jalan.img_compress,
                "get_supported_image_extensions",
                return_value=set(),
            ), patch.object(jalan, "run_7z", side_effect=fake_7z), redirect_stdout(
                io.StringIO()
            ):
                ok = jalan.run_colab_pipeline(
                    str(source_dir),
                    str(work_dir),
                    backup_root=str(backup_root),
                    max_bytes=10,
                    backup=True,
                    cleanup_source=True,
                    shutdown=False,
                    quiet=True,
                    video_converter=fake_video_converter,
                    image_compressor=lambda *args, **kwargs: None,
                )

            self.assertFalse(ok)
            self.assertTrue((backup_root / "Album" / "group 1.7z.001").is_file())
            self.assertTrue(
                (backup_root / "Album" / "5" / "group 1.7z.001").is_file()
            )
            self.assertFalse((source_dir / "Album" / "1").exists())
            self.assertTrue((source_dir / "Album" / "5" / "unfinished.ts").is_file())
            state = load_handoff(source_dir / ".handoff" / "state.enc", "shared secret")
            record = next(iter(state["sources"].values()))
            self.assertIn("5", record["child_destinations"])

    def test_keyboard_interrupt_flushes_completed_results_without_marking_unit_complete(self):
        import shutil
        import subprocess

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source_dir = root / "colab_belum"
            work_dir = root / "colab_work"
            backup_root = root / "drive_hasil"
            album = source_dir / "Album" / "1"
            album.mkdir(parents=True)
            work_dir.mkdir()
            (work_dir / ".pass").write_text("interrupt_secret\n", encoding="utf-8")
            for index in range(3):
                (album / f"clip-{index}.ts").write_bytes(b"video")

            def fake_video_converter(path, progress_callback=None, **kwargs):
                first_file = sorted(Path(path).rglob("*.ts"))[0]
                progress_callback(
                    ProgressEvent(str(first_file), "video", "completed", percent=100)
                )
                raise KeyboardInterrupt

            def fake_7z(command, cwd=None, **kwargs):
                if command[0] != "7z":
                    return subprocess.CompletedProcess(command, 0, stdout="")
                Path(cwd, f"{command[2]}.001").write_bytes(b"encrypted archive")
                shutil.rmtree(Path(cwd, command[3]))
                return subprocess.CompletedProcess(command, 0)

            with patch.object(
                jalan.img_compress, "get_supported_image_extensions", return_value=set()
            ), patch.object(jalan, "run_7z", side_effect=fake_7z), redirect_stdout(
                io.StringIO()
            ):
                ok = jalan.run_colab_pipeline(
                    str(source_dir),
                    str(work_dir),
                    backup_root=str(backup_root),
                    max_bytes=1000,
                    backup=True,
                    cleanup_source=True,
                    shutdown=False,
                    quiet=True,
                    video_converter=fake_video_converter,
                    image_compressor=lambda *args, **kwargs: self.fail(
                        "image processing should stop after interrupt"
                    ),
                )

            self.assertFalse(ok)
            state = load_handoff(source_dir / ".handoff" / "state.enc", "interrupt_secret")
            record = next(iter(state["sources"].values()))
            self.assertEqual(record["status"], "partial")
            self.assertEqual(len(record["files"]), 3)
            self.assertTrue((source_dir / "Album").is_dir())
            self.assertTrue((source_dir / "Album" / "1").is_dir())
            self.assertTrue(record["files"]["1/clip-0.ts"]["resume_skip"])
            self.assertFalse(record["files"]["1/clip-1.ts"]["resume_skip"])
            self.assertFalse(record["files"]["1/clip-2.ts"]["resume_skip"])
            self.assertTrue(
                (backup_root / "Album" / "1" / "group 1.7z.001").is_file()
            )

    def test_converter_exception_keeps_unfinished_item_for_the_next_run(self):
        import shutil
        import subprocess

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source_dir = root / "colab_belum"
            work_dir = root / "colab_work"
            backup_root = root / "drive_hasil"
            source_file = source_dir / "Album" / "1" / "unfinished.ts"
            source_file.parent.mkdir(parents=True)
            source_file.write_bytes(b"video")
            work_dir.mkdir()
            (work_dir / ".pass").write_text("retry_secret\n", encoding="utf-8")

            def fake_7z(command, cwd=None, **kwargs):
                if command[0] != "7z":
                    return subprocess.CompletedProcess(command, 0, stdout="")
                Path(cwd, f"{command[2]}.001").write_bytes(b"encrypted archive")
                shutil.rmtree(Path(cwd, command[3]))
                return subprocess.CompletedProcess(command, 0)

            def fail_video_conversion(*args, **kwargs):
                raise RuntimeError("converter stopped early")

            with patch.object(
                jalan.img_compress, "get_supported_image_extensions", return_value=set()
            ), patch.object(jalan, "run_7z", side_effect=fake_7z), redirect_stdout(
                io.StringIO()
            ):
                ok = jalan.run_colab_pipeline(
                    str(source_dir),
                    str(work_dir),
                    backup_root=str(backup_root),
                    max_bytes=1000,
                    backup=True,
                    cleanup_source=True,
                    shutdown=False,
                    quiet=True,
                    video_converter=fail_video_conversion,
                    image_compressor=lambda *args, **kwargs: None,
                )

            self.assertFalse(ok)
            self.assertTrue(source_file.is_file())
            state = load_handoff(source_dir / ".handoff" / "state.enc", "retry_secret")
            record = next(iter(state["sources"].values()))
            self.assertEqual(record["status"], "partial")
            self.assertFalse(record["files"]["1/unfinished.ts"]["resume_skip"])

    def test_wrong_catatan_handoff_password_stops_before_copy_or_source_cleanup(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source_dir = root / "colab_belum"
            work_dir = root / "colab_work"
            source_dir.mkdir()
            source_file = source_dir / "AlbumA" / "clip.mp4"
            source_file.parent.mkdir()
            source_file.write_bytes(b"video-data")
            save_handoff(
                source_dir / ".handoff" / "state.enc",
                "right password",
                {"version": 1, "sources": {}},
            )
            converter_calls = []

            ok = jalan.run_colab_pipeline(
                str(source_dir),
                str(work_dir),
                backup_root=str(root / "drive_hasil"),
                backup=True,
                cleanup_source=True,
                shutdown=False,
                quiet=True,
                password="wrong password",
                video_converter=lambda *args, **kwargs: converter_calls.append(True),
                image_compressor=lambda *args, **kwargs: None,
            )

            self.assertFalse(ok)
            self.assertTrue(source_file.is_file())
            self.assertFalse(work_dir.exists())
            self.assertEqual(converter_calls, [])

    def test_pipeline_does_not_derive_a_password_from_source_name(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source_dir = root / "not_a_password"
            source_dir.mkdir()
            (source_dir / "clip.mp4").write_bytes(b"video-data")
            work_dir = root / "colab_work"

            ok = jalan.run_colab_pipeline(
                str(source_dir),
                str(work_dir),
                backup_root=str(root / "drive_hasil"),
                backup=True,
                cleanup_source=True,
                shutdown=False,
                quiet=True,
            )

            self.assertFalse(ok)
            self.assertTrue((source_dir / "clip.mp4").is_file())
            self.assertFalse(work_dir.exists())

    def test_session_password_environment_is_read_without_a_password_file(self):
        with patch.dict(os.environ, {"HASILCONVERT_PASSWORD": "  session secret  "}):
            self.assertEqual(
                jalan._read_path_password("/missing/source"), "session secret"
            )

    def test_colab_live_display_writes_progress_log(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            log_path = Path(temporary_directory) / ".progress.log"
            dash = jalan.ColabLiveDisplay(total_units=3, log_path=str(log_path))
            dash.phase = "Copy, Extract & Convert"
            dash.copy_done = 2
            dash.files_discovered = 10
            dash.done = 4
            dash.active_folder_info = "Adventures (2 folder, 10 file, 500.00 MB)"
            dash.refresh(force=True)

            self.assertTrue(log_path.is_file())
            content = log_path.read_text(encoding="utf-8")
            self.assertIn("Copy, Extract & Convert", content)
            self.assertIn("Copy 2/3", content)
            self.assertIn("Media 4/10", content)
            self.assertIn("Aktif: Adventures (2 folder, 10 file, 500.00 MB)", content)

    def test_run_colab_pipeline_streams_upload_per_subfolder_while_next_converts(self):
        import shutil
        import subprocess
        import threading

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source_dir = root / "colab_belum"
            work_dir = root / "colab_belum_work"
            backup_root = root / "drive_colab"
            source_dir.mkdir()
            work_dir.mkdir()
            (work_dir / ".pass").write_text("stream_pass\n", encoding="utf-8")

            first = source_dir / "Adventures"
            second = source_dir / "worker-1"
            first.mkdir()
            second.mkdir()
            (first / "a.mp4").write_bytes(b"video_a")
            (second / "b.mp4").write_bytes(b"video_b")

            first_uploaded_during_second_convert = threading.Event()
            first_7z_done = threading.Event()

            def fake_7z(cmd, cwd=None, **kwargs):
                if cmd[0] != "7z":
                    return subprocess.CompletedProcess(cmd, 0, stdout="")
                Path(cwd, f"{cmd[2]}.001").write_bytes(b"7zdata")
                shutil.rmtree(Path(cwd, cmd[3]))
                if not first_7z_done.is_set():
                    first_7z_done.set()
                return subprocess.CompletedProcess(cmd, 0)

            def fake_video_converter(path, progress_callback=None, **kwargs):
                folder_name = Path(path).name
                if folder_name == "worker-1":
                    # Tunggu folder pertama selesai di-7z & upload selagi folder kedua sedang convert
                    if first_7z_done.wait(timeout=5.0):
                        for _ in range(50):
                            if (backup_root / "Adventures" / "group 1.7z.001").is_file() and not first.exists():
                                first_uploaded_during_second_convert.set()
                                break
                            import time
                            time.sleep(0.02)
                for item in Path(path).glob("*.mp4"):
                    progress_callback(ProgressEvent(str(item), "video", "completed", percent=100))

            def fake_image_compressor(path, progress_callback=None):
                pass

            with patch.object(
                jalan.img_compress, "get_supported_image_extensions", return_value=set()
            ), patch.object(jalan, "run_7z", side_effect=fake_7z), redirect_stdout(
                io.StringIO()
            ):
                ok = jalan.run_colab_pipeline(
                    str(source_dir),
                    str(work_dir),
                    backup_root=str(backup_root),
                    max_bytes=10_000,
                    backup=True,
                    cleanup_source=True,
                    shutdown=False,
                    quiet=True,
                    video_converter=fake_video_converter,
                    image_compressor=fake_image_compressor,
                )

            self.assertTrue(ok)
            self.assertTrue(first_uploaded_during_second_convert.is_set())
            self.assertTrue((backup_root / "Adventures" / "group 1.7z.001").is_file())
            self.assertTrue((backup_root / "worker-1" / "group 1.7z.001").is_file())
            self.assertEqual([item.name for item in source_dir.iterdir()], [".handoff"])
            log_content = (work_dir / ".progress.log").read_text(encoding="utf-8")
            self.assertIn("[convert] Adventures (0 folder, 1 file, 7 B): mulai", log_content)
            self.assertIn("[convert] Adventures: selesai (7 B -> 7 B)", log_content)
            self.assertIn("[upload] Adventures: mulai grouping, 7z & upload (7 B)", log_content)

    def test_run_colab_pipeline_logs_detailed_subfolder_and_inner_folder_progress(self):
        import shutil
        import subprocess

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source_dir = root / "colab_belum"
            work_dir = root / "colab_belum_work"
            backup_root = root / "drive_colab"
            source_dir.mkdir()
            work_dir.mkdir()
            (work_dir / ".pass").write_text("pass123\n", encoding="utf-8")

            sub_a = source_dir / "sub_folder_a"
            f1 = sub_a / "part1"
            f2 = sub_a / "part2"
            f1.mkdir(parents=True)
            f2.mkdir(parents=True)
            (f1 / "v1.mp4").write_bytes(b"a" * 100)
            (f2 / "v2.mp4").write_bytes(b"b" * 200)

            def fake_7z(cmd, cwd=None, **kwargs):
                if cmd[0] != "7z":
                    return subprocess.CompletedProcess(cmd, 0, stdout="")
                Path(cwd, f"{cmd[2]}.001").write_bytes(b"7zdata")
                shutil.rmtree(Path(cwd, cmd[3]))
                return subprocess.CompletedProcess(cmd, 0)

            def fake_video_converter(path, progress_callback=None, **kwargs):
                for item in sorted(Path(path).rglob("*.mp4")):
                    progress_callback(ProgressEvent(str(item), "video", "started", percent=0))
                    item.write_bytes(b"x" * (len(item.read_bytes()) // 2))
                    progress_callback(ProgressEvent(str(item), "video", "completed", percent=100))

            def fake_image_compressor(path, progress_callback=None):
                pass

            with patch.object(
                jalan.img_compress, "get_supported_image_extensions", return_value=set()
            ), patch.object(jalan, "run_7z", side_effect=fake_7z), redirect_stdout(
                io.StringIO()
            ):
                ok = jalan.run_colab_pipeline(
                    str(source_dir),
                    str(work_dir),
                    backup_root=str(backup_root),
                    max_bytes=10_000,
                    backup=True,
                    cleanup_source=True,
                    shutdown=False,
                    quiet=True,
                    video_converter=fake_video_converter,
                    image_compressor=fake_image_compressor,
                )

            self.assertTrue(ok)
            log_content = (work_dir / ".progress.log").read_text(encoding="utf-8")
            self.assertIn("sub_folder_a", log_content)
            self.assertIn("folder: 1/2", log_content)
            self.assertIn("files_total: 1/2", log_content)
            self.assertIn("size_total: 300 B ->", log_content)
            self.assertIn("folder 1/2", log_content)
            self.assertIn("files: 1/1", log_content)
            self.assertIn("size: 100 B -> 50 B (hemat 50.0%)", log_content)
            self.assertIn("Total penghematan: 300 B -> 150 B (hemat 50.0%)", log_content)

    def test_group_source_entries_expands_subfolder_archives_into_per_archive_units(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            worker = root / "worker1-261215"
            worker.mkdir()
            (worker / "149.7z.001").write_bytes(b"a")
            (worker / "151.7z.001").write_bytes(b"b")
            (worker / "156.7z.001").write_bytes(b"c1")
            (worker / "156.7z.002").write_bytes(b"c2")

            plain = root / "Adventures"
            plain.mkdir()
            (plain / "clip.mp4").write_bytes(b"v")

            units = jalan._group_source_entries(str(root))
            self.assertEqual(
                units,
                [
                    ("dir", ["Adventures"]),
                    ("archive", ["worker1-261215/149.7z.001"]),
                    ("archive", ["worker1-261215/151.7z.001"]),
                    ("archive", ["worker1-261215/156.7z.001", "worker1-261215/156.7z.002"]),
                ],
            )

    def test_pipeline_streams_archives_inside_subfolder_with_rolling_grouping_and_final_summary(self):
        import shutil
        import subprocess
        import threading

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source_dir = root / "colab_belum"
            work_dir = root / "colab_belum_work"
            backup_root = root / "drive_colab"
            worker_src = source_dir / "worker1-261215"
            worker_src.mkdir(parents=True)
            work_dir.mkdir()
            (work_dir / ".pass").write_text("stream_secret\n", encoding="utf-8")

            (worker_src / "149.7z.001").write_bytes(b"a" * 10)
            (worker_src / "151.7z.001").write_bytes(b"b" * 10)
            (worker_src / "156.7z.001").write_bytes(b"c" * 10)
            (worker_src / "156.7z.002").write_bytes(b"d" * 10)

            first_group_uploaded_before_last_convert = threading.Event()
            first_group_7z_done = threading.Event()
            extracted_names = []

            def fake_extract(filepath, password=None, interactive=True, quiet=False):
                name = os.path.basename(filepath)
                extracted_names.append(name)
                base_name = jalan.extract.get_extract_folder_name(name)
                out_dir = Path(filepath).parent / base_name
                out_dir.mkdir(exist_ok=True)
                (out_dir / f"{base_name}.mp4").write_bytes(b"v" * 200)
                for part in jalan.extract.get_multipart_group(filepath):
                    if os.path.exists(part):
                        os.remove(part)
                return True

            def fake_7z(cmd, cwd=None, **kwargs):
                if cmd[0] != "7z":
                    return subprocess.CompletedProcess(cmd, 0, stdout="")
                Path(cwd, f"{cmd[2]}.001").write_bytes(b"7zdata")
                shutil.rmtree(Path(cwd, cmd[3]))
                first_group_7z_done.set()
                return subprocess.CompletedProcess(cmd, 0)

            def fake_video_converter(path, progress_callback=None, **kwargs):
                if Path(path).name == "156":
                    if first_group_7z_done.wait(timeout=5.0):
                        for _ in range(50):
                            if (
                                backup_root / "worker1-261215" / "group 1.7z.001"
                            ).is_file():
                                first_group_uploaded_before_last_convert.set()
                                break
                            import time
                            time.sleep(0.02)
                for item in sorted(Path(path).glob("*.mp4")):
                    progress_callback(ProgressEvent(str(item), "video", "started", percent=0))
                    item.write_bytes(b"x" * 100)
                    progress_callback(ProgressEvent(str(item), "video", "completed", percent=100))

            def fake_image_compressor(path, progress_callback=None):
                pass

            with patch.object(
                jalan.img_compress, "get_supported_image_extensions", return_value=set()
            ), patch.object(jalan, "run_7z", side_effect=fake_7z), redirect_stdout(
                io.StringIO()
            ):
                ok = jalan.run_colab_pipeline(
                    str(source_dir),
                    str(work_dir),
                    backup_root=str(backup_root),
                    max_bytes=200,
                    backup=True,
                    cleanup_source=True,
                    shutdown=False,
                    quiet=True,
                    video_converter=fake_video_converter,
                    image_compressor=fake_image_compressor,
                    extractor=fake_extract,
                )

            self.assertTrue(ok)
            self.assertEqual(extracted_names, ["149.7z.001", "151.7z.001", "156.7z.001"])
            self.assertTrue(first_group_uploaded_before_last_convert.is_set())
            self.assertTrue((backup_root / "worker1-261215" / "group 1.7z.001").is_file())
            self.assertTrue((backup_root / "worker1-261215" / "group 2.7z.001").is_file())
            self.assertFalse(worker_src.exists())

            log_content = (work_dir / ".progress.log").read_text(encoding="utf-8")
            self.assertIn("Pipeline dimulai: 3 item dari sumber.", log_content)
            self.assertIn("Ringkasan akhir:", log_content)
            self.assertIn("- Copy Drive   : 3/3 item", log_content)
            self.assertIn("- Extract      : 3/3 item", log_content)
            self.assertIn("- Convert      : 3/3 file (done:3 skip:0 fail:0)", log_content)
            self.assertIn("- Grouping 7z  : 2 grup", log_content)
            self.assertIn("- Upload Drive : 2 grup (2 file arsip)", log_content)
            self.assertIn("- Penghematan  : 600 B -> 300 B (hemat 50.0%)", log_content)

    def test_has_missing_multipart_gap_detects_missing_or_gapped_parts(self):
        self.assertFalse(jalan._has_missing_multipart_gap(["156.7z.001", "156.7z.002"]))
        self.assertTrue(jalan._has_missing_multipart_gap(["156.7z.001", "156.7z.003"]))
        self.assertTrue(jalan._has_missing_multipart_gap(["156.7z.002"]))
        self.assertFalse(jalan._has_missing_multipart_gap(["a.zip.001", "a.zip.002"]))
        self.assertTrue(jalan._has_missing_multipart_gap(["a.zip.001", "a.zip.003"]))
        self.assertFalse(jalan._has_missing_multipart_gap(["vid.part1.rar", "vid.part2.rar"]))
        self.assertTrue(jalan._has_missing_multipart_gap(["vid.part1.rar", "vid.part3.rar"]))
        self.assertTrue(jalan._has_missing_multipart_gap(["pack.z01"]))
        self.assertFalse(jalan._has_missing_multipart_gap(["pack.zip", "pack.z01"]))
        self.assertTrue(jalan._has_missing_multipart_gap(["old.r00"]))
        self.assertFalse(jalan._has_missing_multipart_gap(["old.rar", "old.r00"]))

    def test_pipeline_defers_and_retries_multipart_archive_when_missing_part_arrives_later(self):
        import shutil
        import subprocess

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source_dir = root / "colab_belum"
            work_dir = root / "colab_belum_work"
            backup_root = root / "drive_colab"
            worker_src = source_dir / "worker1-261215"
            worker_src.mkdir(parents=True)
            work_dir.mkdir()
            (work_dir / ".pass").write_text("retry_secret\n", encoding="utf-8")

            (worker_src / "149.7z.001").write_bytes(b"a" * 10)
            (worker_src / "156.7z.001").write_bytes(b"c1" * 10)

            attempts = []

            def fake_extract(filepath, password=None, interactive=True, quiet=False):
                name = os.path.basename(filepath)
                base_name = jalan.extract.get_extract_folder_name(name)
                parts_present = sorted(
                    os.path.basename(p) for p in jalan.extract.get_multipart_group(filepath)
                )
                attempts.append((name, parts_present))
                if base_name == "156" and "156.7z.002" not in parts_present:
                    # Simulasikan part 002 baru muncul di Drive setelah attempt pertama gagal
                    (worker_src / "156.7z.002").write_bytes(b"c2" * 10)
                    return False

                out_dir = Path(filepath).parent / base_name
                out_dir.mkdir(exist_ok=True)
                (out_dir / f"{base_name}.mp4").write_bytes(b"v" * 200)
                for part in jalan.extract.get_multipart_group(filepath):
                    if os.path.exists(part):
                        os.remove(part)
                return True

            def fake_7z(cmd, cwd=None, **kwargs):
                if cmd[0] != "7z":
                    return subprocess.CompletedProcess(cmd, 0, stdout="")
                Path(cwd, f"{cmd[2]}.001").write_bytes(b"7zdata")
                shutil.rmtree(Path(cwd, cmd[3]))
                return subprocess.CompletedProcess(cmd, 0)

            def fake_video_converter(path, progress_callback=None, **kwargs):
                for item in sorted(Path(path).glob("*.mp4")):
                    progress_callback(ProgressEvent(str(item), "video", "started", percent=0))
                    item.write_bytes(b"x" * 100)
                    progress_callback(ProgressEvent(str(item), "video", "completed", percent=100))

            def fake_image_compressor(path, progress_callback=None):
                pass

            with patch.object(
                jalan.img_compress, "get_supported_image_extensions", return_value=set()
            ), patch.object(jalan, "run_7z", side_effect=fake_7z), redirect_stdout(
                io.StringIO()
            ):
                ok = jalan.run_colab_pipeline(
                    str(source_dir),
                    str(work_dir),
                    backup_root=str(backup_root),
                    max_bytes=10_000,
                    backup=True,
                    cleanup_source=True,
                    shutdown=False,
                    quiet=True,
                    video_converter=fake_video_converter,
                    image_compressor=fake_image_compressor,
                    extractor=fake_extract,
                )

            self.assertTrue(ok)
            self.assertEqual(
                attempts,
                [
                    ("149.7z.001", ["149.7z.001"]),
                    ("156.7z.001", ["156.7z.001"]),
                    ("156.7z.001", ["156.7z.001", "156.7z.002"]),
                ],
            )
            self.assertTrue((backup_root / "worker1-261215" / "group 1.7z.001").is_file())
            self.assertFalse(worker_src.exists())

            log_content = (work_dir / ".progress.log").read_text(encoding="utf-8")
            self.assertIn("ditunda, menunggu part lengkap (156)", log_content)
            self.assertIn("[extract] retry 156: selesai (2 part)", log_content)
            self.assertIn("- Extract      : 2/2 item", log_content)

    def test_pipeline_skips_permanently_incomplete_multipart_archive_and_preserves_source(self):
        import shutil
        import subprocess

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source_dir = root / "colab_belum"
            work_dir = root / "colab_belum_work"
            backup_root = root / "drive_colab"
            worker_src = source_dir / "worker1-261215"
            worker_src.mkdir(parents=True)
            work_dir.mkdir()
            (work_dir / ".pass").write_text("gap_secret\n", encoding="utf-8")

            (worker_src / "149.7z.001").write_bytes(b"a" * 10)
            (worker_src / "158.7z.001").write_bytes(b"g1" * 10)
            (worker_src / "158.7z.003").write_bytes(b"g3" * 10)

            extracted_names = []

            def fake_extract(filepath, password=None, interactive=True, quiet=False):
                name = os.path.basename(filepath)
                extracted_names.append(name)
                base_name = jalan.extract.get_extract_folder_name(name)
                out_dir = Path(filepath).parent / base_name
                out_dir.mkdir(exist_ok=True)
                (out_dir / f"{base_name}.mp4").write_bytes(b"v" * 200)
                for part in jalan.extract.get_multipart_group(filepath):
                    if os.path.exists(part):
                        os.remove(part)
                return True

            def fake_7z(cmd, cwd=None, **kwargs):
                if cmd[0] != "7z":
                    return subprocess.CompletedProcess(cmd, 0, stdout="")
                Path(cwd, f"{cmd[2]}.001").write_bytes(b"7zdata")
                shutil.rmtree(Path(cwd, cmd[3]))
                return subprocess.CompletedProcess(cmd, 0)

            def fake_video_converter(path, progress_callback=None, **kwargs):
                for item in sorted(Path(path).glob("*.mp4")):
                    progress_callback(ProgressEvent(str(item), "video", "started", percent=0))
                    item.write_bytes(b"x" * 100)
                    progress_callback(ProgressEvent(str(item), "video", "completed", percent=100))

            def fake_image_compressor(path, progress_callback=None):
                pass

            with patch.object(
                jalan.img_compress, "get_supported_image_extensions", return_value=set()
            ), patch.object(jalan, "run_7z", side_effect=fake_7z), redirect_stdout(
                io.StringIO()
            ):
                ok = jalan.run_colab_pipeline(
                    str(source_dir),
                    str(work_dir),
                    backup_root=str(backup_root),
                    max_bytes=10_000,
                    backup=True,
                    cleanup_source=True,
                    shutdown=False,
                    quiet=True,
                    video_converter=fake_video_converter,
                    image_compressor=fake_image_compressor,
                    extractor=fake_extract,
                )

            self.assertTrue(ok)
            self.assertEqual(extracted_names, ["149.7z.001"])
            self.assertTrue((backup_root / "worker1-261215" / "group 1.7z.001").is_file())
            self.assertFalse((worker_src / "149.7z.001").exists())
            self.assertTrue((worker_src / "158.7z.001").is_file())
            self.assertTrue((worker_src / "158.7z.003").is_file())

            log_content = (work_dir / ".progress.log").read_text(encoding="utf-8")
            self.assertIn("ditunda, menunggu part lengkap (158)", log_content)
            self.assertIn("[extract] retry 158: gagal / part belum lengkap (dilewati)", log_content)

    def test_pipeline_converts_non_archive_immediately_after_copy_without_waiting_for_extract(self):
        import shutil
        import subprocess
        import threading

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source_dir = root / "colab_belum"
            work_dir = root / "colab_belum_work"
            backup_root = root / "drive_colab"
            source_dir.mkdir()
            work_dir.mkdir()
            (work_dir / ".pass").write_text("bypass_secret\n", encoding="utf-8")

            # Arsip pertama yang akan memblokir worker extract
            (source_dir / "a_slow.zip").write_bytes(b"zipbytes")
            # File non-arsip dan folder non-arsip yang seharusnya langsung convert tanpa tunggu extract
            (source_dir / "b_loose.mp4").write_bytes(b"v" * 200)
            plain_dir = source_dir / "c_plain_folder"
            plain_dir.mkdir()
            (plain_dir / "clip.mp4").write_bytes(b"v" * 200)

            non_archive_converted = threading.Event()
            converted_names = []
            converted_lock = threading.Lock()

            def fake_extract(filepath, password=None, interactive=True, quiet=False):
                # Tahan ekstraksi arsip sampai file & folder non-arsip selesai diconvert
                non_archive_converted.wait(timeout=2.0)
                out_dir = Path(filepath).parent / "a_slow"
                out_dir.mkdir(exist_ok=True)
                (out_dir / "from_zip.mp4").write_bytes(b"v" * 200)
                os.remove(filepath)
                return True

            def fake_video_converter(path, progress_callback=None, **kwargs):
                p = Path(path)
                targets = [p] if p.is_file() else sorted(p.glob("*.mp4"))
                for item in targets:
                    progress_callback(ProgressEvent(str(item), "video", "started", percent=0))
                    item.write_bytes(b"x" * 100)
                    progress_callback(ProgressEvent(str(item), "video", "completed", percent=100))
                    with converted_lock:
                        converted_names.append(item.name)
                        if {"b_loose.mp4", "clip.mp4"}.issubset(set(converted_names)):
                            non_archive_converted.set()

            def fake_image_compressor(path, progress_callback=None):
                pass

            def fake_7z(cmd, cwd=None, **kwargs):
                if cmd[0] != "7z":
                    return subprocess.CompletedProcess(cmd, 0, stdout="")
                Path(cwd, f"{cmd[2]}.001").write_bytes(b"7zdata")
                shutil.rmtree(Path(cwd, cmd[3]))
                return subprocess.CompletedProcess(cmd, 0)

            def fake_convert_single_video(path, progress_callback=None, **kwargs):
                item = Path(path)
                progress_callback(ProgressEvent(str(item), "video", "started", percent=0))
                item.write_bytes(b"x" * 100)
                progress_callback(ProgressEvent(str(item), "video", "completed", percent=100))
                with converted_lock:
                    converted_names.append(item.name)
                    if {"b_loose.mp4", "clip.mp4"}.issubset(set(converted_names)):
                        non_archive_converted.set()

            with patch.object(
                jalan.img_compress, "get_supported_image_extensions", return_value=set()
            ), patch.object(
                jalan.convert, "convert_ts_to_mp4", side_effect=fake_convert_single_video
            ), patch.object(jalan, "run_7z", side_effect=fake_7z), redirect_stdout(
                io.StringIO()
            ):
                ok = jalan.run_colab_pipeline(
                    str(source_dir),
                    str(work_dir),
                    backup_root=str(backup_root),
                    max_bytes=10_000,
                    backup=True,
                    cleanup_source=True,
                    shutdown=False,
                    quiet=True,
                    video_converter=fake_video_converter,
                    image_compressor=fake_image_compressor,
                    extractor=fake_extract,
                )

            self.assertTrue(ok)
            self.assertTrue(
                non_archive_converted.is_set(),
                "File dan folder non-arsip harus langsung diconvert tanpa menunggu ekstraksi arsip lain.",
            )
            # b_loose.mp4 dan clip.mp4 harus sudah selesai convert sebelum from_zip.mp4
            self.assertIn("from_zip.mp4", converted_names)
            self.assertLess(
                converted_names.index("b_loose.mp4"),
                converted_names.index("from_zip.mp4"),
            )
            self.assertLess(
                converted_names.index("clip.mp4"),
                converted_names.index("from_zip.mp4"),
            )

    def test_is_non_owner_drive_source_detects_shortcut_and_shared_paths(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            normal_dir = root / "MyDrive" / "colab_belum"
            normal_dir.mkdir(parents=True)

            target_dir = root / ".shortcut-targets-by-id" / "abc123" / "colab_belum"
            target_dir.mkdir(parents=True)
            shortcut_dir = root / "MyDrive" / "colab_belum_shared"
            os.symlink(target_dir, shortcut_dir)

            self.assertFalse(jalan._is_non_owner_drive_source(str(normal_dir)))
            self.assertTrue(jalan._is_non_owner_drive_source(str(shortcut_dir)))
            self.assertTrue(jalan._is_non_owner_drive_source(str(target_dir)))

    def test_pipeline_moves_finished_source_to_selesai_when_not_drive_owner(self):
        import shutil
        import subprocess

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            shortcut_target = root / ".shortcut-targets-by-id" / "owner123" / "colab_belum"
            shortcut_target.mkdir(parents=True)
            source_dir = root / "MyDrive" / "colab_belum"
            source_dir.parent.mkdir(parents=True)
            os.symlink(shortcut_target, source_dir)

            work_dir = root / "colab_belum_work"
            backup_root = root / "drive_colab"
            work_dir.mkdir()
            (work_dir / ".pass").write_text("shared_secret\n", encoding="utf-8")

            worker_src = source_dir / "worker1-261215"
            worker_src.mkdir()
            (worker_src / "149.7z.001").write_bytes(b"a" * 10)

            def fake_extract(filepath, password=None, interactive=True, quiet=False):
                base_name = jalan.extract.get_extract_folder_name(os.path.basename(filepath))
                out_dir = Path(filepath).parent / base_name
                out_dir.mkdir(exist_ok=True)
                (out_dir / f"{base_name}.mp4").write_bytes(b"v" * 200)
                os.remove(filepath)
                return True

            def fake_video_converter(path, progress_callback=None, **kwargs):
                for item in sorted(Path(path).glob("*.mp4")):
                    progress_callback(ProgressEvent(str(item), "video", "started", percent=0))
                    item.write_bytes(b"x" * 100)
                    progress_callback(ProgressEvent(str(item), "video", "completed", percent=100))

            def fake_image_compressor(path, progress_callback=None):
                pass

            def fake_7z(cmd, cwd=None, **kwargs):
                if cmd[0] != "7z":
                    return subprocess.CompletedProcess(cmd, 0, stdout="")
                Path(cwd, f"{cmd[2]}.001").write_bytes(b"7zdata")
                shutil.rmtree(Path(cwd, cmd[3]))
                return subprocess.CompletedProcess(cmd, 0)

            with patch.object(
                jalan.img_compress, "get_supported_image_extensions", return_value=set()
            ), patch.object(jalan, "run_7z", side_effect=fake_7z), redirect_stdout(
                io.StringIO()
            ):
                ok = jalan.run_colab_pipeline(
                    str(source_dir),
                    str(work_dir),
                    backup_root=str(backup_root),
                    max_bytes=10_000,
                    backup=True,
                    cleanup_source=True,
                    shutdown=False,
                    quiet=True,
                    video_converter=fake_video_converter,
                    image_compressor=fake_image_compressor,
                    extractor=fake_extract,
                )

            self.assertTrue(ok)
            self.assertFalse((worker_src / "149.7z.001").exists())
            self.assertTrue((source_dir / ".selesai" / "worker1-261215" / "149.7z.001").is_file())

    def test_pipeline_archives_images_into_unencrypted_images_zip_alongside_videos(self):
        import shutil
        import subprocess
        import zipfile

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source_dir = root / "colab_belum"
            work_dir = root / "colab_belum_work"
            backup_root = root / "drive_colab"
            album_src = source_dir / "AlbumCampur"
            album_src.mkdir(parents=True)
            work_dir.mkdir()
            (work_dir / ".pass").write_text("img_zip_secret\n", encoding="utf-8")

            (album_src / "clip.mp4").write_bytes(b"v" * 200)
            (album_src / "photo1.jpg").write_bytes(b"img1" * 50)
            (album_src / "photo2.jpg").write_bytes(b"img2" * 50)

            archived_files = []
            zip_contents = {}

            def fake_video_converter(path, progress_callback=None, **kwargs):
                for item in sorted(Path(path).glob("*.mp4")):
                    progress_callback(ProgressEvent(str(item), "video", "started", percent=0))
                    item.write_bytes(b"x" * 100)
                    progress_callback(ProgressEvent(str(item), "video", "completed", percent=100))

            def fake_process_image(image_path, mogrify_cmd, identify_cmd, progress_callback=None):
                p = Path(image_path)
                out_path = p.with_name(f"{p.stem}_recode{p.suffix}")
                progress_callback(ProgressEvent(str(p), "image", "started", percent=0))
                out_path.write_bytes(b"compressed")
                p.unlink()
                progress_callback(ProgressEvent(str(p), "image", "completed", percent=100))
                return True

            def fake_7z(cmd, cwd=None, **kwargs):
                if cmd[0] != "7z":
                    return subprocess.CompletedProcess(cmd, 0, stdout="")
                group_dir = Path(cwd, cmd[3])
                for file_path in sorted(group_dir.rglob("*")):
                    if file_path.is_file():
                        rel = file_path.relative_to(group_dir).as_posix()
                        archived_files.append(rel)
                        if file_path.name == "images.zip":
                            with zipfile.ZipFile(file_path, "r") as zf:
                                zip_contents[rel] = sorted(zf.namelist())
                Path(cwd, f"{cmd[2]}.001").write_bytes(b"7zdata")
                shutil.rmtree(group_dir)
                return subprocess.CompletedProcess(cmd, 0)

            with patch.object(
                jalan.img_compress, "find_mogrify_command", return_value=["mogrify"]
            ), patch.object(
                jalan.img_compress, "find_identify_command", return_value=["identify"]
            ), patch.object(
                jalan.img_compress, "get_supported_image_extensions", return_value={".jpg"}
            ), patch.object(
                jalan.img_compress, "process_image", side_effect=fake_process_image
            ), patch.object(
                jalan, "run_7z", side_effect=fake_7z
            ), redirect_stdout(io.StringIO()):
                ok = jalan.run_colab_pipeline(
                    str(source_dir),
                    str(work_dir),
                    backup_root=str(backup_root),
                    max_bytes=10_000,
                    backup=True,
                    cleanup_source=True,
                    shutdown=False,
                    quiet=True,
                    video_converter=fake_video_converter,
                )

            self.assertTrue(ok)
            self.assertIn("images.zip", archived_files)
            self.assertIn("clip.mp4", archived_files)
            self.assertNotIn("photo1_recode.jpg", archived_files)
            self.assertNotIn("photo2_recode.jpg", archived_files)
            self.assertEqual(
                zip_contents.get("images.zip"),
                ["photo1_recode.jpg", "photo2_recode.jpg"],
            )

    def test_backup_loose_files_ignores_leftover_subfolders_in_work_dir(self):
        import shutil
        import subprocess

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            work_dir = root / "colab_belum"
            backup_root = root / "drive_colab"
            work_dir.mkdir()
            backup_root.mkdir()
            (work_dir / "sub_a").mkdir()
            (work_dir / "sub_b" / "nested").mkdir(parents=True)

            sevenz_calls = []

            def fake_7z(cmd, cwd=None, **kwargs):
                sevenz_calls.append(cmd)
                Path(cwd, f"{cmd[2]}.001").write_bytes(b"7zdata")
                shutil.rmtree(Path(cwd, cmd[3]))
                return subprocess.CompletedProcess(cmd, 0)

            with patch.object(jalan, "run_7z", side_effect=fake_7z):
                ok, moved = jalan._backup_loose_files(
                    str(work_dir),
                    backup_root=str(backup_root),
                    max_bytes=10_000,
                    quiet=True,
                    password="secret",
                )

            self.assertTrue(ok)
            self.assertEqual(moved, [])
            self.assertEqual(sevenz_calls, [])
            self.assertFalse((backup_root / "group 1.7z.001").exists())

    def test_pipeline_does_not_create_root_group_archive_when_subfolders_flush_at_end(self):
        import shutil
        import subprocess

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source_dir = root / "colab_belum"
            work_dir = root / "colab_belum_work"
            backup_root = root / "drive_colab"
            sub_a = source_dir / "sub_a"
            sub_b = source_dir / "sub_b"
            sub_a.mkdir(parents=True)
            sub_b.mkdir(parents=True)
            work_dir.mkdir()
            (work_dir / ".pass").write_text("root_bug_secret\n", encoding="utf-8")

            # sub_a: arsip + file lepas di dalam subfolder
            (sub_a / "101.7z.001").write_bytes(b"a1")
            (sub_a / "note.txt").write_bytes(b"hello")
            # sub_b: arsip valid + arsip berpart tidak lengkap sehingga flush di akhir
            (sub_b / "201.7z.001").write_bytes(b"b1")
            (sub_b / "202.7z.001").write_bytes(b"b2")
            (sub_b / "202.7z.003").write_bytes(b"b3")

            def fake_extract(filepath, password=None, interactive=True, quiet=False):
                base_name = jalan.extract.get_extract_folder_name(os.path.basename(filepath))
                out_dir = Path(filepath).parent / base_name
                out_dir.mkdir(exist_ok=True)
                (out_dir / f"{base_name}.mp4").write_bytes(b"v" * 200)
                os.remove(filepath)
                return True

            def fake_video_converter(path, progress_callback=None, **kwargs):
                for item in sorted(Path(path).glob("*.mp4")):
                    progress_callback(ProgressEvent(str(item), "video", "started", percent=0))
                    item.write_bytes(b"x" * 100)
                    progress_callback(ProgressEvent(str(item), "video", "completed", percent=100))

            def fake_image_compressor(path, progress_callback=None):
                pass

            def fake_7z(cmd, cwd=None, **kwargs):
                if cmd[0] != "7z":
                    return subprocess.CompletedProcess(cmd, 0, stdout="")
                Path(cwd, f"{cmd[2]}.001").write_bytes(b"7zdata")
                shutil.rmtree(Path(cwd, cmd[3]))
                return subprocess.CompletedProcess(cmd, 0)

            with patch.object(
                jalan.img_compress, "get_supported_image_extensions", return_value=set()
            ), patch.object(jalan, "run_7z", side_effect=fake_7z), redirect_stdout(
                io.StringIO()
            ):
                ok = jalan.run_colab_pipeline(
                    str(source_dir),
                    str(work_dir),
                    backup_root=str(backup_root),
                    max_bytes=10_000,
                    backup=True,
                    cleanup_source=True,
                    shutdown=False,
                    quiet=True,
                    video_converter=fake_video_converter,
                    image_compressor=fake_image_compressor,
                    extractor=fake_extract,
                )

            self.assertTrue(ok)
            self.assertTrue((backup_root / "sub_a" / "group 1.7z.001").is_file())
            self.assertTrue((backup_root / "sub_b" / "group 1.7z.001").is_file())
            self.assertFalse(
                (backup_root / "group 1.7z.001").exists(),
                "Tidak boleh ada group 1.7z.001 di root backup_root jika tidak ada file lepas di root sumber.",
            )
            self.assertFalse((work_dir / "sub_a").exists())
            self.assertFalse((work_dir / "sub_b").exists())

    def test_group_source_entries_recursively_splits_nested_archives_and_keeps_plain_dirs(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            (root / "utama261228" / "group_1").mkdir(parents=True)
            (root / "utama261228" / "group2").mkdir(parents=True)
            (root / "utama261228v2" / "group_1").mkdir(parents=True)
            (root / "album_biasa" / "sub_1").mkdir(parents=True)

            (root / "utama261228" / "group_1" / "101.7z.001").write_bytes(b"a")
            (root / "utama261228" / "group_1" / "101.7z.002").write_bytes(b"b")
            (root / "utama261228" / "group2" / "101.7z.001").write_bytes(b"c")
            (root / "utama261228v2" / "group_1" / "201.7z.001").write_bytes(b"d")
            (root / "album_biasa" / "sub_1" / "clip.mp4").write_bytes(b"v")

            units = jalan._group_source_entries(str(root))
            self.assertEqual(
                units,
                [
                    ("dir", ["album_biasa"]),
                    ("archive", ["utama261228/group2/101.7z.001"]),
                    (
                        "archive",
                        [
                            "utama261228/group_1/101.7z.001",
                            "utama261228/group_1/101.7z.002",
                        ],
                    ),
                    ("archive", ["utama261228v2/group_1/201.7z.001"]),
                ],
            )

    def test_pipeline_handles_nested_archive_subfolders_same_names_recursive_extract_and_cleanup(self):
        import shutil
        import subprocess

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source_dir = root / "colab_belum"
            work_dir = root / "colab_belum_work"
            backup_root = root / "drive_colab"

            g1 = source_dir / "utama261228" / "group_1"
            g2 = source_dir / "utama261228" / "group2"
            v2_g1 = source_dir / "utama261228v2" / "group_1"
            g1.mkdir(parents=True)
            g2.mkdir(parents=True)
            v2_g1.mkdir(parents=True)
            work_dir.mkdir()
            (work_dir / ".pass").write_text("nested_secret\n", encoding="utf-8")

            # Nama arsip sama (101.7z.001) di dua subfolder berbeda, dan salah satunya punya nested zip
            (g1 / "101.7z.001").write_bytes(b"has_nested_zip")
            (g2 / "101.7z.001").write_bytes(b"plain_content")
            (v2_g1 / "201.7z.001").write_bytes(b"v2_content")

            payloads_by_group = []

            def fake_extract(filepath, password=None, interactive=True, quiet=False):
                p = Path(filepath)
                data = p.read_bytes()
                base_name = jalan.extract.get_extract_folder_name(p.name)
                out_dir = p.parent / base_name
                out_dir.mkdir(exist_ok=True)
                if data == b"has_nested_zip":
                    (out_dir / "inner.zip").write_bytes(b"inner_payload")
                elif data == b"inner_payload":
                    (out_dir / "deep_clip.mp4").write_bytes(b"v" * 200)
                elif data == b"plain_content":
                    (out_dir / "other_clip.mp4").write_bytes(b"v" * 200)
                else:
                    (out_dir / "v2_clip.mp4").write_bytes(b"v" * 200)
                p.unlink()
                return True

            def fake_video_converter(path, progress_callback=None, **kwargs):
                for item in sorted(Path(path).rglob("*.mp4")):
                    progress_callback(ProgressEvent(str(item), "video", "started", percent=0))
                    item.write_bytes(b"x" * 100)
                    progress_callback(ProgressEvent(str(item), "video", "completed", percent=100))

            def fake_image_compressor(path, progress_callback=None):
                pass

            def fake_7z(cmd, cwd=None, **kwargs):
                if cmd[0] != "7z":
                    return subprocess.CompletedProcess(cmd, 0, stdout="")
                group_dir = Path(cwd, cmd[3])
                rels = sorted(
                    f.relative_to(group_dir).as_posix()
                    for f in group_dir.rglob("*")
                    if f.is_file()
                )
                payloads_by_group.append(rels)
                Path(cwd, f"{cmd[2]}.001").write_bytes(b"7zdata")
                shutil.rmtree(group_dir)
                return subprocess.CompletedProcess(cmd, 0)

            with patch.object(
                jalan.img_compress, "get_supported_image_extensions", return_value=set()
            ), patch.object(jalan, "run_7z", side_effect=fake_7z), redirect_stdout(
                io.StringIO()
            ):
                ok = jalan.run_colab_pipeline(
                    str(source_dir),
                    str(work_dir),
                    backup_root=str(backup_root),
                    max_bytes=10_000,
                    backup=True,
                    cleanup_source=True,
                    shutdown=False,
                    quiet=True,
                    video_converter=fake_video_converter,
                    image_compressor=fake_image_compressor,
                    extractor=fake_extract,
                )

            self.assertTrue(ok)
            self.assertTrue(
                (backup_root / "utama261228" / "group_1" / "group 1.7z.001").is_file()
            )
            self.assertTrue(
                (backup_root / "utama261228" / "group2" / "group 1.7z.001").is_file()
            )
            self.assertTrue(
                (backup_root / "utama261228v2" / "group_1" / "group 1.7z.001").is_file()
            )
            self.assertFalse((backup_root / "group 1.7z.001").exists())
            self.assertIn(["101/inner/deep_clip.mp4"], payloads_by_group)
            self.assertIn(["101/other_clip.mp4"], payloads_by_group)
            self.assertIn(["201/v2_clip.mp4"], payloads_by_group)
            self.assertFalse((source_dir / "utama261228").exists())
            self.assertFalse((source_dir / "utama261228v2").exists())
            self.assertFalse((work_dir / "utama261228").exists())
            self.assertFalse((work_dir / "utama261228v2").exists())

    def test_main_pipeline_parses_upscale_flags_without_breaking_positional_paths(self):
        import sys

        captured = {}

        def fake_pipeline(source_dir, work_dir, **kwargs):
            captured["source_dir"] = source_dir
            captured["work_dir"] = work_dir
            captured["upscale_env"] = os.environ.get("HASILCONVERT_UPSCALE")
            captured["model_env"] = os.environ.get("HASILCONVERT_UPSCALE_MODEL")
            return True

        with patch.object(jalan, "_ensure_dependencies"), patch.object(
            jalan, "run_colab_pipeline", side_effect=fake_pipeline
        ), patch.dict(os.environ, {}, clear=True), patch.object(
            sys,
            "argv",
            [
                "jalan.py",
                "--pipeline",
                "--upscale-model",
                "realesr-animevideov3",
                "--no-upscale",
                "/tmp/src_dir",
                "/tmp/work_dir",
                "--no-backup",
            ],
        ):
            jalan.main()

        self.assertEqual(captured["source_dir"], "/tmp/src_dir")
        self.assertEqual(captured["work_dir"], "/tmp/work_dir")
        self.assertEqual(captured["upscale_env"], "0")
        self.assertEqual(captured["model_env"], "realesr-animevideov3")

    def test_colab_live_display_shows_active_files_with_upscale_and_convert_modes(self):
        import sys
        import types

        rendered = []

        class FakeHandle:
            def update(self, obj):
                rendered.append(obj.data)

        class FakeHTML:
            def __init__(self, data):
                self.data = data

        def fake_display(obj, display_id=False):
            rendered.append(obj.data)
            return FakeHandle()

        ipython_mod = types.SimpleNamespace(get_ipython=lambda: object())
        display_mod = types.SimpleNamespace(HTML=FakeHTML, display=fake_display)

        with patch.dict(
            sys.modules,
            {"IPython": ipython_mod, "IPython.display": display_mod},
        ):
            dash = jalan.ColabLiveDisplay(total_units=2)
            dash.files_discovered = 5
            dash.active_files["/content/colab_belum/a/clip1.mp4"] = 42.0
            dash.active_operations["/content/colab_belum/a/clip1.mp4"] = "Upscale 480x854->720x1280"
            dash.active_files["/content/colab_belum/a/clip2.mp4"] = 78.0
            dash.active_operations["/content/colab_belum/a/clip2.mp4"] = "Convert"
            dash.done = 2
            dash.upscaled = 1
            dash.refresh(force=True)

        latest_html = rendered[-1]
        self.assertIn("clip1.mp4", latest_html)
        self.assertIn("Upscale 480x854-&gt;720x1280", latest_html)
        self.assertIn("42%", latest_html)
        self.assertIn("clip2.mp4", latest_html)
        self.assertIn("Convert", latest_html)
        self.assertIn("78%", latest_html)
        self.assertIn("upscale 1", latest_html)

        text_summary = dash._render_text_summary()
        self.assertIn("[Upscale 480x854->720x1280] clip1.mp4 (42%)", text_summary)
        self.assertIn("[Convert] clip2.mp4 (78%)", text_summary)

        final_summary = dash.render_final_summary(1000, 500)
        self.assertIn("- Upscale      : 1 video", final_summary)

    def test_pipeline_logs_active_upscale_and_convert_files_to_progress_log(self):
        import shutil
        import subprocess

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source_dir = root / "colab_belum"
            work_dir = root / "colab_belum_work"
            backup_root = root / "drive_colab"
            album = source_dir / "AlbumMix"
            album.mkdir(parents=True)
            work_dir.mkdir()
            (work_dir / ".pass").write_text("log_secret\n", encoding="utf-8")
            (album / "lowres.mp4").write_bytes(b"v" * 200)
            (album / "hd.mp4").write_bytes(b"v" * 200)

            def fake_video_converter(path, progress_callback=None, **kwargs):
                for item in sorted(Path(path).glob("*.mp4")):
                    progress_callback(ProgressEvent(str(item), "video", "started", percent=0))
                    if item.name == "lowres.mp4":
                        op = "Upscale 480x854->720x1280"
                    else:
                        op = "Convert"
                    progress_callback(
                        ProgressEvent(str(item), "video", "progress", percent=50, operation=op)
                    )
                    item.write_bytes(b"x" * 100)
                    progress_callback(
                        ProgressEvent(str(item), "video", "completed", percent=100, operation=op)
                    )

            def fake_image_compressor(path, progress_callback=None):
                pass

            def fake_7z(cmd, cwd=None, **kwargs):
                if cmd[0] != "7z":
                    return subprocess.CompletedProcess(cmd, 0, stdout="")
                Path(cwd, f"{cmd[2]}.001").write_bytes(b"7zdata")
                shutil.rmtree(Path(cwd, cmd[3]))
                return subprocess.CompletedProcess(cmd, 0)

            with patch.object(
                jalan.img_compress, "get_supported_image_extensions", return_value=set()
            ), patch.object(jalan, "run_7z", side_effect=fake_7z), redirect_stdout(
                io.StringIO()
            ):
                ok = jalan.run_colab_pipeline(
                    str(source_dir),
                    str(work_dir),
                    backup_root=str(backup_root),
                    max_bytes=10_000,
                    backup=True,
                    cleanup_source=True,
                    shutdown=False,
                    quiet=True,
                    video_converter=fake_video_converter,
                    image_compressor=fake_image_compressor,
                )

            self.assertTrue(ok)
            log_content = (work_dir / ".progress.log").read_text(encoding="utf-8")
            self.assertIn("[Upscale 480x854->720x1280] lowres.mp4", log_content)
            self.assertIn("[Convert] hd.mp4", log_content)
            self.assertIn("- Upscale      : 1 video", log_content)

    def test_pipeline_reuses_already_extracted_archive_in_work_dir_without_recopy_or_reextract(self):
        import shutil
        import subprocess

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source_dir = root / "colab_belum"
            work_dir = root / "colab_belum_work"
            backup_root = root / "drive_colab"
            worker_src = source_dir / "worker1"
            worker_src.mkdir(parents=True)
            (worker_src / "149.7z.001").write_bytes(b"archive-bytes")

            # Simulasikan hasil extract sudah ada di workspace VM sebelum di-stop
            extracted_local = work_dir / "worker1" / "149"
            extracted_local.mkdir(parents=True)
            (work_dir / ".pass").write_text("reuse_secret\n", encoding="utf-8")
            (extracted_local / "clip.mp4").write_bytes(b"v" * 200)

            converted = []

            def fake_video_converter(path, progress_callback=None, **kwargs):
                for item in sorted(Path(path).glob("*.mp4")):
                    converted.append(item.name)
                    progress_callback(ProgressEvent(str(item), "video", "started", percent=0))
                    item.write_bytes(b"x" * 100)
                    progress_callback(ProgressEvent(str(item), "video", "completed", percent=100))

            def fake_image_compressor(path, progress_callback=None):
                pass

            def fake_7z(cmd, cwd=None, **kwargs):
                if cmd[0] != "7z":
                    return subprocess.CompletedProcess(cmd, 0, stdout="")
                Path(cwd, f"{cmd[2]}.001").write_bytes(b"7zdata")
                shutil.rmtree(Path(cwd, cmd[3]))
                return subprocess.CompletedProcess(cmd, 0)

            def fail_extract(*args, **kwargs):
                raise AssertionError("Extractor tidak boleh dipanggil jika hasil extract sudah ada di workspace")

            with patch.object(
                jalan.img_compress, "get_supported_image_extensions", return_value=set()
            ), patch.object(
                jalan, "run_7z", side_effect=fake_7z
            ), patch.object(
                jalan.shutil, "copy2", side_effect=AssertionError("copy2 tidak boleh dipanggil")
            ), redirect_stdout(io.StringIO()):
                ok = jalan.run_colab_pipeline(
                    str(source_dir),
                    str(work_dir),
                    backup_root=str(backup_root),
                    max_bytes=10_000,
                    backup=True,
                    cleanup_source=True,
                    shutdown=False,
                    quiet=True,
                    video_converter=fake_video_converter,
                    image_compressor=fake_image_compressor,
                    extractor=fail_extract,
                )

            self.assertTrue(ok)
            self.assertEqual(converted, ["clip.mp4"])
            self.assertTrue((backup_root / "worker1" / "group 1.7z.001").is_file())
            self.assertFalse(worker_src.exists())
            log_content = (work_dir / ".progress.log").read_text(encoding="utf-8")
            self.assertIn("sudah siap di workspace", log_content)

    def test_pipeline_reuses_ready_non_archive_folder_and_recopies_if_fingerprint_changed(self):
        import json
        import shutil
        import subprocess

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source_dir = root / "colab_belum"
            work_dir = root / "colab_belum_work"
            backup_root = root / "drive_colab"
            album_same = source_dir / "AlbumSame"
            album_changed = source_dir / "AlbumChanged"
            album_same.mkdir(parents=True)
            album_changed.mkdir(parents=True)
            (album_same / "same.mp4").write_bytes(b"v" * 200)
            (album_changed / "fresh.mp4").write_bytes(b"v" * 200)

            work_same = work_dir / "AlbumSame"
            work_changed = work_dir / "AlbumChanged"
            work_same.mkdir(parents=True)
            work_changed.mkdir(parents=True)
            (work_dir / ".pass").write_text("reuse_dir_secret\n", encoding="utf-8")
            (work_same / "same.mp4").write_bytes(b"v" * 200)
            (work_changed / "stale.mp4").write_bytes(b"v" * 200)

            same_fp = jalan._source_fingerprint(str(source_dir), ["AlbumSame"])
            (work_dir / ".ready_units.json").write_text(
                json.dumps(
                    {
                        jalan._source_unit_key(["AlbumSame"]): {
                            "fingerprint": same_fp,
                            "kind": "dir",
                            "path": "AlbumSame",
                        },
                        jalan._source_unit_key(["AlbumChanged"]): {
                            "fingerprint": "outdated-fingerprint",
                            "kind": "dir",
                            "path": "AlbumChanged",
                        },
                    }
                ),
                encoding="utf-8",
            )

            copied_dirs = []
            real_copytree = shutil.copytree

            def spy_copytree(src, dst, *args, **kwargs):
                copied_dirs.append(os.path.basename(src))
                return real_copytree(src, dst, *args, **kwargs)

            converted = []

            def fake_video_converter(path, progress_callback=None, **kwargs):
                for item in sorted(Path(path).glob("*.mp4")):
                    converted.append(item.name)
                    progress_callback(ProgressEvent(str(item), "video", "started", percent=0))
                    item.write_bytes(b"x" * 100)
                    progress_callback(ProgressEvent(str(item), "video", "completed", percent=100))

            def fake_image_compressor(path, progress_callback=None):
                pass

            def fake_7z(cmd, cwd=None, **kwargs):
                if cmd[0] != "7z":
                    return subprocess.CompletedProcess(cmd, 0, stdout="")
                Path(cwd, f"{cmd[2]}.001").write_bytes(b"7zdata")
                shutil.rmtree(Path(cwd, cmd[3]))
                return subprocess.CompletedProcess(cmd, 0)

            with patch.object(
                jalan.img_compress, "get_supported_image_extensions", return_value=set()
            ), patch.object(
                jalan, "run_7z", side_effect=fake_7z
            ), patch.object(
                jalan.shutil, "copytree", side_effect=spy_copytree
            ), redirect_stdout(io.StringIO()):
                ok = jalan.run_colab_pipeline(
                    str(source_dir),
                    str(work_dir),
                    backup_root=str(backup_root),
                    max_bytes=10_000,
                    backup=True,
                    cleanup_source=True,
                    shutdown=False,
                    quiet=True,
                    video_converter=fake_video_converter,
                    image_compressor=fake_image_compressor,
                )

            self.assertTrue(ok)
            self.assertEqual(copied_dirs, ["AlbumChanged"])
            self.assertIn("same.mp4", converted)
            self.assertIn("fresh.mp4", converted)
            self.assertNotIn("stale.mp4", converted)

    def test_pipeline_defers_upscaled_video_from_triggering_early_grouping_in_root_folder(self):
        import shutil
        import subprocess
        import time

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source_dir = root / "colab_belum"
            work_dir = root / "colab_belum_work"
            backup_root = root / "drive_colab"
            album = source_dir / "AlbumUp"
            album.mkdir(parents=True)
            work_dir.mkdir()
            (work_dir / ".pass").write_text("up_secret\n", encoding="utf-8")
            (album / "a_upscale.mp4").write_bytes(b"v" * 200)
            (album / "b_conv1.mp4").write_bytes(b"v" * 200)
            (album / "c_conv2.mp4").write_bytes(b"v" * 200)

            batches_seen = []
            early_7z_triggered = []

            def fake_7z(cmd, cwd=None, **kwargs):
                if cmd[0] != "7z":
                    return subprocess.CompletedProcess(cmd, 0, stdout="")
                group_dir = Path(cwd, cmd[3])
                packed = sorted(p.name for p in group_dir.rglob("*") if p.is_file())
                batches_seen.append(packed)
                Path(cwd, f"{cmd[2]}.001").write_bytes(b"7zdata")
                shutil.rmtree(group_dir)
                return subprocess.CompletedProcess(cmd, 0)

            def fake_video_converter(path, progress_callback=None, **kwargs):
                for item in sorted(Path(path).glob("*.mp4")):
                    progress_callback(ProgressEvent(str(item), "video", "started", percent=0))
                    recode = item.with_name(f"{item.stem}_recode.mp4")
                    if item.name == "a_upscale.mp4":
                        op = "Upscale 480x854->720x1280"
                        recode.write_bytes(b"u" * 600)  # > max_bytes (500)
                    else:
                        op = "Convert"
                        recode.write_bytes(b"c" * 200)  # 200 + 200 = 400 < max_bytes
                    item.unlink()
                    progress_callback(
                        ProgressEvent(str(item), "video", "progress", percent=50, operation=op)
                    )
                    progress_callback(
                        ProgressEvent(str(item), "video", "completed", percent=100, operation=op)
                    )
                    if item.name in ("a_upscale.mp4", "b_conv1.mp4"):
                        time.sleep(0.05)
                        if batches_seen:
                            early_7z_triggered.append(item.name)

            def fake_image_compressor(path, progress_callback=None):
                pass

            with patch.object(
                jalan.img_compress, "get_supported_image_extensions", return_value=set()
            ), patch.object(jalan, "run_7z", side_effect=fake_7z), redirect_stdout(
                io.StringIO()
            ):
                ok = jalan.run_colab_pipeline(
                    str(source_dir),
                    str(work_dir),
                    backup_root=str(backup_root),
                    max_bytes=500,
                    backup=True,
                    cleanup_source=True,
                    shutdown=False,
                    quiet=True,
                    video_converter=fake_video_converter,
                    image_compressor=fake_image_compressor,
                )

            self.assertTrue(ok)
            self.assertEqual(early_7z_triggered, [])
            flattened = sorted(name for batch in batches_seen for name in batch)
            self.assertEqual(
                flattened,
                ["a_upscale_recode.mp4", "b_conv1_recode.mp4", "c_conv2_recode.mp4"],
            )
            self.assertFalse(album.exists())

    def test_pipeline_defers_upscaled_video_from_triggering_early_grouping_in_child_subfolder(self):
        import shutil
        import subprocess
        import time

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source_dir = root / "colab_belum"
            work_dir = root / "colab_belum_work"
            backup_root = root / "drive_colab"
            sub = source_dir / "AlbumTree" / "SubA"
            sub.mkdir(parents=True)
            work_dir.mkdir()
            (work_dir / ".pass").write_text("sub_secret\n", encoding="utf-8")
            (sub / "a_fast_up.mp4").write_bytes(b"v" * 200)
            (sub / "b_conv.mp4").write_bytes(b"v" * 200)

            batches_seen = []
            early_7z_triggered = []

            def fake_7z(cmd, cwd=None, **kwargs):
                if cmd[0] != "7z":
                    return subprocess.CompletedProcess(cmd, 0, stdout="")
                group_dir = Path(cwd, cmd[3])
                packed = sorted(p.name for p in group_dir.rglob("*") if p.is_file())
                batches_seen.append(packed)
                Path(cwd, f"{cmd[2]}.001").write_bytes(b"7zdata")
                shutil.rmtree(group_dir)
                return subprocess.CompletedProcess(cmd, 0)

            def fake_video_converter(path, progress_callback=None, **kwargs):
                for item in sorted(Path(path).rglob("*.mp4")):
                    progress_callback(ProgressEvent(str(item), "video", "started", percent=0))
                    recode = item.with_name(f"{item.stem}_recode.mp4")
                    if item.name == "a_fast_up.mp4":
                        op = "Upscale Fast 608x1080->720x1278"
                        recode.write_bytes(b"u" * 600)  # > max_bytes (500)
                    else:
                        op = "Convert"
                        recode.write_bytes(b"c" * 200)
                    item.unlink()
                    progress_callback(
                        ProgressEvent(str(item), "video", "progress", percent=50, operation=op)
                    )
                    progress_callback(
                        ProgressEvent(str(item), "video", "completed", percent=100, operation=op)
                    )
                    if item.name == "a_fast_up.mp4":
                        time.sleep(0.05)
                        if batches_seen:
                            early_7z_triggered.append(item.name)

            def fake_image_compressor(path, progress_callback=None):
                pass

            with patch.object(
                jalan.img_compress, "get_supported_image_extensions", return_value=set()
            ), patch.object(jalan, "run_7z", side_effect=fake_7z), redirect_stdout(
                io.StringIO()
            ):
                ok = jalan.run_colab_pipeline(
                    str(source_dir),
                    str(work_dir),
                    backup_root=str(backup_root),
                    max_bytes=500,
                    backup=True,
                    cleanup_source=True,
                    shutdown=False,
                    quiet=True,
                    video_converter=fake_video_converter,
                    image_compressor=fake_image_compressor,
                )

            self.assertTrue(ok)
            self.assertEqual(early_7z_triggered, [])
            flattened = sorted(name for batch in batches_seen for name in batch)
            self.assertEqual(flattened, ["a_fast_up_recode.mp4", "b_conv_recode.mp4"])
            self.assertTrue((backup_root / "AlbumTree" / "SubA" / "group 1.7z.001").is_file())


if __name__ == "__main__":
    unittest.main()
