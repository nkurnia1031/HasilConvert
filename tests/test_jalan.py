import io
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from rich.console import Console

import jalan
from media_progress import ProgressEvent


class JalanTests(unittest.TestCase):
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
                sevenz_calls.append((cmd, cwd))
                out_name = f"{cmd[2]}.001"
                Path(cwd, out_name).write_bytes(b"new archive")
                import shutil
                shutil.rmtree(Path(cwd, cmd[3]))
                return subprocess.CompletedProcess(cmd, 0)

            with patch.object(jalan.subprocess, "run", side_effect=fake_7z):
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
                    "-v2000m", "-mx=0", "-mhe=on", "-prahasia123", "-sdel",
                ],
            )
            self.assertEqual((existing_dest / "group 1.7z.001").read_bytes(), b"new archive")
            self.assertTrue((existing_dest / "group 2.7z.001").is_file())

    def test_compress_groups_falls_back_to_folder_name_when_pass_missing(self):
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

            with patch.object(jalan.subprocess, "run", side_effect=fake_7z):
                ok = jalan.compress_groups_with_7z(str(source_dir), ["group 1"])

            self.assertTrue(ok)
            self.assertIn("-pMyFolderName", calls[0])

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
                Path(cwd, f"{cmd[2]}.001").write_bytes(b"7zdata")
                shutil.rmtree(Path(cwd, cmd[3]))
                return subprocess.CompletedProcess(cmd, 0)

            with patch.object(jalan.subprocess, "run", side_effect=fake_7z), redirect_stdout(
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
            self.assertEqual(list(source_dir.iterdir()), [])
            self.assertTrue((backup_root / "colab" / "group 1.7z.001").is_file())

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
        ):
            with patch.dict(os.environ, {}, clear=True), patch.object(
                sys, "argv", ["jalan.py"]
            ):
                jalan.main()
            with patch.dict(os.environ, {"COLAB_RELEASE_TAG": "1"}, clear=True), patch.object(
                sys, "argv", ["jalan.py"]
            ):
                jalan.main()

        self.assertEqual(recorded, [False, True])

    def test_is_rclone_remote_distinguishes_remotes_from_local_paths(self):
        self.assertTrue(jalan._is_rclone_remote("gdrive:backup/colab_belum"))
        self.assertTrue(jalan._is_rclone_remote("my_drive-1:folder"))
        self.assertFalse(jalan._is_rclone_remote("/content/drive/MyDrive/backup"))
        self.assertFalse(jalan._is_rclone_remote(r"C:\Users\demo\backup"))
        self.assertFalse(jalan._is_rclone_remote("D:/videos"))
        self.assertFalse(jalan._is_rclone_remote(""))

    def test_run_colab_pipeline_supports_rclone_source_and_backup(self):
        import json
        import shutil
        import subprocess

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            work_dir = root / "colab"
            work_dir.mkdir()
            (work_dir / ".pass").write_text("secret\n", encoding="utf-8")

            rclone_calls = []
            uploaded_files = []

            def fake_run(cmd, cwd=None, **kwargs):
                if cmd[0] == "rclone":
                    rclone_calls.append(cmd)
                    sub = cmd[1]
                    if sub == "lsjson":
                        target = cmd[-1]
                        if target == "gdrive:backup/colab_belum":
                            payload = [{"Name": "pack.zip", "IsDir": False, "Size": 8}]
                        elif target == "gdrive:backup/colab/hasil/colab":
                            payload = [
                                {"Name": name, "IsDir": False, "Size": 6}
                                for name in uploaded_files
                            ]
                        else:
                            payload = []
                        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(payload), stderr="")
                    if sub == "size":
                        return subprocess.CompletedProcess(
                            cmd, 0, stdout=json.dumps({"count": 1, "bytes": 8}), stderr=""
                        )
                    if sub == "copyto":
                        local_dest = Path(cmd[3])
                        local_dest.parent.mkdir(parents=True, exist_ok=True)
                        local_dest.write_bytes(b"zipbytes")
                        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
                    if sub == "copy":
                        src_dir = Path(cmd[2])
                        for item in src_dir.iterdir():
                            if item.name != ".pass":
                                uploaded_files.append(item.name)
                        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
                    if sub in ("delete", "rmdirs"):
                        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
                if cmd[0] == "7z":
                    Path(cwd, f"{cmd[2]}.001").write_bytes(b"7zdata")
                    shutil.rmtree(Path(cwd, cmd[3]))
                    return subprocess.CompletedProcess(cmd, 0)
                raise AssertionError(f"Unexpected command: {cmd}")

            def fake_extract(filepath, password=None, interactive=True, quiet=False):
                out_dir = Path(filepath).parent / "pack"
                out_dir.mkdir(exist_ok=True)
                (out_dir / "video.mp4").write_bytes(b"video")
                os.remove(filepath)
                return True

            def fake_video_converter(path, progress_callback=None, **kwargs):
                v = Path(path) / "video.mp4"
                progress_callback(ProgressEvent(str(v), "video", "completed", percent=100))

            def fake_image_compressor(path, progress_callback=None):
                pass

            with patch.object(jalan, "_ensure_rclone", return_value=True), patch.object(
                jalan.subprocess, "run", side_effect=fake_run
            ), redirect_stdout(io.StringIO()):
                ok = jalan.run_colab_pipeline(
                    "gdrive:backup/colab_belum",
                    str(work_dir),
                    backup_root="gdrive:backup/colab/hasil",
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
            self.assertIn("group 1.7z.001", uploaded_files)
            self.assertFalse(work_dir.exists())
            subcommands = [c[1] for c in rclone_calls]
            self.assertIn("copyto", subcommands)
            self.assertIn("copy", subcommands)
            self.assertIn("delete", subcommands)
            self.assertIn("rmdirs", subcommands)
            copy_upload_cmd = next(c for c in rclone_calls if c[1] == "copy")
            self.assertIn("--exclude", copy_upload_cmd)
            self.assertIn(".pass", copy_upload_cmd)

    def test_main_pipeline_derives_and_overrides_rclone_backup_dir(self):
        import sys

        calls = []

        def fake_pipeline(source_dir, work_dir, **kwargs):
            calls.append((source_dir, work_dir, kwargs.get("backup_root")))

        with patch.object(jalan, "_ensure_dependencies"), patch.object(
            jalan, "run_colab_pipeline", side_effect=fake_pipeline
        ):
            with patch.object(
                sys, "argv", ["jalan.py", "--pipeline", "gdrive:backup/colab_belum", "/content/colab"]
            ):
                jalan.main()
            with patch.object(
                sys,
                "argv",
                [
                    "jalan.py",
                    "--pipeline",
                    "gdrive:backup/colab_belum",
                    "/content/colab",
                    "--backup-dir",
                    "gdrive:custom/out",
                ],
            ):
                jalan.main()

        self.assertEqual(
            calls,
            [
                ("gdrive:backup/colab_belum", "/content/colab", "gdrive:backup/colab/hasil"),
                ("gdrive:backup/colab_belum", "/content/colab", "gdrive:custom/out"),
            ],
        )


if __name__ == "__main__":
    unittest.main()
