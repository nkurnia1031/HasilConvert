import io
import os
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import upscale


class UpscaleStandaloneTests(unittest.TestCase):
    def test_find_upscale_videos_ignores_hidden_and_preserves_subfolders(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "clip1.mp4").write_bytes(b"a")
            (root / ".hidden.mp4").write_bytes(b"b")
            (root / "notes.txt").write_bytes(b"c")
            sub = root / "subA"
            sub.mkdir()
            (sub / "clip2.mkv").write_bytes(b"d")
            selesai = root / ".selesai"
            selesai.mkdir()
            (selesai / "done.mp4").write_bytes(b"e")

            found = upscale.find_upscale_videos(str(root))
            rels = [rel.replace(os.sep, "/") for _, rel in found]
            self.assertEqual(rels, ["clip1.mp4", "subA/clip2.mkv"])

    def test_upscale_single_video_routes_hybrid_ai_and_fast_modes(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "in.mp4"
            dst = Path(tmp) / "out.mp4"
            src.write_bytes(b"v" * 1000)

            gpu_info = {"backend": "nvenc", "encoder": "hevc_nvenc"}
            ai_calls = []
            ffmpeg_cmds = []

            def fake_ai(input_path, output_path, width, height, **kwargs):
                ai_calls.append((width, height, kwargs.get("model_name")))
                Path(output_path).write_bytes(b"ai-hevc")
                return True, ""

            def fake_ffmpeg(cmd, **kwargs):
                ffmpeg_cmds.append(cmd)
                Path(cmd[-1]).write_bytes(b"fast-hevc")
                return 0

            # <= 570p (beda >= 150p dari 720p) -> Real-ESRGAN general
            with patch.object(
                upscale.convert,
                "probe_video_stream",
                return_value={"width": 480, "height": 854, "fps": 30.0},
            ), patch.object(
                upscale.convert, "get_video_duration", return_value=10.0
            ), patch.object(
                upscale.video_upscale, "upscale_video_to_hevc", side_effect=fake_ai
            ), patch.object(
                upscale.convert, "run_limited", side_effect=fake_ffmpeg
            ), patch.object(
                upscale.convert, "verify_mp4_file", return_value=(True, "")
            ):
                ok, err, op_label = upscale.upscale_single_video(
                    str(src), str(dst), gpu_info=gpu_info, mode="hybrid"
                )

            self.assertTrue(ok, err)
            self.assertEqual(op_label, "Upscale AI 480x854->720x1280")
            self.assertEqual(ai_calls, [(480, 854, "realesr-general-x4v3")])
            self.assertEqual(ffmpeg_cmds, [])

            # 571p-719p (beda < 150p dari 720p) -> Lanczos Efektif + CAS 0.45
            dst.unlink()
            with patch.object(
                upscale.convert,
                "probe_video_stream",
                return_value={"width": 608, "height": 1080, "fps": 30.0},
            ), patch.object(
                upscale.convert, "get_video_duration", return_value=10.0
            ), patch.object(
                upscale.video_upscale, "upscale_video_to_hevc", side_effect=fake_ai
            ), patch.object(
                upscale.convert, "run_limited", side_effect=fake_ffmpeg
            ), patch.object(
                upscale.convert, "verify_mp4_file", return_value=(True, "")
            ):
                ok, err, op_label = upscale.upscale_single_video(
                    str(src), str(dst), gpu_info=gpu_info, mode="hybrid"
                )

            self.assertTrue(ok, err)
            self.assertEqual(op_label, "Upscale Fast 608x1080->720x1278")
            self.assertEqual(len(ai_calls), 1)
            self.assertEqual(len(ffmpeg_cmds), 1)
            self.assertIn(
                "hqdn3d=1.5:1.5:4:4,scale=720:1278:flags=lanczos+accurate_rnd+full_chroma_int,cas=0.45",
                ffmpeg_cmds[0],
            )
            self.assertIn("hevc_nvenc", ffmpeg_cmds[0])

    def test_run_upscale_pipeline_uploads_immediately_per_file_and_cleans_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source_dir = root / "colab_belum" / "upscale"
            dest_dir = root / "colab" / "upscale"
            work_dir = root / "work_upscale"
            sub_dir = source_dir / "nested"
            sub_dir.mkdir(parents=True)

            first_src = source_dir / "a_first.mp4"
            second_src = sub_dir / "b_second.mkv"
            first_src.write_bytes(b"first-src")
            second_src.write_bytes(b"second-src")

            first_uploaded_before_second_done = threading.Event()

            def fake_upscale_one(local_in, local_out, **kwargs):
                name = os.path.basename(local_in)
                if "b_second" in name:
                    # Pastikan file pertama langsung sudah ter-upload ke Drive sebelum file kedua selesai
                    if (dest_dir / "a_first.mp4").is_file():
                        first_uploaded_before_second_done.set()
                Path(local_out).write_bytes(f"upscaled:{name}".encode("utf-8"))
                return True, "", "Upscale AI 480x854->720x1280"

            with patch.object(
                upscale.convert,
                "detect_gpu",
                return_value={"backend": "nvenc", "encoder": "hevc_nvenc"},
            ), redirect_stdout(io.StringIO()):
                stats = upscale.run_upscale_pipeline(
                    source_dir=str(source_dir),
                    dest_dir=str(dest_dir),
                    work_dir=str(work_dir),
                    async_upload=False,
                    video_upscaler=fake_upscale_one,
                )

            self.assertTrue(first_uploaded_before_second_done.is_set())
            self.assertEqual(stats, {"total": 2, "done": 2, "skipped": 0, "failed": 0, "uploaded": 2})
            self.assertTrue((dest_dir / "a_first.mp4").is_file())
            self.assertTrue((dest_dir / "nested" / "b_second.mp4").is_file())
            self.assertFalse(first_src.exists())
            self.assertFalse(second_src.exists())
            self.assertFalse(sub_dir.exists())
            # Folder root colab_belum/upscale tetap ada
            self.assertTrue(source_dir.is_dir())
            # Folder kerja lokal bersih setelah upload
            self.assertEqual(list(work_dir.iterdir()), [])

    def test_run_upscale_pipeline_preserves_source_on_failure_and_skips_valid_existing_dest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source_dir = root / "colab_belum" / "upscale"
            dest_dir = root / "colab" / "upscale"
            work_dir = root / "work_upscale"
            source_dir.mkdir(parents=True)
            dest_dir.mkdir(parents=True)

            already_src = source_dir / "a_done.mp4"
            broken_src = source_dir / "b_broken.mp4"
            already_src.write_bytes(b"already-src")
            broken_src.write_bytes(b"broken-src")
            (dest_dir / "a_done.mp4").write_bytes(b"already-valid-output")

            def fake_upscale_one(local_in, local_out, **kwargs):
                return False, "CUDA OOM", "Upscale AI 480x854->720x1280"

            with patch.object(
                upscale.convert,
                "detect_gpu",
                return_value={"backend": "nvenc", "encoder": "hevc_nvenc"},
            ), patch.object(
                upscale.convert, "verify_mp4_file", return_value=(True, "")
            ), redirect_stdout(io.StringIO()):
                stats = upscale.run_upscale_pipeline(
                    source_dir=str(source_dir),
                    dest_dir=str(dest_dir),
                    work_dir=str(work_dir),
                    async_upload=True,
                    video_upscaler=fake_upscale_one,
                )

            self.assertEqual(stats, {"total": 2, "done": 0, "skipped": 1, "failed": 1, "uploaded": 0})
            # File yang sudah valid di Drive di-skip dan sumbernya dibersihkan
            self.assertFalse(already_src.exists())
            self.assertTrue((dest_dir / "a_done.mp4").is_file())
            # File gagal tetap dipertahankan di sumber Drive dan tidak membuat file rusak di tujuan
            self.assertTrue(broken_src.exists())
            self.assertFalse((dest_dir / "b_broken.mp4").exists())


if __name__ == "__main__":
    unittest.main()
