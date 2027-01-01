import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import convert


class ConvertTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.folder = Path(self.temporary_directory.name)
        self.source = self.folder / "tiny.mp4"
        self.output = self.folder / "tiny_recode.mp4"
        self.source.write_bytes(b"source video")

    def test_deletes_source_after_valid_small_recode(self):
        def encode(command, **kwargs):
            Path(command[-1]).write_bytes(b"small valid video")
            return 0

        def verify(command, **kwargs):
            if command[0] == "ffprobe":
                return subprocess.CompletedProcess(
                    command, 0, stdout="video\n", stderr=""
                )
            return subprocess.CompletedProcess(command, 0, stdout="", stderr=b"")

        with patch.object(convert, "run_limited", side_effect=encode), patch.object(
            convert.subprocess, "run", side_effect=verify
        ) as run_external:
            convert.convert_ts_to_mp4(str(self.source), cpu_quota=None)

        self.assertFalse(self.source.exists())
        self.assertTrue(self.output.is_file())
        self.assertLess(self.output.stat().st_size, 100 * 1024)
        self.assertEqual(
            [call.args[0][0] for call in run_external.call_args_list],
            ["ffprobe", "ffmpeg"],
        )

    def test_keeps_source_when_recode_has_no_valid_video_stream(self):
        def encode(command, **kwargs):
            Path(command[-1]).write_bytes(b"corrupt output")
            return 0

        def verify(command, **kwargs):
            return subprocess.CompletedProcess(
                command, 1, stdout="", stderr="invalid MP4"
            )

        with patch.object(convert, "run_limited", side_effect=encode), patch.object(
            convert.subprocess, "run", side_effect=verify
        ) as run_external:
            convert.convert_ts_to_mp4(str(self.source), cpu_quota=None)

        self.assertTrue(self.source.exists())
        self.assertTrue(self.output.is_file())
        self.assertEqual(len(run_external.call_args_list), 1)
        self.assertEqual(run_external.call_args_list[0].args[0][0], "ffprobe")

    def test_keeps_source_when_full_decode_fails(self):
        def encode(command, **kwargs):
            Path(command[-1]).write_bytes(b"video stream with damaged frames")
            return 0

        def verify(command, **kwargs):
            if command[0] == "ffprobe":
                return subprocess.CompletedProcess(
                    command, 0, stdout="video\n", stderr=""
                )
            return subprocess.CompletedProcess(
                command, 1, stdout="", stderr=b"decode error"
            )

        with patch.object(convert, "run_limited", side_effect=encode), patch.object(
            convert.subprocess, "run", side_effect=verify
        ) as run_external:
            convert.convert_ts_to_mp4(str(self.source), cpu_quota=None)

        self.assertTrue(self.source.exists())
        self.assertTrue(self.output.is_file())
        self.assertEqual(
            [call.args[0][0] for call in run_external.call_args_list],
            ["ffprobe", "ffmpeg"],
        )

    def test_rerun_removes_source_when_existing_recode_is_valid(self):
        self.output.write_bytes(b"small valid video")

        def verify(command, **kwargs):
            if command[0] == "ffprobe":
                return subprocess.CompletedProcess(
                    command, 0, stdout="video\n", stderr=""
                )
            return subprocess.CompletedProcess(command, 0, stdout="", stderr=b"")

        with patch.object(convert, "run_limited") as encode, patch.object(
            convert.subprocess, "run", side_effect=verify
        ) as run_external:
            convert.convert_all_ts_files(
                str(self.folder), threads=1, cpu_quota=None
            )

        self.assertFalse(self.source.exists())
        self.assertTrue(self.output.is_file())
        encode.assert_not_called()
        self.assertEqual(
            [call.args[0][0] for call in run_external.call_args_list],
            ["ffprobe", "ffmpeg"],
        )

    def test_rerun_reencodes_instead_of_deleting_source_for_invalid_recode(self):
        self.output.write_bytes(b"corrupt old output")
        probe_calls = 0

        def verify(command, **kwargs):
            nonlocal probe_calls
            if command[0] == "ffprobe":
                probe_calls += 1
                if probe_calls == 1:
                    return subprocess.CompletedProcess(
                        command, 1, stdout="", stderr="invalid old output"
                    )
                return subprocess.CompletedProcess(
                    command, 0, stdout="video\n", stderr=""
                )
            return subprocess.CompletedProcess(command, 0, stdout="", stderr=b"")

        def encode(command, **kwargs):
            Path(command[-1]).write_bytes(b"small valid replacement")
            return 0

        with patch.object(convert, "run_limited", side_effect=encode) as encoder, patch.object(
            convert.subprocess, "run", side_effect=verify
        ):
            convert.convert_all_ts_files(
                str(self.folder), threads=1, cpu_quota=None
            )

        self.assertFalse(self.source.exists())
        self.assertEqual(encoder.call_count, 1)
        self.assertEqual(self.output.read_bytes(), b"small valid replacement")

    def test_reports_ffmpeg_progress_for_the_active_video(self):
        bin_directory = self.folder / "bin"
        bin_directory.mkdir()
        ffprobe = bin_directory / "ffprobe"
        ffprobe.write_text(
            "#!/usr/bin/env python3\n"
            "import sys\n"
            "if 'format=duration' in ' '.join(sys.argv):\n"
            "    print('10.0')\n"
            "elif '-select_streams' in sys.argv:\n"
            "    print('video')\n"
            "raise SystemExit(0)\n",
            encoding="utf-8",
        )
        ffprobe.chmod(0o755)
        ffmpeg = bin_directory / "ffmpeg"
        ffmpeg.write_text(
            "#!/usr/bin/env python3\n"
            "import sys\n"
            "if '-progress' in sys.argv:\n"
            "    with open(sys.argv[-1], 'wb') as output:\n"
            "        output.write(b'valid video')\n"
            "    print('out_time_us=5000000', flush=True)\n"
            "    print('progress=continue', flush=True)\n"
            "    print('out_time_us=10000000', flush=True)\n"
            "    print('progress=end', flush=True)\n"
            "raise SystemExit(0)\n",
            encoding="utf-8",
        )
        ffmpeg.chmod(0o755)

        progress_events = []
        with patch.dict(
            "os.environ",
            {"PATH": f"{bin_directory}{os.pathsep}{os.environ['PATH']}"},
        ):
            convert.convert_ts_to_mp4(
                str(self.source), cpu_quota=None, progress_callback=progress_events.append
            )

        self.assertFalse(self.source.exists())
        self.assertEqual(
            [event.percent for event in progress_events if event.status == "progress"],
            [50.0, 99.0],
        )
        self.assertEqual(progress_events[-1].status, "completed")

    def test_gpu_mode_uses_gpu_encoder_and_removes_limits(self):
        recorded = {}

        def encode(command, **kwargs):
            recorded["command"] = command
            recorded["kwargs"] = kwargs
            Path(command[-1]).write_bytes(b"gpu encoded video")
            return 0

        def verify(command, **kwargs):
            if command[0] == "ffprobe":
                return subprocess.CompletedProcess(
                    command, 0, stdout="video\n", stderr=""
                )
            return subprocess.CompletedProcess(command, 0, stdout="", stderr=b"")

        gpu_info = {"backend": "nvenc", "encoder": "hevc_nvenc"}
        with patch.object(convert, "detect_gpu", return_value=gpu_info), patch.object(
            convert, "run_limited", side_effect=encode
        ), patch.object(convert.subprocess, "run", side_effect=verify):
            self.assertEqual(convert.default_threads(), 0)
            self.assertIsNone(convert.default_cpu_quota())
            convert.convert_all_ts_files(
                str(self.folder), threads=1, pause=10, cpu_quota=80
            )

        self.assertFalse(self.source.exists())
        self.assertTrue(self.output.is_file())
        self.assertIn("hevc_nvenc", recorded["command"])
        self.assertNotIn("libx265", recorded["command"])
        self.assertNotIn("-threads", recorded["command"])
        self.assertNotIn("-x265-params", recorded["command"])
        self.assertIsNone(recorded["kwargs"]["cpu_quota"])
        self.assertFalse(recorded["kwargs"]["low_priority"])

    def test_convert_detects_nvenc_when_nvidia_smi_and_encoder_exist(self):
        def fake_which(name):
            if name in ("nvidia-smi", "ffmpeg"):
                return f"/usr/bin/{name}"
            return None

        def fake_run(cmd, **kwargs):
            if "nvidia-smi" in cmd[0]:
                return subprocess.CompletedProcess(
                    cmd, 0, stdout="GPU 0: NVIDIA T4\n", stderr=""
                )
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout=" V..... hevc_nvenc NVIDIA NVENC hevc encoder\n",
                stderr="",
            )

        with patch.object(convert.shutil, "which", side_effect=fake_which), patch.object(
            convert.subprocess, "run", side_effect=fake_run
        ):
            detected = convert.detect_gpu()

        self.assertEqual(detected, {"backend": "nvenc", "encoder": "hevc_nvenc"})

    def test_convert3_gpu_mode_uses_h264_nvenc_without_limits(self):
        import convert3

        recorded = {}

        def encode(command, **kwargs):
            recorded["command"] = command
            recorded["kwargs"] = kwargs
            Path(command[-1]).write_bytes(b"x" * (120 * 1024))
            return 0

        def verify(command, **kwargs):
            return subprocess.CompletedProcess(command, 0, stdout="", stderr=b"")

        gpu_info = {"backend": "nvenc", "encoder": "h264_nvenc"}
        with patch.object(convert3, "detect_gpu", return_value=gpu_info), patch.object(
            convert3, "run_limited", side_effect=encode
        ), patch.object(convert3.subprocess, "run", side_effect=verify):
            convert3.convert_ts_to_mp4(str(self.source), threads=1, cpu_quota=80)

        self.assertFalse(self.source.exists())
        self.assertIn("h264_nvenc", recorded["command"])
        self.assertNotIn("libx264", recorded["command"])
        self.assertNotIn("-threads", recorded["command"])
        self.assertIsNone(recorded["kwargs"]["cpu_quota"])
        self.assertFalse(recorded["kwargs"]["low_priority"])

    def test_nvenc_falls_back_when_full_cuda_fails_and_runs_parallel_workers(self):
        second_source = self.folder / "second.mp4"
        second_source.write_bytes(b"second video")
        commands = []

        def encode(command, **kwargs):
            commands.append(command)
            if "-hwaccel_output_format" in command:
                return 1
            Path(command[-1]).write_bytes(b"fallback nvenc video")
            return 0

        def verify(command, **kwargs):
            if command[0] == "ffprobe":
                return subprocess.CompletedProcess(
                    command, 0, stdout="video\n", stderr=""
                )
            return subprocess.CompletedProcess(command, 0, stdout="", stderr=b"")

        gpu_info = {"backend": "nvenc", "encoder": "hevc_nvenc"}
        with patch.object(convert, "detect_gpu", return_value=gpu_info), patch.object(
            convert, "_has_scale_cuda", return_value=True
        ), patch.object(
            convert, "run_limited", side_effect=encode
        ), patch.object(convert.subprocess, "run", side_effect=verify):
            convert.convert_all_ts_files(str(self.folder))

        self.assertFalse(self.source.exists())
        self.assertFalse(second_source.exists())
        self.assertTrue(any("scale_cuda=-2:720" in cmd for cmd in commands))
        self.assertTrue(any("scale=-2:720" in cmd for cmd in commands))

    def test_skips_and_removes_recode_when_not_30_percent_smaller(self):
        self.source.write_bytes(b"a" * 10000)

        def encode(command, **kwargs):
            Path(command[-1]).write_bytes(b"b" * 8000)
            return 0

        def verify(command, **kwargs):
            if any("ffprobe" in part for part in command):
                return subprocess.CompletedProcess(
                    command, 0, stdout="video\n", stderr=""
                )
            return subprocess.CompletedProcess(command, 0, stdout="", stderr=b"")

        events = []
        with patch.object(convert, "detect_gpu", return_value=None), patch.object(
            convert, "run_limited", side_effect=encode
        ), patch.object(convert.subprocess, "run", side_effect=verify):
            result = convert.convert_ts_to_mp4(
                str(self.source), cpu_quota=None, progress_callback=events.append
            )

        self.assertTrue(result)
        self.assertTrue(self.source.exists())
        self.assertFalse(self.output.exists())
        self.assertEqual(events[-1].status, "skipped")

    def test_skips_before_full_encode_when_sample_predicts_less_than_30_percent_savings(self):
        self.source.write_bytes(b"a" * 1_000_000)
        encode_calls = []

        def encode(command, **kwargs):
            encode_calls.append(command)
            Path(command[-1]).write_bytes(b"b" * 40_000)
            return 0

        events = []
        with patch.object(convert, "detect_gpu", return_value=None), patch.object(
            convert, "get_video_duration", return_value=100.0
        ), patch.object(
            convert, "run_limited", side_effect=encode
        ):
            result = convert.convert_ts_to_mp4(
                str(self.source), cpu_quota=None, progress_callback=events.append
            )

        self.assertTrue(result)
        self.assertEqual(len(encode_calls), 1)
        self.assertIn("-t", encode_calls[0])
        self.assertTrue(self.source.exists())
        self.assertFalse(self.output.exists())
        self.assertEqual(events[-1].status, "skipped")

    def test_colab_cpu_mode_removes_all_cpu_and_thread_limits(self):
        recorded = {}

        def encode(command, **kwargs):
            recorded["command"] = command
            recorded["kwargs"] = kwargs
            Path(command[-1]).write_bytes(b"colab cpu video")
            return 0

        def verify(command, **kwargs):
            if any("ffprobe" in part for part in command):
                return subprocess.CompletedProcess(
                    command, 0, stdout="video\n", stderr=""
                )
            return subprocess.CompletedProcess(command, 0, stdout="", stderr=b"")

        with patch.dict(os.environ, {"COLAB_RELEASE_TAG": "release-2026"}), patch.object(
            convert, "detect_gpu", return_value=None
        ), patch.object(convert, "run_limited", side_effect=encode), patch.object(
            convert.subprocess, "run", side_effect=verify
        ):
            self.assertEqual(convert.default_threads(), 0)
            self.assertIsNone(convert.default_cpu_quota())
            convert.convert_all_ts_files(
                str(self.folder), threads=1, pause=10, cpu_quota=80
            )

        self.assertFalse(self.source.exists())
        self.assertIn("libx265", recorded["command"])
        self.assertNotIn("-threads", recorded["command"])
        self.assertIn("log-level=error", recorded["command"])
        self.assertIsNone(recorded["kwargs"]["cpu_quota"])
        self.assertFalse(recorded["kwargs"]["low_priority"])

    def test_portrait_video_at_or_above_720p_scales_by_shortest_side_720(self):
        recorded = {}

        def encode(command, **kwargs):
            recorded["command"] = command
            Path(command[-1]).write_bytes(b"small")
            return 0

        def verify(command, **kwargs):
            if command[0] == "ffprobe":
                if "-of" in command and "json" in command:
                    return subprocess.CompletedProcess(
                        command,
                        0,
                        stdout='{"streams":[{"width":1080,"height":1920,"avg_frame_rate":"30/1"}]}',
                        stderr="",
                    )
                return subprocess.CompletedProcess(
                    command, 0, stdout="video\n", stderr=""
                )
            return subprocess.CompletedProcess(command, 0, stdout="", stderr=b"")

        gpu_info = {"backend": "nvenc", "encoder": "hevc_nvenc"}
        with patch.object(convert, "detect_gpu", return_value=gpu_info), patch.object(
            convert, "_has_scale_cuda", return_value=True
        ), patch.object(
            convert, "run_limited", side_effect=encode
        ), patch.object(convert.subprocess, "run", side_effect=verify):
            ok = convert.convert_ts_to_mp4(str(self.source), cpu_quota=None)

        self.assertTrue(ok)
        self.assertIn("scale_cuda=720:-2", recorded["command"])
        self.assertNotIn("scale_cuda=-2:720", recorded["command"])

    def test_colab_gpu_upscales_video_below_720p_and_bypasses_30_percent_limit(self):
        self.source.write_bytes(b"a" * 5000)
        upscale_calls = []

        def fake_upscale(input_path, output_path, width, height, **kwargs):
            upscale_calls.append((width, height, kwargs.get("model_name"), kwargs.get("encoder_args")))
            # Output sengaja lebih besar dari sumber untuk memastikan cek 30% dilewati
            Path(output_path).write_bytes(b"u" * 9000)
            return True, ""

        def verify(command, **kwargs):
            if command[0] == "ffprobe":
                if "-of" in command and "json" in command:
                    return subprocess.CompletedProcess(
                        command,
                        0,
                        stdout='{"streams":[{"width":480,"height":854,"avg_frame_rate":"30/1"}]}',
                        stderr="",
                    )
                return subprocess.CompletedProcess(command, 0, stdout="video\n", stderr="")
            return subprocess.CompletedProcess(command, 0, stdout="", stderr=b"")

        events = []
        gpu_info = {"backend": "nvenc", "encoder": "hevc_nvenc"}
        with patch.dict(os.environ, {"COLAB_GPU": "1"}), patch.object(
            convert, "detect_gpu", return_value=gpu_info
        ), patch.object(
            convert.video_upscale, "upscale_video_to_hevc", side_effect=fake_upscale
        ), patch.object(
            convert, "run_limited"
        ) as run_limited_mock, patch.object(
            convert.subprocess, "run", side_effect=verify
        ):
            ok = convert.convert_ts_to_mp4(
                str(self.source), cpu_quota=None, progress_callback=events.append
            )

        self.assertTrue(ok)
        self.assertEqual(len(upscale_calls), 1)
        self.assertEqual(upscale_calls[0][:3], (480, 854, "realesr-general-x4v3"))
        self.assertIn("hevc_nvenc", upscale_calls[0][3])
        run_limited_mock.assert_not_called()
        self.assertFalse(self.source.exists())
        self.assertTrue(self.output.is_file())
        self.assertEqual(events[-1].status, "completed")
        self.assertEqual(events[-1].operation, "Upscale 480x854->720x1280")
        self.assertTrue(
            any(
                e.status == "progress" and e.operation == "Upscale 480x854->720x1280"
                for e in events
            )
        )

    def test_colab_gpu_upscale_failure_marks_failed_and_preserves_source_without_fallback(self):
        self.source.write_bytes(b"a" * 5000)

        def verify(command, **kwargs):
            if command[0] == "ffprobe" and "-of" in command and "json" in command:
                return subprocess.CompletedProcess(
                    command,
                    0,
                    stdout='{"streams":[{"width":640,"height":360,"avg_frame_rate":"25/1"}]}',
                    stderr="",
                )
            return subprocess.CompletedProcess(command, 0, stdout="", stderr=b"")

        events = []
        gpu_info = {"backend": "nvenc", "encoder": "hevc_nvenc"}
        with patch.dict(os.environ, {"COLAB_GPU": "1"}), patch.object(
            convert, "detect_gpu", return_value=gpu_info
        ), patch.object(
            convert.video_upscale,
            "upscale_video_to_hevc",
            return_value=(False, "CUDA OOM"),
        ), patch.object(
            convert, "run_limited"
        ) as run_limited_mock, patch.object(
            convert.subprocess, "run", side_effect=verify
        ):
            ok = convert.convert_ts_to_mp4(
                str(self.source), cpu_quota=None, progress_callback=events.append
            )

        self.assertFalse(ok)
        run_limited_mock.assert_not_called()
        self.assertTrue(self.source.exists())
        self.assertFalse(self.output.exists())
        self.assertEqual(events[-1].status, "failed")

    def test_non_colab_gpu_does_not_invoke_realesrgan_upscale(self):
        def encode(command, **kwargs):
            Path(command[-1]).write_bytes(b"encoded")
            return 0

        def verify(command, **kwargs):
            if command[0] == "ffprobe":
                if "-of" in command and "json" in command:
                    return subprocess.CompletedProcess(
                        command,
                        0,
                        stdout='{"streams":[{"width":640,"height":360,"avg_frame_rate":"30/1"}]}',
                        stderr="",
                    )
                return subprocess.CompletedProcess(command, 0, stdout="video\n", stderr="")
            return subprocess.CompletedProcess(command, 0, stdout="", stderr=b"")

        gpu_info = {"backend": "nvenc", "encoder": "hevc_nvenc"}
        with patch.dict(os.environ, {}, clear=True), patch.object(
            convert, "detect_gpu", return_value=gpu_info
        ), patch.object(
            convert.video_upscale, "upscale_video_to_hevc"
        ) as upscale_mock, patch.object(
            convert, "run_limited", side_effect=encode
        ) as run_limited_mock, patch.object(
            convert.subprocess, "run", side_effect=verify
        ):
            ok = convert.convert_ts_to_mp4(str(self.source), cpu_quota=None)

        self.assertTrue(ok)
        upscale_mock.assert_not_called()
        self.assertEqual(run_limited_mock.call_count, 1)


if __name__ == "__main__":
    unittest.main()
