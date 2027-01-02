import io
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import video_upscale


class FakePipeProcess:
    def __init__(self, stdout_data=b"", returncode=0, stderr_data=b""):
        self.stdout = io.BytesIO(stdout_data)
        self.stdin = io.BytesIO()
        self.stderr = io.BytesIO(stderr_data)
        self._returncode = returncode
        self.returncode = None
        self.killed = False
        self.written_bytes = b""

    def wait(self, timeout=None):
        self.returncode = self._returncode
        return self.returncode

    def poll(self):
        return self.returncode

    def kill(self):
        self.killed = True
        self.returncode = -9


class RecordingStdin(io.BytesIO):
    def __init__(self, sink):
        super().__init__()
        self._sink = sink

    def write(self, b):
        self._sink.append(bytes(b))
        return super().write(b)


class VideoUpscaleTests(unittest.TestCase):
    def test_needs_upscale_checks_shortest_side_below_720(self):
        self.assertTrue(video_upscale.needs_upscale(640, 360))
        self.assertTrue(video_upscale.needs_upscale(854, 480))
        self.assertTrue(video_upscale.needs_upscale(480, 854))
        self.assertFalse(video_upscale.needs_upscale(1280, 720))
        self.assertFalse(video_upscale.needs_upscale(720, 1280))
        self.assertFalse(video_upscale.needs_upscale(1920, 1080))
        self.assertFalse(video_upscale.needs_upscale(1080, 1920))
        self.assertFalse(video_upscale.needs_upscale(0, 480))

    def test_compute_target_dimensions_preserves_orientation_and_even_sizes(self):
        self.assertEqual(video_upscale.compute_target_dimensions(640, 360), (1280, 720))
        self.assertEqual(video_upscale.compute_target_dimensions(480, 854), (720, 1280))
        self.assertEqual(video_upscale.compute_target_dimensions(1920, 1080), (1280, 720))
        self.assertEqual(video_upscale.compute_target_dimensions(1080, 1920), (720, 1280))
        self.assertEqual(video_upscale.compute_target_dimensions(480, 360), (960, 720))
        w, h = video_upscale.compute_target_dimensions(333, 500)
        self.assertEqual(w, 720)
        self.assertEqual(h % 2, 0)

    def test_ensure_model_weights_downloads_once_and_reuses_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            downloads = []

            def fake_download(url, dst_path):
                downloads.append((url, dst_path))
                Path(dst_path).write_bytes(b"fake-weights")

            first = video_upscale.ensure_model_weights(
                "realesr-general-x4v3",
                cache_dir=tmp,
                downloader=fake_download,
            )
            second = video_upscale.ensure_model_weights(
                "realesr-general-x4v3",
                cache_dir=tmp,
                downloader=fake_download,
            )

            self.assertEqual(first, second)
            self.assertEqual(len(downloads), 1)
            self.assertTrue(downloads[0][0].endswith("realesr-general-x4v3.pth"))
            self.assertTrue(Path(first).is_file())
            self.assertEqual(Path(first).read_bytes(), b"fake-weights")

    def test_ensure_model_weights_rejects_unknown_model(self):
        with self.assertRaises(ValueError):
            video_upscale.ensure_model_weights("unknown-model")

    def test_upscale_video_to_hevc_streams_frames_through_ffmpeg_and_reports_progress(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "lowres.mp4"
            dst = Path(tmp) / "lowres_recode.mp4"
            src.write_bytes(b"input")

            src_w, src_h = 4, 2
            target_w, target_h = 1440, 720
            frame_bytes = src_w * src_h * 3
            raw_stream = b"\x01" * frame_bytes + b"\x02" * frame_bytes + b"\x03" * frame_bytes

            encoded_chunks = []
            commands = []

            class FakeUpscaler:
                def __init__(self):
                    self.calls = []

                def upscale_batch(self, raw_batch, w, h, out_w, out_h, num_frames):
                    self.calls.append((w, h, out_w, out_h, num_frames, len(raw_batch)))
                    return b"\x09" * (num_frames * 6)

            def fake_popen(cmd, **kwargs):
                commands.append(cmd)
                if len(commands) == 1:
                    return FakePipeProcess(stdout_data=raw_stream, returncode=0)
                proc = FakePipeProcess(returncode=0)
                proc.stdin = RecordingStdin(encoded_chunks)
                Path(cmd[-1]).write_bytes(b"hevc-output")
                return proc

            upscaler = FakeUpscaler()
            progress_values = []
            with patch.object(video_upscale.subprocess, "Popen", side_effect=fake_popen):
                ok, error = video_upscale.upscale_video_to_hevc(
                    str(src),
                    str(dst),
                    width=src_w,
                    height=src_h,
                    fps=30.0,
                    duration=0.1,
                    encoder_args=["-c:v", "hevc_nvenc", "-cq", "29"],
                    progress_callback=progress_values.append,
                    frame_upscaler=upscaler,
                    batch_size=2,
                )

            self.assertTrue(ok, error)
            self.assertEqual(error, "")
            self.assertTrue(dst.is_file())
            self.assertEqual(len(commands), 2)
            # Encoder command maps upscaled video from pipe 0 and optional audio from original input 1
            enc_cmd = commands[1]
            self.assertIn(f"{target_w}x{target_h}", enc_cmd)
            self.assertIn("hevc_nvenc", enc_cmd)
            self.assertIn("1:a?", enc_cmd)
            self.assertEqual(
                upscaler.calls,
                [
                    (4, 2, target_w, target_h, 2, 2 * frame_bytes),
                    (4, 2, target_w, target_h, 1, 1 * frame_bytes),
                ],
            )
            self.assertEqual(b"".join(encoded_chunks), b"\x09" * (3 * 6))
            self.assertTrue(progress_values)
            self.assertGreater(progress_values[-1], 0.0)

    def test_upscale_video_to_hevc_serializes_concurrent_calls_with_gpu_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            src1 = Path(tmp) / "a.mp4"
            src2 = Path(tmp) / "b.mp4"
            dst1 = Path(tmp) / "a_recode.mp4"
            dst2 = Path(tmp) / "b_recode.mp4"
            src1.write_bytes(b"1")
            src2.write_bytes(b"2")

            active = [0]
            max_active = [0]
            counter_lock = threading.Lock()
            shared_gpu_lock = threading.Lock()

            class SlowUpscaler:
                def upscale_batch(self, raw_batch, w, h, out_w, out_h, num_frames):
                    with counter_lock:
                        active[0] += 1
                        max_active[0] = max(max_active[0], active[0])
                    time.sleep(0.05)
                    with counter_lock:
                        active[0] -= 1
                    return b"\x00" * (num_frames * 6)

            def fake_popen(cmd, **kwargs):
                if "-f" in cmd and cmd[-1] == "-":
                    return FakePipeProcess(stdout_data=b"\x01" * (4 * 2 * 3), returncode=0)
                Path(cmd[-1]).write_bytes(b"encoded")
                return FakePipeProcess(returncode=0)

            upscaler = SlowUpscaler()
            results = []

            def worker(s, d):
                with patch.object(video_upscale.subprocess, "Popen", side_effect=fake_popen):
                    results.append(
                        video_upscale.upscale_video_to_hevc(
                            str(s),
                            str(d),
                            width=4,
                            height=2,
                            fps=30.0,
                            encoder_args=["-c:v", "hevc_nvenc"],
                            frame_upscaler=upscaler,
                            gpu_lock=shared_gpu_lock,
                        )
                    )

            with patch.object(video_upscale.subprocess, "Popen", side_effect=fake_popen):
                t1 = threading.Thread(
                    target=lambda: results.append(
                        video_upscale.upscale_video_to_hevc(
                            str(src1), str(dst1), 4, 2, 30.0,
                            encoder_args=["-c:v", "hevc_nvenc"],
                            frame_upscaler=upscaler,
                            gpu_lock=shared_gpu_lock,
                        )
                    )
                )
                t2 = threading.Thread(
                    target=lambda: results.append(
                        video_upscale.upscale_video_to_hevc(
                            str(src2), str(dst2), 4, 2, 30.0,
                            encoder_args=["-c:v", "hevc_nvenc"],
                            frame_upscaler=upscaler,
                            gpu_lock=shared_gpu_lock,
                        )
                    )
                )
                t1.start()
                t2.start()
                t1.join()
                t2.join()

            self.assertEqual(max_active[0], 1)
            self.assertEqual(results, [(True, ""), (True, "")])

    def test_upscale_video_to_hevc_cleans_partial_output_on_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "broken.mp4"
            dst = Path(tmp) / "broken_recode.mp4"
            src.write_bytes(b"input")

            class FailingUpscaler:
                def upscale_batch(self, raw_batch, w, h, out_w, out_h, num_frames):
                    raise RuntimeError("CUDA out of memory")

            def fake_popen(cmd, **kwargs):
                if cmd[-1] == "-":
                    return FakePipeProcess(stdout_data=b"\x01" * (4 * 2 * 3), returncode=0)
                Path(cmd[-1]).write_bytes(b"partial")
                return FakePipeProcess(returncode=0)

            with patch.object(video_upscale.subprocess, "Popen", side_effect=fake_popen):
                ok, error = video_upscale.upscale_video_to_hevc(
                    str(src),
                    str(dst),
                    width=4,
                    height=2,
                    fps=30.0,
                    encoder_args=["-c:v", "hevc_nvenc"],
                    frame_upscaler=FailingUpscaler(),
                )

            self.assertFalse(ok)
            self.assertIn("CUDA out of memory", error)
            self.assertFalse(dst.exists())

    def test_classify_upscale_mode_splits_realesrgan_fast_and_none(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("HASILCONVERT_UPSCALE_AI_MAX_SHORT_SIDE", None)
            self.assertEqual(video_upscale.classify_upscale_mode(640, 360), "realesrgan")
            self.assertEqual(video_upscale.classify_upscale_mode(480, 854), "realesrgan")
            self.assertEqual(video_upscale.classify_upscale_mode(540, 960), "realesrgan")
            self.assertEqual(video_upscale.classify_upscale_mode(570, 1014), "realesrgan")
            self.assertEqual(video_upscale.classify_upscale_mode(572, 1016), "fast")
            self.assertEqual(video_upscale.classify_upscale_mode(608, 1080), "fast")
            self.assertEqual(video_upscale.classify_upscale_mode(612, 1080), "fast")
            self.assertEqual(video_upscale.classify_upscale_mode(1278, 718), "fast")
            self.assertIsNone(video_upscale.classify_upscale_mode(720, 1280))
            self.assertIsNone(video_upscale.classify_upscale_mode(1920, 1080))
            self.assertIsNone(video_upscale.classify_upscale_mode(0, 480))

        with patch.dict(os.environ, {"HASILCONVERT_UPSCALE_AI_MAX_SHORT_SIDE": "720"}):
            self.assertEqual(video_upscale.classify_upscale_mode(608, 1080), "realesrgan")
        with patch.dict(os.environ, {"HASILCONVERT_UPSCALE_AI_MAX_SHORT_SIDE": "0"}):
            self.assertEqual(video_upscale.classify_upscale_mode(480, 854), "fast")

    def test_choose_batch_size_scales_with_vram_and_respects_explicit_value(self):
        self.assertEqual(video_upscale.choose_batch_size(480, 854, requested_batch_size=3), 3)
        t4_free = 13 * 1024 * 1024 * 1024
        batch_480 = video_upscale.choose_batch_size(480, 854, free_vram_bytes=t4_free)
        batch_360 = video_upscale.choose_batch_size(360, 640, free_vram_bytes=t4_free)
        batch_low = video_upscale.choose_batch_size(480, 854, free_vram_bytes=512 * 1024 * 1024)
        self.assertGreaterEqual(batch_480, 8)
        self.assertLessEqual(batch_480, video_upscale.DEFAULT_MAX_BATCH_SIZE)
        self.assertEqual(batch_360, video_upscale.DEFAULT_MAX_BATCH_SIZE)
        self.assertEqual(batch_low, 1)

    def test_upscale_video_to_hevc_uses_yuv420p_input_pix_fmt_and_halves_batch_on_oom(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "lowres.mp4"
            dst = Path(tmp) / "lowres_recode.mp4"
            src.write_bytes(b"input")

            src_w, src_h = 4, 2
            frame_bytes = src_w * src_h * 3
            raw_stream = b"".join(bytes([i]) * frame_bytes for i in range(1, 7))  # 6 frames

            commands = []
            encoded_chunks = []

            class YuvOomUpscaler:
                output_pix_fmt = "yuv420p"
                scale = 4

                def __init__(self):
                    self.batch_sizes_seen = []

                def upscale_batch(self, raw_batch, w, h, out_w, out_h, num_frames):
                    self.batch_sizes_seen.append(num_frames)
                    if num_frames > 2:
                        raise RuntimeError("CUDA out of memory")
                    return b"\x10" * (num_frames * 6)

            def fake_popen(cmd, **kwargs):
                commands.append(cmd)
                if cmd[-1] == "-":
                    return FakePipeProcess(stdout_data=raw_stream, returncode=0)
                proc = FakePipeProcess(returncode=0)
                proc.stdin = RecordingStdin(encoded_chunks)
                Path(cmd[-1]).write_bytes(b"hevc-output")
                return proc

            upscaler = YuvOomUpscaler()
            with patch.object(video_upscale.subprocess, "Popen", side_effect=fake_popen):
                ok, error = video_upscale.upscale_video_to_hevc(
                    str(src),
                    str(dst),
                    width=src_w,
                    height=src_h,
                    fps=30.0,
                    duration=0.2,
                    encoder_args=["-c:v", "hevc_nvenc"],
                    frame_upscaler=upscaler,
                    batch_size=4,
                )

            self.assertTrue(ok, error)
            enc_cmd = commands[1]
            raw_idx = enc_cmd.index("rawvideo")
            self.assertEqual(enc_cmd[raw_idx + 1 : raw_idx + 3], ["-pix_fmt", "yuv420p"])
            # Batch 4 kena OOM -> turun bertahap ke 2 (tidak langsung 1) lalu sukses untuk sisa frame
            self.assertEqual(upscaler.batch_sizes_seen[0], 4)
            self.assertEqual(upscaler.batch_sizes_seen[1:], [2, 2, 2])
            self.assertEqual(b"".join(encoded_chunks), b"\x10" * (6 * 6))


if __name__ == "__main__":
    unittest.main()
