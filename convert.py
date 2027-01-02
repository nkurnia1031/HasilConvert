import argparse
import glob
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from typing import Callable, Optional

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

import video_upscale

try:
    from media_progress import ProgressCallback, emit_progress
except ModuleNotFoundError:
    ProgressCallback = Callable[..., None]

    def emit_progress(progress_callback, *args, **kwargs):
        return None

VIDEO_EXT = (".mp4", ".avi", ".mov", ".wmv", ".mkv", ".ts", ".m4v")
IS_WINDOWS = os.name == "nt"

# Default bawaan (c7i-flex.large, 2 vCPU): 1 thread, 80% dari satu core (~40% total)
DEFAULT_THREADS = 1
DEFAULT_CPU_QUOTA = 80
MAX_CONCURRENT_UPSCALE_JOBS = 1
_STREAM_INFO_UNSET = object()


def _with_sudo(cmd):
    if not IS_WINDOWS and hasattr(os, "geteuid") and os.geteuid() != 0:
        sudo = shutil.which("sudo")
        if sudo:
            return [sudo] + cmd
    return cmd


def _ensure_dependencies():
    required = ("ffmpeg", "ffprobe")
    missing = [tool for tool in required if not shutil.which(tool)]
    if not missing:
        return True

    if shutil.which("apt-get"):
        print(f"Dependensi belum terpasang ({', '.join(missing)}). Menjalankan instalasi (ffmpeg)...")
        subprocess.run(_with_sudo(["apt-get", "update"]))
        return subprocess.run(_with_sudo(["apt-get", "install", "-y", "ffmpeg"])).returncode == 0
    for mgr, cmd in (
        ("dnf", ["dnf", "install", "-y", "ffmpeg"]),
        ("yum", ["yum", "install", "-y", "ffmpeg"]),
        ("pacman", ["pacman", "-S", "--noconfirm", "ffmpeg"]),
        ("apk", ["apk", "add", "ffmpeg"]),
        ("brew", ["brew", "install", "ffmpeg"]),
        ("choco", ["choco", "install", "-y", "ffmpeg"]),
    ):
        if shutil.which(mgr):
            full_cmd = cmd if mgr in ("brew", "choco") else _with_sudo(cmd)
            return subprocess.run(full_cmd).returncode == 0
    print(f"Dependensi belum terpasang ({', '.join(missing)}), dan package manager tidak ditemukan.")
    return False


def _has_nvidia_gpu():
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        return False
    try:
        result = subprocess.run(
            [nvidia_smi, "-L"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=5,
        )
        return result.returncode == 0 and bool(result.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        return False


def _find_vaapi_device():
    if IS_WINDOWS:
        return None
    if os.path.exists("/dev/dri/renderD128"):
        return "/dev/dri/renderD128"
    devices = sorted(glob.glob("/dev/dri/renderD*"))
    return devices[0] if devices else None


def _get_ffmpeg_encoders():
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return set()
    try:
        result = subprocess.run(
            [ffmpeg, "-hide_banner", "-encoders"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return set()
    if result.returncode != 0:
        return set()
    encoders = set()
    for line in result.stdout.splitlines():
        parts = line.strip().split()
        if len(parts) >= 2 and parts[0].startswith("V"):
            encoders.add(parts[1])
    return encoders


def _can_encode_with_lavfi(encoder):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return False
    try:
        result = subprocess.run(
            [
                ffmpeg, "-v", "error", "-f", "lavfi",
                "-i", "color=c=black:s=256x256:d=0.1",
                "-frames:v", "1", "-c:v", encoder, "-f", "null", "-",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=10,
        )
        return result.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def detect_gpu():
    nvidia = _has_nvidia_gpu()
    vaapi_device = _find_vaapi_device()
    is_macos = sys.platform == "darwin"

    if not nvidia and not vaapi_device and not is_macos and not IS_WINDOWS:
        return None

    encoders = _get_ffmpeg_encoders()
    if not encoders:
        return None

    if nvidia and "hevc_nvenc" in encoders:
        return {"backend": "nvenc", "encoder": "hevc_nvenc"}
    if is_macos and "hevc_videotoolbox" in encoders:
        return {"backend": "videotoolbox", "encoder": "hevc_videotoolbox"}
    if vaapi_device and "hevc_vaapi" in encoders:
        return {"backend": "vaapi", "encoder": "hevc_vaapi", "device": vaapi_device}
    if (vaapi_device or IS_WINDOWS) and "hevc_qsv" in encoders and _can_encode_with_lavfi("hevc_qsv"):
        return {"backend": "qsv", "encoder": "hevc_qsv"}
    if IS_WINDOWS and "hevc_amf" in encoders and _can_encode_with_lavfi("hevc_amf"):
        return {"backend": "amf", "encoder": "hevc_amf"}
    return None


def _has_scale_cuda():
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return False
    try:
        result = subprocess.run(
            [ffmpeg, "-hide_banner", "-filters"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=5,
        )
        return result.returncode == 0 and "scale_cuda" in result.stdout
    except (OSError, subprocess.SubprocessError):
        return False


def _nvenc_hevc_opts(encoder="hevc_nvenc"):
    return [
        "-c:v", encoder, "-preset", "p7", "-tune", "hq",
        "-rc", "vbr", "-cq", "29", "-b:v", "0",
        "-multipass", "fullres", "-rc-lookahead", "32",
        "-spatial-aq", "1", "-temporal-aq", "1", "-aq-strength", "8",
        "-bf", "3", "-b_ref_mode", "middle",
        "-tag:v", "hvc1", "-movflags", "+faststart",
    ]


def _scale_filter_expr(width=None, height=None, cuda=False,
                       target_short_side=video_upscale.TARGET_SHORT_SIDE):
    prefix = "scale_cuda" if cuda else "scale"
    if width and height and height > width:
        return f"{prefix}={target_short_side}:-2"
    return f"{prefix}=-2:{target_short_side}"


def _build_gpu_video_args(gpu_info, cuda_mode="full", width=None, height=None):
    backend = gpu_info["backend"]
    encoder = gpu_info["encoder"]
    scale_cpu = _scale_filter_expr(width, height, cuda=False)
    scale_gpu = _scale_filter_expr(width, height, cuda=True)
    if backend == "nvenc":
        nvenc_opts = _nvenc_hevc_opts(encoder)
        if cuda_mode == "full":
            return (
                ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"],
                ["-vf", scale_gpu, *nvenc_opts],
            )
        if cuda_mode == "nvdec":
            return (
                ["-hwaccel", "cuda"],
                [*nvenc_opts, "-vf", scale_cpu],
            )
        return ([], [*nvenc_opts, "-vf", scale_cpu])
    if backend == "vaapi":
        device = gpu_info.get("device", "/dev/dri/renderD128")
        return ["-vaapi_device", device], ["-vf", f"{scale_cpu},format=nv12,hwupload", "-c:v", encoder, "-qp", "23"]
    if backend == "qsv":
        return [], ["-c:v", encoder, "-preset", "veryfast", "-global_quality", "23", "-vf", scale_cpu]
    if backend == "amf":
        return [], ["-c:v", encoder, "-quality", "speed", "-qp_i", "23", "-qp_p", "23", "-vf", scale_cpu]
    if backend == "videotoolbox":
        return [], ["-c:v", encoder, "-q:v", "65", "-vf", scale_cpu]
    raise ValueError(f"Unsupported GPU backend: {backend}")


def _is_colab():
    return bool(
        os.environ.get("COLAB_RELEASE_TAG")
        or os.environ.get("COLAB_GPU")
        or "google.colab" in sys.modules
    )


def default_threads():
    if detect_gpu() or _is_colab():
        return 0
    return DEFAULT_THREADS


def default_cpu_quota():
    if detect_gpu() or _is_colab():
        return None
    return DEFAULT_CPU_QUOTA


def low_priority_kwargs():
    """Jalankan ffmpeg dengan prioritas rendah supaya sistem tetap responsif."""
    if IS_WINDOWS:
        return {"creationflags": subprocess.BELOW_NORMAL_PRIORITY_CLASS}
    return {"preexec_fn": lambda: os.nice(15)}


def low_priority_command(cmd):
    """Lower process priority without using preexec_fn in the live UI process."""
    if IS_WINDOWS:
        return cmd, low_priority_kwargs()
    nice = shutil.which("nice")
    if nice:
        return [nice, "-n", "15"] + cmd, {}
    return cmd, {}


def is_root():
    return not IS_WINDOWS and os.geteuid() == 0


def run_limited(
    cmd,
    cpu_quota=None,
    threads=1,
    progress_callback: Optional[Callable[[float], None]] = None,
    low_priority=True,
):
    """
    Jalankan cmd dengan batas CPU (cpu_quota = persen dari SATU core,
    sama seperti systemd CPUQuota / cpulimit; 80 = 0.8 core).

    - root + systemd : batas keras lewat cgroup (systemd-run --scope)
    - non-root (Linux/macOS): duty cycle SIGSTOP/SIGCONT (perkiraan, tanpa root)
    - Windows / tanpa quota : tanpa batas selain thread + prioritas
    Return: returncode.
    """
    kwargs = low_priority_kwargs() if low_priority else {}
    if progress_callback is None and getattr(sys.stderr, "name", None) == os.devnull:
        kwargs["stdout"] = subprocess.DEVNULL
        kwargs["stderr"] = subprocess.DEVNULL

    if progress_callback is not None:
        if cpu_quota and is_root() and shutil.which("systemd-run"):
            cmd = [
                "systemd-run", "--scope", "--quiet", "-p",
                f"CPUQuota={cpu_quota}%", "-p", "Nice=15",
            ] + cmd
            cpu_quota = None
            kwargs = {}
        elif cpu_quota and IS_WINDOWS:
            print("Peringatan: --cpu-quota tidak didukung di Windows, diabaikan.")
            cpu_quota = None
        elif low_priority and not IS_WINDOWS:
            cmd, kwargs = low_priority_command(cmd)

        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            **kwargs,
        )
        callback_errors = []
        stderr_lines = []

        def read_stderr():
            stderr_lines.extend(process.stderr)

        def read_progress():
            fields = {}
            for line in process.stdout:
                key, separator, value = line.strip().partition("=")
                if not separator:
                    continue
                fields[key] = value
                if key != "progress":
                    continue

                try:
                    if "out_time_us" in fields:
                        seconds = int(fields["out_time_us"]) / 1_000_000
                    elif "out_time_ms" in fields:
                        seconds = int(fields["out_time_ms"]) / 1_000_000
                    else:
                        hours, minutes, remainder = fields["out_time"].split(":")
                        seconds = (
                            int(hours) * 3600
                            + int(minutes) * 60
                            + float(remainder)
                        )
                except (KeyError, TypeError, ValueError):
                    fields.clear()
                    continue
                try:
                    progress_callback(seconds)
                except Exception as error:
                    callback_errors.append(error)
                fields.clear()

        progress_reader = threading.Thread(target=read_progress, daemon=True)
        stderr_reader = threading.Thread(target=read_stderr, daemon=True)
        progress_reader.start()
        stderr_reader.start()

        try:
            duty = (
                min(1.0, cpu_quota / (100.0 * max(1, threads)))
                if cpu_quota
                else 1.0
            )
            if duty >= 1.0:
                process.wait()
            else:
                slice_s = 0.5
                while process.poll() is None:
                    try:
                        process.wait(timeout=slice_s * duty)
                        break
                    except subprocess.TimeoutExpired:
                        if process.poll() is not None:
                            break
                    process.send_signal(signal.SIGSTOP)
                    try:
                        time.sleep(slice_s * (1 - duty))
                    finally:
                        if process.poll() is None:
                            process.send_signal(signal.SIGCONT)
                process.wait()
        finally:
            if process.poll() is None:
                try:
                    process.send_signal(signal.SIGCONT)
                except Exception:
                    pass
                process.kill()
                process.wait()
            progress_reader.join()
            stderr_reader.join()
            process.stdout.close()
            process.stderr.close()

        if process.returncode != 0 and stderr_lines:
            error_output = "".join(stderr_lines)
            print(error_output, end="" if error_output.endswith("\n") else "\n")
        if callback_errors:
            print(f"Peringatan: pembaruan progres gagal: {callback_errors[0]}")
        return process.returncode

    if not cpu_quota:
        return subprocess.run(cmd, **kwargs).returncode

    if is_root() and shutil.which("systemd-run"):
        wrapped = ["systemd-run", "--scope", "--quiet",
                   "-p", f"CPUQuota={cpu_quota}%"] + cmd
        return subprocess.run(wrapped, **kwargs).returncode

    if IS_WINDOWS:
        print("Peringatan: --cpu-quota tidak didukung di Windows, diabaikan.")
        return subprocess.run(cmd, **kwargs).returncode

    # Duty cycle: jalan sebentar, di-pause sebentar, berulang.
    duty = min(1.0, cpu_quota / (100.0 * max(1, threads)))
    if duty >= 1.0:
        return subprocess.run(cmd, **kwargs).returncode

    slice_s = 0.5
    p = subprocess.Popen(cmd, **kwargs)
    try:
        while True:
            try:
                p.wait(timeout=slice_s * duty)
                break
            except subprocess.TimeoutExpired:
                pass
            p.send_signal(signal.SIGSTOP)
            time.sleep(slice_s * (1 - duty))
            p.send_signal(signal.SIGCONT)
    finally:
        # Pastikan ffmpeg tidak tertinggal dalam keadaan ter-pause
        if p.poll() is None:
            try:
                p.send_signal(signal.SIGCONT)
            except Exception:
                pass
            p.kill()
            p.wait()
    return p.returncode


def verify_mp4_file(mp4_file, threads=1, progress_mode=False, low_priority=True, use_nvdec=False):
    if not os.path.isfile(mp4_file) or os.path.getsize(mp4_file) == 0:
        return False, "file recode tidak ada atau kosong"

    probe_command = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=codec_type", "-of", "csv=p=0",
        mp4_file,
    ]
    if not low_priority:
        probe_kwargs = {}
    elif progress_mode:
        probe_command, probe_kwargs = low_priority_command(probe_command)
    else:
        probe_kwargs = low_priority_kwargs()
    probe = subprocess.run(
        probe_command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        **probe_kwargs,
    )
    if probe.returncode != 0 or "video" not in probe.stdout.splitlines():
        detail = probe.stderr.strip() or "stream video tidak ditemukan"
        return False, detail

    def _run_decode_check(nvdec):
        check_command = ["ffmpeg", "-v", "error", "-xerror", "-nostdin"]
        if nvdec:
            check_command.extend(["-hwaccel", "cuda"])
        elif threads and threads > 0:
            check_command.extend(["-threads", str(threads)])
        check_command.extend(["-i", mp4_file, "-f", "null", "-"])
        if not low_priority:
            check_kwargs = {}
        elif progress_mode:
            check_command, check_kwargs = low_priority_command(check_command)
        else:
            check_kwargs = low_priority_kwargs()
        return subprocess.run(
            check_command,
            stderr=subprocess.PIPE,
            **check_kwargs,
        )

    check = _run_decode_check(use_nvdec)
    if check.returncode != 0 and use_nvdec:
        check = _run_decode_check(False)

    if check.returncode != 0:
        detail = check.stderr.decode("utf-8", errors="replace").strip()
        return False, detail or f"decode gagal (ffmpeg code {check.returncode})"

    return True, ""


def get_video_duration(video_file, low_priority=True):
    base_cmd = [
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", video_file,
    ]
    if low_priority:
        probe_command, probe_kwargs = low_priority_command(base_cmd)
    else:
        probe_command, probe_kwargs = base_cmd, {}
    probe = subprocess.run(
        probe_command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        **probe_kwargs,
    )
    if probe.returncode != 0:
        return None
    try:
        duration = float(probe.stdout.strip())
    except ValueError:
        return None
    return duration if duration > 0 else None


def _parse_frame_rate(raw_rate):
    if not raw_rate or raw_rate in ("0/0", "N/A"):
        return None
    if "/" in raw_rate:
        num_str, den_str = raw_rate.split("/", 1)
        try:
            num = float(num_str)
            den = float(den_str)
            if den > 0 and num > 0:
                return num / den
        except ValueError:
            return None
        return None
    try:
        value = float(raw_rate)
        return value if value > 0 else None
    except ValueError:
        return None


def probe_video_stream(video_file, low_priority=True):
    base_cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries",
        "stream=width,height,r_frame_rate,avg_frame_rate:stream_tags=rotate:stream_side_data=rotation",
        "-of", "json", video_file,
    ]
    if low_priority:
        probe_command, probe_kwargs = low_priority_command(base_cmd)
    else:
        probe_command, probe_kwargs = base_cmd, {}
    try:
        probe = subprocess.run(
            probe_command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            **probe_kwargs,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if probe.returncode != 0 or not probe.stdout:
        return None
    try:
        payload = json.loads(probe.stdout)
    except ValueError:
        return None
    streams = payload.get("streams") or []
    if not streams:
        return None
    stream = streams[0]
    try:
        width = int(stream.get("width") or 0)
        height = int(stream.get("height") or 0)
    except (TypeError, ValueError):
        return None
    if width <= 0 or height <= 0:
        return None

    rotation = 0
    tags = stream.get("tags") or {}
    if "rotate" in tags:
        try:
            rotation = int(float(tags["rotate"]))
        except (TypeError, ValueError):
            rotation = 0
    for side in stream.get("side_data_list") or []:
        if "rotation" in side:
            try:
                rotation = int(float(side["rotation"]))
                break
            except (TypeError, ValueError):
                pass
    if abs(rotation) % 180 == 90:
        width, height = height, width

    fps = (
        _parse_frame_rate(stream.get("avg_frame_rate"))
        or _parse_frame_rate(stream.get("r_frame_rate"))
    )
    return {"width": width, "height": height, "fps": fps}


def should_use_realesrgan(gpu_info, upscale=None):
    if upscale is False:
        return False
    env_flag = os.environ.get("HASILCONVERT_UPSCALE", "").strip().lower()
    if upscale is None and env_flag in ("0", "false", "no", "off"):
        return False
    has_cuda_gpu = bool(gpu_info and gpu_info.get("backend") == "nvenc")
    if upscale is True or (upscale is None and env_flag in ("1", "true", "yes", "on")):
        return has_cuda_gpu
    return has_cuda_gpu and _is_colab()


def find_video_files(source_folder):
    video_paths = []
    for root, dirs, files in os.walk(source_folder):
        dirs.sort()
        for filename in sorted(files):
            if filename.lower().endswith(VIDEO_EXT):
                video_paths.append(os.path.join(root, filename))
    return video_paths


def convert_ts_to_mp4(ts_file, suffix="recode", threads=None, cpu_quota=None,
                      progress_callback: Optional[ProgressCallback] = None,
                      gpu=None, upscale=None, upscale_model=None,
                      stream_info=_STREAM_INFO_UNSET):
    gpu_info = detect_gpu() if gpu is None else (gpu or None)
    use_gpu = bool(gpu_info)
    if use_gpu or _is_colab():
        threads = 0
        cpu_quota = None
        low_priority = False
    else:
        threads = threads if threads is not None else default_threads()
        low_priority = True

    emit_progress(progress_callback, ts_file, "video", "started", percent=0)
    try:
        base_name, _ = os.path.splitext(ts_file)
        mp4_file = f"{base_name}_{suffix}.mp4"

        # Bersihkan sumber tertinggal bila hasil recode dari proses sebelumnya valid.
        if os.path.isfile(mp4_file):
            valid, reason = verify_mp4_file(
                mp4_file,
                threads,
                progress_mode=progress_callback is not None,
                low_priority=low_priority,
            )
            if valid:
                os.remove(ts_file)
                print(f"File {ts_file} dihapus; recode valid sudah ada: {mp4_file}.")
                emit_progress(progress_callback, ts_file, "video", "completed", percent=100)
                return True
            print(f"Recode yang ada tidak valid ({reason}); mencoba ulang: {mp4_file}")

        use_nvenc = use_gpu and gpu_info["backend"] == "nvenc"
        source_size = os.path.getsize(ts_file)
        duration = None
        if progress_callback is not None or source_size > 1024:
            duration = get_video_duration(ts_file, low_priority=low_priority)

        if stream_info is _STREAM_INFO_UNSET:
            stream_info = None
            if source_size > 1024 or use_gpu or progress_callback is not None:
                stream_info = probe_video_stream(ts_file, low_priority=low_priority)
        src_width = stream_info["width"] if stream_info else None
        src_height = stream_info["height"] if stream_info else None
        src_fps = stream_info["fps"] if stream_info else None

        upscale_mode = (
            video_upscale.classify_upscale_mode(src_width, src_height)
            if should_use_realesrgan(gpu_info, upscale=upscale)
            else None
        )

        if upscale_mode == "realesrgan":
            resolved_model = (
                upscale_model
                or os.environ.get("HASILCONVERT_UPSCALE_MODEL", "").strip()
                or video_upscale.DEFAULT_UPSCALE_MODEL
            )
            target_w, target_h = video_upscale.compute_target_dimensions(src_width, src_height)
            upscale_op = f"Upscale {src_width}x{src_height}->{target_w}x{target_h}"
            print(
                f"Upscale Real-ESRGAN ({resolved_model}): "
                f"{src_width}x{src_height} -> {target_w}x{target_h}"
            )
            emit_progress(
                progress_callback,
                ts_file,
                "video",
                "progress",
                percent=0.0,
                operation=upscale_op,
            )

            def report_upscale_percent(percent):
                emit_progress(
                    progress_callback,
                    ts_file,
                    "video",
                    "progress",
                    percent=percent,
                    operation=upscale_op,
                )

            ok, err = video_upscale.upscale_video_to_hevc(
                ts_file,
                mp4_file,
                width=src_width,
                height=src_height,
                fps=src_fps,
                duration=duration,
                model_name=resolved_model,
                encoder_args=_nvenc_hevc_opts(gpu_info["encoder"]),
                progress_callback=report_upscale_percent if progress_callback is not None else None,
            )
            if not ok:
                print(f"Gagal upscale Real-ESRGAN {ts_file}: {err}")
                emit_progress(
                    progress_callback, ts_file, "video", "failed", percent=100, operation=upscale_op
                )
                return False

            valid, reason = verify_mp4_file(
                mp4_file,
                threads,
                progress_mode=progress_callback is not None,
                low_priority=low_priority,
                use_nvdec=use_nvenc,
            )
            if valid:
                os.remove(ts_file)
                print(f"File {ts_file} dihapus karena sudah berhasil di-upscale.")
                emit_progress(
                    progress_callback,
                    ts_file,
                    "video",
                    "completed",
                    percent=100,
                    operation=upscale_op,
                )
                return True
            if os.path.exists(mp4_file):
                try:
                    os.remove(mp4_file)
                except OSError:
                    pass
            print(f"Verifikasi gagal untuk {mp4_file}: {reason}")
            emit_progress(
                progress_callback, ts_file, "video", "failed", percent=100, operation=upscale_op
            )
            return False

        if upscale_mode == "fast":
            target_w, target_h = video_upscale.compute_target_dimensions(src_width, src_height)
            fast_upscale_op = f"Upscale Fast {src_width}x{src_height}->{target_w}x{target_h}"
            print(
                f"Upscale Fast (Lanczos+CAS): "
                f"{src_width}x{src_height} -> {target_w}x{target_h}"
            )
            emit_progress(
                progress_callback,
                ts_file,
                "video",
                "progress",
                percent=0.0,
                operation=fast_upscale_op,
            )

            def report_fast_upscale_seconds(seconds):
                percent = (
                    min(99.0, max(0.0, seconds / duration * 100))
                    if duration
                    else None
                )
                emit_progress(
                    progress_callback,
                    ts_file,
                    "video",
                    "progress",
                    percent=percent,
                    operation=fast_upscale_op,
                )

            def _build_fast_upscale_command(use_nvdec_decode=True, use_enhance=True):
                scale_part = (
                    f"scale={target_w}:{target_h}:flags=lanczos+accurate_rnd+full_chroma_int"
                )
                if use_enhance:
                    vf = (
                        f"{video_upscale.FAST_UPSCALE_DENOISE_FILTER},"
                        f"{scale_part},"
                        f"cas={video_upscale.FAST_UPSCALE_CAS_STRENGTH}"
                    )
                else:
                    vf = scale_part
                input_args = ["-hwaccel", "cuda"] if (use_nvenc and use_nvdec_decode) else []
                cmd = [
                    "ffmpeg", "-hide_banner", "-y", "-nostdin", "-fflags", "+genpts",
                    *input_args,
                    "-i", ts_file,
                    "-vf", vf,
                    *_nvenc_hevc_opts(gpu_info["encoder"]),
                    "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "96k",
                ]
                if progress_callback is not None:
                    cmd.extend(["-progress", "pipe:1", "-stats_period", "0.25", "-nostats"])
                cmd.append(mp4_file)
                return cmd

            attempts = [(True, True), (False, True), (False, False)] if use_nvenc else [(False, True), (False, False)]
            rc = 1
            for use_nvdec_decode, use_enhance in attempts:
                fast_cmd = _build_fast_upscale_command(
                    use_nvdec_decode=use_nvdec_decode,
                    use_enhance=use_enhance,
                )
                rc = run_limited(
                    fast_cmd,
                    cpu_quota=cpu_quota,
                    threads=threads,
                    progress_callback=report_fast_upscale_seconds if progress_callback is not None else None,
                    low_priority=low_priority,
                )
                if rc == 0:
                    break

            if rc != 0:
                if os.path.exists(mp4_file):
                    try:
                        os.remove(mp4_file)
                    except OSError:
                        pass
                print(f"Gagal upscale cepat {ts_file} (ffmpeg code {rc}).")
                emit_progress(
                    progress_callback, ts_file, "video", "failed", percent=100, operation=fast_upscale_op
                )
                return False

            valid, reason = verify_mp4_file(
                mp4_file,
                threads,
                progress_mode=progress_callback is not None,
                low_priority=low_priority,
                use_nvdec=use_nvenc,
            )
            if valid:
                os.remove(ts_file)
                print(f"File {ts_file} dihapus karena sudah berhasil di-upscale cepat.")
                emit_progress(
                    progress_callback,
                    ts_file,
                    "video",
                    "completed",
                    percent=100,
                    operation=fast_upscale_op,
                )
                return True
            if os.path.exists(mp4_file):
                try:
                    os.remove(mp4_file)
                except OSError:
                    pass
            print(f"Verifikasi gagal untuk {mp4_file}: {reason}")
            emit_progress(
                progress_callback, ts_file, "video", "failed", percent=100, operation=fast_upscale_op
            )
            return False

        def _build_encode_command(cuda_mode="cpu_decode", output_path=mp4_file,
                                  sample_start=None, sample_seconds=None,
                                  with_progress=True):
            if use_gpu:
                input_args, video_args = _build_gpu_video_args(
                    gpu_info, cuda_mode=cuda_mode, width=src_width, height=src_height
                )
                cmd = ["ffmpeg", "-hide_banner", "-y", "-nostdin", "-fflags", "+genpts", *input_args]
                if not with_progress:
                    cmd.extend(["-v", "error", "-nostats"])
                if sample_start is not None:
                    cmd.extend(["-ss", f"{sample_start:.2f}"])
                cmd.extend(["-i", ts_file])
                if sample_seconds is not None:
                    cmd.extend(["-t", f"{sample_seconds:.2f}"])
                cmd.extend([*video_args, "-c:a", "aac", "-b:a", "96k"])
            else:
                # Konversi CPU (dibatasi pada VPS biasa, tanpa batas di Colab)
                cmd = ["ffmpeg", "-hide_banner", "-y", "-nostdin", "-fflags", "+genpts"]
                if threads and threads > 0:
                    cmd.extend(["-threads", str(threads)])
                    x265_params = f"pools={threads}:frame-threads=1:log-level=error"
                else:
                    x265_params = "log-level=error"
                if not with_progress:
                    cmd.extend(["-v", "error", "-nostats"])
                if sample_start is not None:
                    cmd.extend(["-ss", f"{sample_start:.2f}"])
                cmd.extend(["-i", ts_file])
                if sample_seconds is not None:
                    cmd.extend(["-t", f"{sample_seconds:.2f}"])
                cmd.extend([
                    "-c:v", "libx265", "-preset", "veryfast",
                    "-x265-params", x265_params,
                    "-vf", _scale_filter_expr(src_width, src_height, cuda=False), "-crf", "23",
                    "-c:a", "aac", "-b:a", "96k",
                ])
            if with_progress and progress_callback is not None:
                cmd.extend(["-progress", "pipe:1", "-stats_period", "0.25", "-nostats"])
            cmd.append(output_path)
            return cmd

        def report_seconds(seconds):
            percent = (
                min(99.0, max(0.0, seconds / duration * 100))
                if duration
                else None
            )
            operation = "Convert" if duration else f"Convert {seconds:.1f}s"
            emit_progress(
                progress_callback,
                ts_file,
                "video",
                "progress",
                percent=percent,
                operation=operation,
            )

        if use_nvenc:
            modes = ["full", "nvdec", "cpu_decode"] if _has_scale_cuda() else ["nvdec", "cpu_decode"]
        else:
            modes = ["cpu_decode"]

        if source_size > 1024 and duration and duration >= 10.0:
            sample_seconds = 5.0
            sample_start = min(duration * 0.25, max(0.0, duration - sample_seconds))
            with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
                sample_path = tmp.name
            try:
                sample_rc = 1
                for mode in modes:
                    sample_cmd = _build_encode_command(
                        cuda_mode=mode,
                        output_path=sample_path,
                        sample_start=sample_start,
                        sample_seconds=sample_seconds,
                        with_progress=False,
                    )
                    sample_rc = run_limited(
                        sample_cmd,
                        cpu_quota=cpu_quota,
                        threads=threads,
                        progress_callback=None,
                        low_priority=low_priority,
                    )
                    if sample_rc == 0:
                        modes = [mode]
                        break
                if sample_rc == 0 and os.path.isfile(sample_path):
                    sample_size = os.path.getsize(sample_path)
                    predicted_size = sample_size * (duration / sample_seconds)
                    if predicted_size > source_size * 0.70:
                        print(
                            f"Dilewati: prediksi hasil tidak lebih kecil 30% dari asalnya "
                            f"(~{int(predicted_size)} vs {source_size} bytes)."
                        )
                        emit_progress(
                            progress_callback, ts_file, "video", "skipped", percent=100, operation="Convert"
                        )
                        return True
            finally:
                if os.path.exists(sample_path):
                    os.remove(sample_path)

        rc = 1
        for mode in modes:
            command = _build_encode_command(cuda_mode=mode)
            rc = run_limited(
                command,
                cpu_quota=cpu_quota,
                threads=threads,
                progress_callback=report_seconds if progress_callback is not None else None,
                low_priority=low_priority,
            )
            if rc == 0:
                break

        if rc != 0:
            print(f"Gagal konversi {ts_file} (ffmpeg code {rc}).")
            emit_progress(
                progress_callback, ts_file, "video", "failed", percent=100, operation="Convert"
            )
            return False

        valid, reason = verify_mp4_file(
            mp4_file,
            threads,
            progress_mode=progress_callback is not None,
            low_priority=low_priority,
            use_nvdec=use_nvenc,
        )
        if valid:
            source_size = os.path.getsize(ts_file)
            recode_size = os.path.getsize(mp4_file)
            if source_size > 1024 and recode_size > source_size * 0.70:
                os.remove(mp4_file)
                print(
                    f"Dilewati: hasil recode tidak lebih kecil 30% dari asalnya "
                    f"({recode_size} vs {source_size} bytes)."
                )
                emit_progress(
                    progress_callback, ts_file, "video", "skipped", percent=100, operation="Convert"
                )
                return True
            os.remove(ts_file)
            print(f"File {ts_file} dihapus karena sudah berhasil dikonversi.")
            emit_progress(
                progress_callback, ts_file, "video", "completed", percent=100, operation="Convert"
            )
            return True
        else:
            print(f"Verifikasi gagal untuk {mp4_file}: {reason}")
            emit_progress(progress_callback, ts_file, "video", "failed", percent=100)
            return False

    except Exception as e:
        print(f"Error pada {ts_file}: {e}")
        emit_progress(progress_callback, ts_file, "video", "failed", percent=100)
        return False


def _format_size(num_bytes):
    value = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024 or unit == "TB":
            return f"{value:.2f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024
    return f"{int(num_bytes)} B"


def _partition_pending_videos(pending, low_priority=False, probe_workers=1):
    def _probe_one(video_path):
        return video_path, probe_video_stream(video_path, low_priority=low_priority)

    if probe_workers > 1 and len(pending) > 1:
        with ThreadPoolExecutor(max_workers=min(probe_workers, len(pending))) as executor:
            probed = list(executor.map(_probe_one, pending))
    else:
        probed = [_probe_one(video_path) for video_path in pending]

    upscale_queue = deque()
    convert_queue = deque()
    for video_path, info in probed:
        if (
            info
            and video_upscale.classify_upscale_mode(info.get("width"), info.get("height"))
            == "realesrgan"
        ):
            upscale_queue.append((video_path, info))
        else:
            convert_queue.append((video_path, info))
    return upscale_queue, convert_queue


def _run_parallel_with_upscale_limit(
    upscale_queue,
    convert_queue,
    run_one,
    workers,
    max_upscale_workers=MAX_CONCURRENT_UPSCALE_JOBS,
):
    max_upscale = max(1, int(max_upscale_workers))
    pool_size = min(workers, len(convert_queue) + min(max_upscale, len(upscale_queue)))
    if pool_size <= 0:
        return

    in_flight = {}
    active_upscale = 0

    def _submit_available(executor):
        nonlocal active_upscale
        while len(in_flight) < pool_size:
            if active_upscale < max_upscale and upscale_queue:
                video_path, info = upscale_queue.popleft()
                future = executor.submit(run_one, video_path, info)
                in_flight[future] = True
                active_upscale += 1
            elif convert_queue:
                video_path, info = convert_queue.popleft()
                future = executor.submit(run_one, video_path, info)
                in_flight[future] = False
            else:
                break

    with ThreadPoolExecutor(max_workers=pool_size) as executor:
        _submit_available(executor)
        while in_flight:
            done, _ = wait(in_flight, return_when=FIRST_COMPLETED)
            for future in done:
                if in_flight.pop(future):
                    active_upscale -= 1
                future.result()
            _submit_available(executor)


def convert_all_ts_files(source_folder, suffix="recode", threads=None,
                         pause=0, cpu_quota=None,
                         progress_callback: Optional[ProgressCallback] = None,
                         workers=None, upscale=None, upscale_model=None):
    try:
        gpu_info = detect_gpu()
        if gpu_info:
            print(f"Menggunakan GPU ({gpu_info['encoder']})")
            threads = 0
            cpu_quota = None
            pause = 0
            if workers is None:
                workers = 4 if gpu_info["backend"] == "nvenc" else 1
        else:
            if _is_colab():
                threads = 0
                cpu_quota = None
                pause = 0
            if workers is None:
                workers = 1

        pending = []
        for video_path in find_video_files(source_folder):
            if suffix in os.path.basename(video_path):
                print("skipped:", os.path.basename(video_path))
                emit_progress(
                    progress_callback,
                    video_path,
                    "video",
                    "skipped",
                    percent=100,
                )
                continue
            pending.append(video_path)

        before_sizes = {
            video_path: os.path.getsize(video_path)
            for video_path in pending
            if os.path.isfile(video_path)
        }

        if workers > 1 and len(pending) > 1:
            def _run_one(video_path, stream_info=_STREAM_INFO_UNSET):
                print(os.path.basename(video_path))
                return convert_ts_to_mp4(
                    video_path,
                    suffix,
                    threads,
                    cpu_quota,
                    progress_callback=progress_callback,
                    gpu=gpu_info or False,
                    upscale=upscale,
                    upscale_model=upscale_model,
                    stream_info=stream_info,
                )

            if should_use_realesrgan(gpu_info, upscale=upscale):
                upscale_queue, convert_queue = _partition_pending_videos(
                    pending,
                    low_priority=False,
                    probe_workers=workers,
                )
                _run_parallel_with_upscale_limit(
                    upscale_queue,
                    convert_queue,
                    _run_one,
                    workers=workers,
                    max_upscale_workers=MAX_CONCURRENT_UPSCALE_JOBS,
                )
            else:
                with ThreadPoolExecutor(max_workers=min(workers, len(pending))) as executor:
                    list(executor.map(_run_one, pending))
        else:
            for video_path in pending:
                print(os.path.basename(video_path))
                convert_ts_to_mp4(
                    video_path,
                    suffix,
                    threads,
                    cpu_quota,
                    progress_callback=progress_callback,
                    gpu=gpu_info or False,
                    upscale=upscale,
                    upscale_model=upscale_model,
                )
                # Jeda antar file supaya CPU sempat turun
                if pause > 0:
                    time.sleep(pause)

        total_before = sum(before_sizes.values())
        if total_before > 0:
            total_after = 0
            for video_path, orig_size in before_sizes.items():
                base_name, _ = os.path.splitext(video_path)
                mp4_file = f"{base_name}_{suffix}.mp4"
                if not os.path.isfile(video_path) and os.path.isfile(mp4_file):
                    total_after += os.path.getsize(mp4_file)
                elif os.path.isfile(video_path):
                    total_after += os.path.getsize(video_path)
                else:
                    total_after += orig_size
            saved_pct = (total_before - total_after) / total_before * 100
            print(
                f"Total penghematan: {_format_size(total_before)} -> "
                f"{_format_size(total_after)} (hemat {saved_pct:.1f}%)"
            )
    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Konversi video ke HEVC 720p")
    parser.add_argument("source_folder")
    parser.add_argument("-t", "--threads", type=int, default=None,
                        help=f"jumlah thread ffmpeg (default CPU: {DEFAULT_THREADS}; GPU: tanpa batas)")
    parser.add_argument("-q", "--cpu-quota", type=int, default=None,
                        help=f"batas CPU dalam %% dari SATU core (default CPU: {DEFAULT_CPU_QUOTA}; GPU/0: tanpa batas)")
    parser.add_argument("-p", "--pause", type=float, default=0,
                        help="jeda antar file dalam detik (default: 0)")
    parser.add_argument("-w", "--workers", type=int, default=None,
                        help="jumlah proses paralel (default NVENC: 4; lainnya: 1)")
    parser.add_argument("-b", "--background", action="store_true",
                        help="jalankan di background dan tulis log ke convert.log")
    parser.add_argument("-s", "--suffix", default="recode")
    upscale_group = parser.add_mutually_exclusive_group()
    upscale_group.add_argument(
        "--upscale",
        action="store_true",
        default=None,
        help="aktifkan upscale Real-ESRGAN untuk video di bawah 720p (jika CUDA GPU tersedia)",
    )
    upscale_group.add_argument(
        "--no-upscale",
        dest="upscale",
        action="store_false",
        help="nonaktifkan upscale Real-ESRGAN",
    )
    parser.add_argument(
        "--upscale-model",
        default=None,
        choices=sorted(video_upscale.MODEL_SPECS),
        help=f"model Real-ESRGAN (default: {video_upscale.DEFAULT_UPSCALE_MODEL})",
    )
    args = parser.parse_args()

    if args.background:
        child_args = [arg for arg in sys.argv[1:] if arg not in ("--background", "-b")]
        log_path = os.path.abspath("convert.log")
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        with open(log_path, "w", encoding="utf-8") as log_file:
            proc = subprocess.Popen(
                [sys.executable, os.path.abspath(__file__), *child_args],
                stdin=subprocess.DEVNULL,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                env=env,
                start_new_session=True,
            )
        print(f"Berjalan di background (PID {proc.pid}). Log: {log_path}")
        raise SystemExit(0)

    _ensure_dependencies()

    threads = args.threads if args.threads is not None else default_threads()
    cpu_quota = args.cpu_quota if args.cpu_quota is not None else default_cpu_quota()
    if cpu_quota is not None and cpu_quota <= 0:
        cpu_quota = None

    convert_all_ts_files(
        args.source_folder,
        args.suffix,
        threads,
        args.pause,
        cpu_quota,
        workers=args.workers,
        upscale=args.upscale,
        upscale_model=args.upscale_model,
    )
