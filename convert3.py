import os
import sys
import glob
import time
import signal
import shutil
import argparse
import subprocess
from concurrent.futures import ThreadPoolExecutor

VIDEO_EXT = (".mp4", ".avi", ".mov", ".wmv", ".mkv", ".ts", ".m4v")
IS_WINDOWS = os.name == "nt"

# Default bawaan (c7i-flex.large, 2 vCPU): 1 thread, 80% dari satu core (~40% total)
DEFAULT_THREADS = 1
DEFAULT_CPU_QUOTA = 80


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

    if nvidia and "h264_nvenc" in encoders:
        return {"backend": "nvenc", "encoder": "h264_nvenc"}
    if is_macos and "h264_videotoolbox" in encoders:
        return {"backend": "videotoolbox", "encoder": "h264_videotoolbox"}
    if vaapi_device and "h264_vaapi" in encoders:
        return {"backend": "vaapi", "encoder": "h264_vaapi", "device": vaapi_device}
    if (vaapi_device or IS_WINDOWS) and "h264_qsv" in encoders and _can_encode_with_lavfi("h264_qsv"):
        return {"backend": "qsv", "encoder": "h264_qsv"}
    if IS_WINDOWS and "h264_amf" in encoders and _can_encode_with_lavfi("h264_amf"):
        return {"backend": "amf", "encoder": "h264_amf"}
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


def _build_gpu_video_args(gpu_info, cuda_mode="full"):
    backend = gpu_info["backend"]
    encoder = gpu_info["encoder"]
    scale_filter = "scale=-2:'min(1080,ih)'"
    if backend == "nvenc":
        nvenc_opts = [
            "-c:v", encoder, "-preset", "fast",
            "-rc", "vbr", "-cq", "24", "-b:v", "0",
        ]
        if cuda_mode == "full":
            return (
                ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"],
                ["-vf", "scale_cuda=-2:'min(1080,ih)'", *nvenc_opts],
            )
        if cuda_mode == "nvdec":
            return (
                ["-hwaccel", "cuda"],
                [*nvenc_opts, "-vf", scale_filter, "-pix_fmt", "yuv420p"],
            )
        return ([], [*nvenc_opts, "-vf", scale_filter, "-pix_fmt", "yuv420p"])
    if backend == "vaapi":
        device = gpu_info.get("device", "/dev/dri/renderD128")
        return ["-vaapi_device", device], ["-vf", f"{scale_filter},format=nv12,hwupload", "-c:v", encoder, "-qp", "18"]
    if backend == "qsv":
        return [], ["-c:v", encoder, "-preset", "veryfast", "-global_quality", "18", "-vf", scale_filter, "-pix_fmt", "yuv420p"]
    if backend == "amf":
        return [], ["-c:v", encoder, "-quality", "speed", "-qp_i", "18", "-qp_p", "18", "-vf", scale_filter, "-pix_fmt", "yuv420p"]
    if backend == "videotoolbox":
        return [], ["-c:v", encoder, "-q:v", "65", "-vf", scale_filter, "-pix_fmt", "yuv420p"]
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


def is_root():
    return not IS_WINDOWS and os.geteuid() == 0


def run_limited(cmd, cpu_quota=None, threads=1, low_priority=True):
    """
    Jalankan cmd dengan batas CPU (cpu_quota = persen dari SATU core,
    sama seperti systemd CPUQuota / cpulimit; 80 = 0.8 core).

    - root + systemd : batas keras lewat cgroup (systemd-run --scope)
    - non-root (Linux/macOS): duty cycle SIGSTOP/SIGCONT (perkiraan, tanpa root)
    - Windows / tanpa quota : tanpa batas selain thread + prioritas
    Return: returncode.
    """
    kwargs = low_priority_kwargs() if low_priority else {}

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


def convert_ts_to_mp4(ts_file, suffix="recode", threads=None, cpu_quota=None,
                      gpu=None):
    gpu_info = detect_gpu() if gpu is None else (gpu or None)
    use_gpu = bool(gpu_info)
    if use_gpu or _is_colab():
        threads = 0
        cpu_quota = None
        low_priority = False
    else:
        threads = threads if threads is not None else default_threads()
        low_priority = True

    try:
        base_name, _ = os.path.splitext(ts_file)
        mp4_file = f"{base_name}_{suffix}.mp4"

        use_nvenc = use_gpu and gpu_info["backend"] == "nvenc"

        def _build_encode_command(cuda_mode="cpu_decode"):
            if use_gpu:
                input_args, video_args = _build_gpu_video_args(
                    gpu_info, cuda_mode=cuda_mode
                )
                return [
                    "ffmpeg", "-y", "-nostdin", "-fflags", "+genpts",
                    *input_args,
                    "-i", ts_file,
                    *video_args,
                    "-c:a", "copy",
                    "-movflags", "+faststart",
                    mp4_file,
                ]
            # Konversi CPU (dibatasi pada VPS biasa, tanpa batas di Colab)
            cmd = ["ffmpeg", "-y", "-nostdin", "-fflags", "+genpts"]
            if threads and threads > 0:
                cmd.extend(["-threads", str(threads)])
            cmd.extend([
                "-i", ts_file,
                "-c:v", "libx264", "-preset", "veryfast",
                "-vf", "scale=-2:'min(1080,ih)'",
                "-crf", "18",
                "-pix_fmt", "yuv420p",
                "-c:a", "copy",
                "-movflags", "+faststart",
                mp4_file,
            ])
            return cmd

        if use_nvenc:
            modes = ["full", "nvdec", "cpu_decode"] if _has_scale_cuda() else ["nvdec", "cpu_decode"]
        else:
            modes = ["cpu_decode"]

        rc = 1
        for mode in modes:
            rc = run_limited(
                _build_encode_command(cuda_mode=mode),
                cpu_quota=cpu_quota,
                threads=threads,
                low_priority=low_priority,
            )
            if rc == 0:
                break

        if rc != 0:
            print(f"Gagal konversi {ts_file} (ffmpeg code {rc}).")
            return

        # Cek ukuran minimal 100 KB
        if not (os.path.exists(mp4_file) and os.path.getsize(mp4_file) > 100 * 1024):
            print(f"File {mp4_file} terlalu kecil / tidak ada.")
            return

        # Verifikasi file hasil dengan decode penuh ke null
        def _run_decode_check(nvdec):
            check_command = ["ffmpeg", "-v", "error", "-nostdin"]
            if nvdec:
                check_command.extend(["-hwaccel", "cuda"])
            elif not use_gpu:
                check_command.extend(["-threads", "1"])
            check_command.extend(["-i", mp4_file, "-f", "null", "-"])
            check_kwargs = low_priority_kwargs() if low_priority else {}
            return subprocess.run(
                check_command,
                stderr=subprocess.PIPE,
                **check_kwargs,
            )

        check = _run_decode_check(use_nvenc)
        if (check.returncode != 0 or check.stderr) and use_nvenc:
            check = _run_decode_check(False)

        if check.returncode == 0 and not check.stderr:
            os.remove(ts_file)
            print(f"File {ts_file} dihapus karena sudah berhasil dikonversi.")
        else:
            print("Verifikasi gagal:", check.stderr.decode("utf-8", errors="replace"))

    except Exception as e:
        print(f"Error pada {ts_file}: {e}")


def convert_all_ts_files(source_folder, suffix="recode", threads=None,
                         pause=0, cpu_quota=None, workers=None):
    try:
        gpu_info = detect_gpu()
        if gpu_info:
            print(f"Menggunakan GPU ({gpu_info['encoder']})")
            threads = 0
            cpu_quota = None
            pause = 0
            if workers is None:
                workers = 8 if gpu_info["backend"] == "nvenc" else 1
        else:
            if _is_colab():
                threads = 0
                cpu_quota = None
                pause = 0
            if workers is None:
                workers = 1

        pending = []
        for root, dirs, files in os.walk(source_folder):
            for f in files:
                if not f.lower().endswith(VIDEO_EXT):
                    continue
                if suffix in f:
                    print("skipped:", f)
                    continue
                pending.append(os.path.join(root, f))

        if workers > 1 and len(pending) > 1:
            def _run_one(video_path):
                print(os.path.basename(video_path))
                convert_ts_to_mp4(
                    video_path,
                    suffix,
                    threads,
                    cpu_quota,
                    gpu=gpu_info or False,
                )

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
                    gpu=gpu_info or False,
                )
                # Jeda antar file supaya CPU sempat turun
                if pause > 0:
                    time.sleep(pause)
    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Konversi video ke H.264 1080p")
    parser.add_argument("source_folder")
    parser.add_argument("-t", "--threads", type=int, default=None,
                        help=f"jumlah thread ffmpeg (default CPU: {DEFAULT_THREADS}; GPU: tanpa batas)")
    parser.add_argument("-q", "--cpu-quota", type=int, default=None,
                        help=f"batas CPU dalam %% dari SATU core (default CPU: {DEFAULT_CPU_QUOTA}; GPU/0: tanpa batas)")
    parser.add_argument("-p", "--pause", type=float, default=0,
                        help="jeda antar file dalam detik (default: 0)")
    parser.add_argument("-w", "--workers", type=int, default=None,
                        help="jumlah proses paralel (default NVENC: 8; lainnya: 1)")
    parser.add_argument("-s", "--suffix", default="recode")
    args = parser.parse_args()

    _ensure_dependencies()

    threads = args.threads if args.threads is not None else default_threads()
    cpu_quota = args.cpu_quota if args.cpu_quota is not None else default_cpu_quota()
    if cpu_quota is not None and cpu_quota <= 0:
        cpu_quota = None

    convert_all_ts_files(args.source_folder, args.suffix, threads,
                         args.pause, cpu_quota, workers=args.workers)
