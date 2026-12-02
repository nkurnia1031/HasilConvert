import os
import sys
import time
import signal
import shutil
import argparse
import subprocess

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

import deps
import gpu_utils

VIDEO_EXT = (".mp4", ".avi", ".mov", ".wmv", ".mkv", ".ts", ".m4v")
IS_WINDOWS = os.name == "nt"

# Default bawaan (c7i-flex.large, 2 vCPU): 1 thread, 80% dari satu core (~40% total)
DEFAULT_THREADS = 1
DEFAULT_CPU_QUOTA = 80


def detect_gpu():
    return gpu_utils.detect_gpu("h264")


def default_threads():
    if detect_gpu():
        return 0
    return DEFAULT_THREADS


def default_cpu_quota():
    if detect_gpu():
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
    if use_gpu:
        threads = 0
        cpu_quota = None
        low_priority = False
    else:
        threads = threads if threads is not None else default_threads()
        low_priority = True

    try:
        base_name, _ = os.path.splitext(ts_file)
        mp4_file = f"{base_name}_{suffix}.mp4"

        if use_gpu:
            input_args, video_args = gpu_utils.build_gpu_video_args(
                gpu_info, codec="h264"
            )
            command = [
                "ffmpeg", "-y", "-nostdin", "-fflags", "+genpts",
                *input_args,
                "-i", ts_file,
                *video_args,
                "-c:a", "copy",
                "-movflags", "+faststart",
                mp4_file,
            ]
        else:
            # Konversi (dibatasi thread + prioritas rendah + quota CPU opsional)
            command = [
                "ffmpeg", "-y", "-nostdin", "-fflags", "+genpts",
                "-threads", str(threads),
                "-i", ts_file,
                "-c:v", "libx264", "-preset", "veryfast",
                "-vf", "scale=-2:'min(1080,ih)'",
                "-crf", "18",
                "-pix_fmt", "yuv420p",
                "-c:a", "copy",
                "-movflags", "+faststart",
                mp4_file,
            ]

        rc = run_limited(
            command,
            cpu_quota=cpu_quota,
            threads=threads,
            low_priority=low_priority,
        )

        if rc != 0:
            print(f"Gagal konversi {ts_file} (ffmpeg code {rc}).")
            return

        # Cek ukuran minimal 100 KB
        if not (os.path.exists(mp4_file) and os.path.getsize(mp4_file) > 100 * 1024):
            print(f"File {mp4_file} terlalu kecil / tidak ada.")
            return

        # Verifikasi file hasil dengan decode penuh ke null
        check_command = ["ffmpeg", "-v", "error", "-nostdin"]
        if not use_gpu:
            check_command.extend(["-threads", "1"])
        check_command.extend(["-i", mp4_file, "-f", "null", "-"])
        check_kwargs = low_priority_kwargs() if low_priority else {}
        check = subprocess.run(
            check_command,
            stderr=subprocess.PIPE,
            **check_kwargs,
        )
        if check.returncode == 0 and not check.stderr:
            os.remove(ts_file)
            print(f"File {ts_file} dihapus karena sudah berhasil dikonversi.")
        else:
            print("Verifikasi gagal:", check.stderr.decode("utf-8", errors="replace"))

    except Exception as e:
        print(f"Error pada {ts_file}: {e}")


def convert_all_ts_files(source_folder, suffix="recode", threads=None,
                         pause=0, cpu_quota=None):
    try:
        gpu_info = detect_gpu()
        if gpu_info:
            print(
                f"GPU terdeteksi ({gpu_info['backend']}: {gpu_info['encoder']}); "
                "konversi menggunakan GPU tanpa pembatasan."
            )
            threads = 0
            cpu_quota = None
            pause = 0

        for root, dirs, files in os.walk(source_folder):
            for f in files:
                if not f.lower().endswith(VIDEO_EXT):
                    continue
                if suffix in f:
                    print("skipped:", f)
                    continue
                print(f)
                convert_ts_to_mp4(
                    os.path.join(root, f),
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
    parser.add_argument("-s", "--suffix", default="recode")
    args = parser.parse_args()

    deps.ensure_dependencies(["ffmpeg", "ffprobe"])

    threads = args.threads if args.threads is not None else default_threads()
    cpu_quota = args.cpu_quota if args.cpu_quota is not None else default_cpu_quota()
    if cpu_quota is not None and cpu_quota <= 0:
        cpu_quota = None

    convert_all_ts_files(args.source_folder, args.suffix, threads,
                         args.pause, cpu_quota)
