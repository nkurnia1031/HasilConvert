import os
import sys
import time
import signal
import shutil
import argparse
import subprocess

VIDEO_EXT = (".mp4", ".avi", ".mov", ".wmv", ".mkv", ".ts", ".m4v")
IS_WINDOWS = os.name == "nt"

# Default bawaan (c7i-flex.large, 2 vCPU): 1 thread, 80% dari satu core (~40% total)
DEFAULT_THREADS = 1
DEFAULT_CPU_QUOTA = 80


def default_threads():
    return DEFAULT_THREADS


def low_priority_kwargs():
    """Jalankan ffmpeg dengan prioritas rendah supaya sistem tetap responsif."""
    if IS_WINDOWS:
        return {"creationflags": subprocess.BELOW_NORMAL_PRIORITY_CLASS}
    return {"preexec_fn": lambda: os.nice(15)}


def is_root():
    return not IS_WINDOWS and os.geteuid() == 0


def run_limited(cmd, cpu_quota=None, threads=1):
    """
    Jalankan cmd dengan batas CPU (cpu_quota = persen dari SATU core,
    sama seperti systemd CPUQuota / cpulimit; 80 = 0.8 core).

    - root + systemd : batas keras lewat cgroup (systemd-run --scope)
    - non-root (Linux/macOS): duty cycle SIGSTOP/SIGCONT (perkiraan, tanpa root)
    - Windows / tanpa quota : tanpa batas selain thread + prioritas
    Return: returncode.
    """
    kwargs = low_priority_kwargs()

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


def verify_mp4_file(mp4_file, threads=1):
    if not os.path.isfile(mp4_file) or os.path.getsize(mp4_file) == 0:
        return False, "file recode tidak ada atau kosong"

    probe = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=codec_type", "-of", "csv=p=0",
            mp4_file,
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        **low_priority_kwargs(),
    )
    if probe.returncode != 0 or "video" not in probe.stdout.splitlines():
        detail = probe.stderr.strip() or "stream video tidak ditemukan"
        return False, detail

    check = subprocess.run(
        [
            "ffmpeg", "-v", "error", "-xerror", "-nostdin", "-threads",
            str(threads), "-i", mp4_file, "-f", "null", "-",
        ],
        stderr=subprocess.PIPE,
        **low_priority_kwargs(),
    )
    if check.returncode != 0:
        detail = check.stderr.decode("utf-8", errors="replace").strip()
        return False, detail or f"decode gagal (ffmpeg code {check.returncode})"

    return True, ""


def convert_ts_to_mp4(ts_file, suffix="recode", threads=None, cpu_quota=None):
    threads = threads or default_threads()
    try:
        base_name, _ = os.path.splitext(ts_file)
        mp4_file = f"{base_name}_{suffix}.mp4"

        # Bersihkan sumber tertinggal bila hasil recode dari proses sebelumnya valid.
        if os.path.isfile(mp4_file):
            valid, reason = verify_mp4_file(mp4_file, threads)
            if valid:
                os.remove(ts_file)
                print(f"File {ts_file} dihapus; recode valid sudah ada: {mp4_file}.")
                return
            print(f"Recode yang ada tidak valid ({reason}); mencoba ulang: {mp4_file}")

        # Konversi (dibatasi thread + prioritas rendah + quota CPU opsional)
        rc = run_limited([
            "ffmpeg", "-y", "-nostdin", "-fflags", "+genpts",
            "-threads", str(threads),
            "-i", ts_file,
            "-c:v", "libx265", "-preset", "veryfast",
            "-x265-params", f"pools={threads}:frame-threads=1:log-level=error",
            "-vf", "scale=-2:720", "-crf", "23",
            "-c:a", "aac",
            mp4_file,
        ], cpu_quota=cpu_quota, threads=threads)

        if rc != 0:
            print(f"Gagal konversi {ts_file} (ffmpeg code {rc}).")
            return

        valid, reason = verify_mp4_file(mp4_file, threads)
        if valid:
            os.remove(ts_file)
            print(f"File {ts_file} dihapus karena sudah berhasil dikonversi.")
        else:
            print(f"Verifikasi gagal untuk {mp4_file}: {reason}")

    except Exception as e:
        print(f"Error pada {ts_file}: {e}")


def convert_all_ts_files(source_folder, suffix="recode", threads=None,
                         pause=0, cpu_quota=None):
    try:
        for root, dirs, files in os.walk(source_folder):
            for f in files:
                if not f.lower().endswith(VIDEO_EXT):
                    continue
                if suffix in f:
                    print("skipped:", f)
                    continue
                print(f)
                convert_ts_to_mp4(os.path.join(root, f), suffix, threads, cpu_quota)
                # Jeda antar file supaya CPU sempat turun
                if pause > 0:
                    time.sleep(pause)
    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Konversi video ke HEVC 720p")
    parser.add_argument("source_folder")
    parser.add_argument("-t", "--threads", type=int, default=default_threads(),
                        help=f"jumlah thread ffmpeg (default: {DEFAULT_THREADS})")
    parser.add_argument("-q", "--cpu-quota", type=int, default=DEFAULT_CPU_QUOTA,
                        help=f"batas CPU dalam %% dari SATU core (default: {DEFAULT_CPU_QUOTA}; 0 = tanpa batas)")
    parser.add_argument("-p", "--pause", type=float, default=0,
                        help="jeda antar file dalam detik (default: 0)")
    parser.add_argument("-s", "--suffix", default="recode")
    args = parser.parse_args()
    if args.cpu_quota <= 0:
        args.cpu_quota = None

    convert_all_ts_files(args.source_folder, args.suffix, args.threads,
                         args.pause, args.cpu_quota)
