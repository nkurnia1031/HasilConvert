#!/usr/bin/env python3
"""Standalone Colab video upscaler targeting colab_belum/upscale with immediate per-file Drive upload."""

import argparse
import os
import queue
import shutil
import sys
import threading
import time
from typing import Callable, Optional

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

import convert
import video_upscale

DEFAULT_SOURCE_DIR = "/content/drive/MyDrive/backup/colab_belum/upscale"
DEFAULT_DEST_DIR = "/content/drive/MyDrive/backup/colab/upscale"
DEFAULT_WORK_DIR = "/content/colab_upscale"


def _is_non_owner_drive_source(source_dir):
    for candidate in (os.path.abspath(source_dir), os.path.realpath(source_dir)):
        parts = [p.lower() for p in candidate.replace("\\", "/").split("/") if p]
        if ".shortcut-targets-by-id" in parts or "shared with me" in parts:
            return True
    return False


def _format_size(num_bytes):
    return convert._format_size(num_bytes)


def _format_elapsed(seconds):
    secs = max(0, int(seconds))
    mins, rem = divmod(secs, 60)
    hours, mins = divmod(mins, 60)
    if hours:
        return f"{hours:02d}:{mins:02d}:{rem:02d}"
    return f"{mins:02d}:{rem:02d}"


def find_upscale_videos(source_dir):
    """Find all video files under source_dir, ignoring hidden files and folders."""
    if not source_dir or not os.path.isdir(source_dir):
        return []
    found = []
    abs_root = os.path.abspath(source_dir)
    for current_root, dirs, files in os.walk(abs_root):
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        for filename in sorted(files):
            if filename.startswith("."):
                continue
            if filename.lower().endswith(convert.VIDEO_EXT):
                full_path = os.path.join(current_root, filename)
                rel_path = os.path.relpath(full_path, abs_root)
                found.append((full_path, rel_path))
    return found


def destination_path_for(dest_dir, rel_path):
    """Map a relative source video path to its .mp4 destination path under dest_dir."""
    rel_stem, _ = os.path.splitext(rel_path)
    return os.path.join(os.path.abspath(dest_dir), f"{rel_stem}.mp4")


def _resolve_upscale_strategy(width, height, mode="hybrid", use_nvenc=True):
    """Choose 'realesrgan', 'fast', or 'encode720' for a given video resolution and mode."""
    needs_up = video_upscale.needs_upscale(width, height)
    if not needs_up:
        return "encode720"
    if mode == "ai":
        return "realesrgan" if use_nvenc else "fast"
    if mode == "fast":
        return "fast"
    classified = video_upscale.classify_upscale_mode(width, height)
    if classified == "realesrgan" and use_nvenc:
        return "realesrgan"
    return "fast"


def _run_ffmpeg_upscale(
    input_path,
    output_path,
    target_w,
    target_h,
    gpu_info,
    duration=None,
    enhance=True,
    progress_callback: Optional[Callable[[Optional[float]], None]] = None,
):
    use_nvenc = bool(gpu_info and gpu_info.get("backend") == "nvenc")
    scale_part = f"scale={target_w}:{target_h}:flags=lanczos+accurate_rnd+full_chroma_int"

    def _build_cmd(use_nvdec_decode=True, use_enhance=True):
        if use_enhance:
            vf = (
                f"{video_upscale.FAST_UPSCALE_DENOISE_FILTER},"
                f"{scale_part},"
                f"cas={video_upscale.FAST_UPSCALE_CAS_STRENGTH}"
            )
        else:
            vf = scale_part
        if use_nvenc:
            input_args = ["-hwaccel", "cuda"] if use_nvdec_decode else []
            video_args = [*convert._nvenc_hevc_opts(gpu_info["encoder"]), "-pix_fmt", "yuv420p"]
        else:
            input_args = []
            video_args = [
                "-c:v", "libx265", "-preset", "veryfast",
                "-x265-params", "log-level=error",
                "-crf", "23", "-pix_fmt", "yuv420p",
            ]
        cmd = [
            "ffmpeg", "-hide_banner", "-y", "-nostdin", "-fflags", "+genpts",
            *input_args,
            "-i", input_path,
            "-vf", vf,
            *video_args,
            "-c:a", "aac", "-b:a", "96k",
        ]
        if progress_callback is not None:
            cmd.extend(["-progress", "pipe:1", "-stats_period", "0.5", "-nostats"])
        cmd.append(output_path)
        return cmd

    def _on_seconds(seconds):
        if progress_callback is None:
            return
        percent = min(99.0, max(0.0, seconds / duration * 100.0)) if duration else None
        progress_callback(percent)

    if use_nvenc:
        attempts = [(True, enhance), (False, enhance)]
        if enhance:
            attempts.append((False, False))
    else:
        attempts = [(False, enhance)]
        if enhance:
            attempts.append((False, False))

    rc = 1
    for use_nvdec_decode, use_enhance in attempts:
        cmd = _build_cmd(use_nvdec_decode=use_nvdec_decode, use_enhance=use_enhance)
        rc = convert.run_limited(
            cmd,
            cpu_quota=None,
            threads=0,
            progress_callback=_on_seconds if progress_callback is not None else None,
            low_priority=False,
        )
        if rc == 0:
            return True, ""

    if os.path.exists(output_path):
        try:
            os.remove(output_path)
        except OSError:
            pass
    return False, f"ffmpeg gagal (code {rc})"


def upscale_single_video(
    local_input,
    local_output,
    gpu_info=None,
    mode="hybrid",
    model_name=None,
    progress_callback: Optional[Callable[[Optional[float]], None]] = None,
):
    """Upscale one local video file into a verified 720p HEVC .mp4 output."""
    gpu_info = convert.detect_gpu() if gpu_info is None else (gpu_info or None)
    use_nvenc = bool(gpu_info and gpu_info.get("backend") == "nvenc")
    stream_info = convert.probe_video_stream(local_input, low_priority=False)
    if not stream_info:
        return False, "Gagal membaca stream video (ffprobe).", "Upscale"

    src_w = stream_info["width"]
    src_h = stream_info["height"]
    src_fps = stream_info["fps"]
    duration = convert.get_video_duration(local_input, low_priority=False)
    target_w, target_h = video_upscale.compute_target_dimensions(src_w, src_h)
    strategy = _resolve_upscale_strategy(src_w, src_h, mode=mode, use_nvenc=use_nvenc)

    if strategy == "realesrgan":
        resolved_model = (
            model_name
            or os.environ.get("HASILCONVERT_UPSCALE_MODEL", "").strip()
            or video_upscale.DEFAULT_UPSCALE_MODEL
        )
        op_label = f"Upscale AI {src_w}x{src_h}->{target_w}x{target_h}"
        ok, err = video_upscale.upscale_video_to_hevc(
            local_input,
            local_output,
            width=src_w,
            height=src_h,
            fps=src_fps,
            duration=duration,
            model_name=resolved_model,
            encoder_args=convert._nvenc_hevc_opts(gpu_info["encoder"]),
            progress_callback=progress_callback,
        )
    elif strategy == "fast":
        op_label = f"Upscale Fast {src_w}x{src_h}->{target_w}x{target_h}"
        ok, err = _run_ffmpeg_upscale(
            local_input,
            local_output,
            target_w,
            target_h,
            gpu_info=gpu_info,
            duration=duration,
            enhance=True,
            progress_callback=progress_callback,
        )
    else:
        op_label = f"Normalize 720p {src_w}x{src_h}->{target_w}x{target_h}"
        ok, err = _run_ffmpeg_upscale(
            local_input,
            local_output,
            target_w,
            target_h,
            gpu_info=gpu_info,
            duration=duration,
            enhance=False,
            progress_callback=progress_callback,
        )

    if not ok:
        if os.path.exists(local_output):
            try:
                os.remove(local_output)
            except OSError:
                pass
        return False, err, op_label

    valid, reason = convert.verify_mp4_file(
        local_output,
        threads=0,
        progress_mode=True,
        low_priority=False,
        use_nvdec=use_nvenc,
    )
    if not valid:
        if os.path.exists(local_output):
            try:
                os.remove(local_output)
            except OSError:
                pass
        return False, f"Verifikasi gagal: {reason}", op_label
    return True, "", op_label


def upload_file_to_drive(local_output, dest_path):
    """Atomically copy one finished upscaled file to Drive and verify byte size."""
    expected_size = os.path.getsize(local_output)
    if expected_size <= 0:
        raise RuntimeError(f"File hasil upscale kosong: {local_output}")

    dest_parent = os.path.dirname(os.path.abspath(dest_path))
    os.makedirs(dest_parent, exist_ok=True)
    tmp_dest = os.path.join(
        dest_parent, f".{os.path.basename(dest_path)}.uploading.tmp"
    )
    try:
        shutil.copy2(local_output, tmp_dest)
        os.replace(tmp_dest, dest_path)
        actual_size = os.path.getsize(dest_path)
        if actual_size != expected_size:
            raise RuntimeError(
                f"Ukuran upload tidak cocok ({actual_size} vs {expected_size} bytes)"
            )
    except Exception:
        if os.path.exists(tmp_dest):
            try:
                os.remove(tmp_dest)
            except OSError:
                pass
        raise
    return expected_size


def _prune_empty_dirs(start_dir, stop_root):
    abs_stop = os.path.abspath(stop_root)
    current = os.path.abspath(start_dir)
    while current != abs_stop and os.path.commonpath((abs_stop, current)) == abs_stop:
        try:
            if not os.listdir(current):
                os.rmdir(current)
            else:
                break
        except OSError:
            break
        current = os.path.dirname(current)


def cleanup_uploaded_source(source_path, source_dir, keep_source=False):
    """Remove source file (or move to .selesai on shared non-owner Drive) after verified upload."""
    if keep_source or not os.path.isfile(source_path):
        return
    if _is_non_owner_drive_source(source_dir):
        rel = os.path.relpath(os.path.abspath(source_path), os.path.abspath(source_dir))
        selesai_target = os.path.join(os.path.abspath(source_dir), ".selesai", rel)
        os.makedirs(os.path.dirname(selesai_target), exist_ok=True)
        shutil.move(source_path, selesai_target)
    else:
        os.remove(source_path)
    _prune_empty_dirs(os.path.dirname(source_path), source_dir)


def _shutdown_colab_runtime():
    try:
        from google.colab import runtime

        print("Memutus runtime Colab otomatis...", flush=True)
        runtime.unassign()
    except Exception as error:
        print(f"Gagal memutus runtime Colab otomatis: {error}", flush=True)


def run_upscale_pipeline(
    source_dir=DEFAULT_SOURCE_DIR,
    dest_dir=DEFAULT_DEST_DIR,
    work_dir=DEFAULT_WORK_DIR,
    mode="hybrid",
    model_name=None,
    keep_source=False,
    shutdown=False,
    async_upload=True,
    video_upscaler=None,
):
    """Process videos inside source_dir and immediately upload each finished file to dest_dir."""
    start_time = time.monotonic()
    source_dir = os.path.abspath(source_dir)
    dest_dir = os.path.abspath(dest_dir)
    work_dir = os.path.abspath(work_dir)

    if not os.path.isdir(source_dir):
        print(f"Folder sumber upscale tidak ditemukan: {source_dir}", flush=True)
        return {"total": 0, "done": 0, "skipped": 0, "failed": 0, "uploaded": 0}

    videos = find_upscale_videos(source_dir)
    if not videos:
        print(f"Tidak ada video untuk di-upscale di: {source_dir}", flush=True)
        return {"total": 0, "done": 0, "skipped": 0, "failed": 0, "uploaded": 0}

    os.makedirs(dest_dir, exist_ok=True)
    os.makedirs(work_dir, exist_ok=True)

    gpu_info = convert.detect_gpu()
    use_nvenc = bool(gpu_info and gpu_info.get("backend") == "nvenc")
    if gpu_info:
        print(f"Menggunakan GPU ({gpu_info['encoder']}) · mode={mode}", flush=True)
    else:
        print(f"GPU CUDA tidak terdeteksi, fallback CPU · mode={mode}", flush=True)

    print(
        f"Memulai upscale {len(videos)} video: {source_dir} -> {dest_dir}",
        flush=True,
    )

    stats = {"total": len(videos), "done": 0, "skipped": 0, "failed": 0, "uploaded": 0}
    stats_lock = threading.Lock()
    upload_queue = queue.Queue(maxsize=1) if async_upload else None
    upscale_fn = video_upscaler or upscale_single_video

    def _finish_upload_job(job):
        idx, total, rel_path, src_path, local_out, dst_path, op_label, src_size = job
        try:
            out_size = upload_file_to_drive(local_out, dst_path)
            with stats_lock:
                stats["uploaded"] += 1
            cleanup_uploaded_source(src_path, source_dir, keep_source=keep_source)
            print(
                f"[{idx}/{total}] [Upload OK] {rel_path} "
                f"({_format_size(src_size)} -> {_format_size(out_size)}) -> {dst_path}",
                flush=True,
            )
        except Exception as error:
            with stats_lock:
                stats["failed"] += 1
            print(f"[{idx}/{total}] [Upload GAGAL] {rel_path}: {error}", flush=True)
        finally:
            if local_out and os.path.exists(local_out):
                try:
                    os.remove(local_out)
                except OSError:
                    pass

    upload_thread = None
    if async_upload:
        def _upload_worker():
            while True:
                job = upload_queue.get()
                if job is None:
                    break
                _finish_upload_job(job)

        upload_thread = threading.Thread(target=_upload_worker, daemon=True)
        upload_thread.start()

    try:
        for idx, (src_path, rel_path) in enumerate(videos, start=1):
            dst_path = destination_path_for(dest_dir, rel_path)
            if os.path.isfile(dst_path) and os.path.getsize(dst_path) > 0:
                valid, _ = convert.verify_mp4_file(
                    dst_path,
                    threads=0,
                    progress_mode=True,
                    low_priority=False,
                    use_nvdec=use_nvenc,
                )
                if valid:
                    with stats_lock:
                        stats["skipped"] += 1
                    cleanup_uploaded_source(src_path, source_dir, keep_source=keep_source)
                    print(
                        f"[{idx}/{len(videos)}] [Skip] Sudah ada & valid di Drive: {rel_path}",
                        flush=True,
                    )
                    continue
                try:
                    os.remove(dst_path)
                except OSError:
                    pass

            src_size = os.path.getsize(src_path)
            job_tag = f"{idx:04d}_{os.path.basename(src_path)}"
            local_in = os.path.join(work_dir, f"in_{job_tag}")
            local_out_stem, _ = os.path.splitext(job_tag)
            local_out = os.path.join(work_dir, f"out_{local_out_stem}.mp4")

            for stale in (local_in, local_out):
                if os.path.exists(stale):
                    try:
                        os.remove(stale)
                    except OSError:
                        pass

            print(
                f"[{idx}/{len(videos)}] Copy ke lokal: {rel_path} ({_format_size(src_size)})",
                flush=True,
            )
            try:
                shutil.copy2(src_path, local_in)
            except Exception as error:
                with stats_lock:
                    stats["failed"] += 1
                print(f"[{idx}/{len(videos)}] [Copy GAGAL] {rel_path}: {error}", flush=True)
                continue

            last_report = [-1.0, 0.0]

            def _report_progress(percent):
                if percent is None:
                    return
                now = time.monotonic()
                rounded = int(percent // 10) * 10
                if rounded > last_report[0] or (now - last_report[1]) >= 15.0:
                    last_report[0] = max(last_report[0], rounded)
                    last_report[1] = now
                    print(
                        f"[{idx}/{len(videos)}] {rel_path} ({percent:.0f}%)",
                        flush=True,
                    )

            file_t0 = time.monotonic()
            try:
                ok, err, op_label = upscale_fn(
                    local_in,
                    local_out,
                    gpu_info=gpu_info or False,
                    mode=mode,
                    model_name=model_name,
                    progress_callback=_report_progress,
                )
            except Exception as error:
                ok, err, op_label = False, str(error), "Upscale"
            finally:
                if os.path.exists(local_in):
                    try:
                        os.remove(local_in)
                    except OSError:
                        pass

            if not ok:
                with stats_lock:
                    stats["failed"] += 1
                if os.path.exists(local_out):
                    try:
                        os.remove(local_out)
                    except OSError:
                        pass
                print(
                    f"[{idx}/{len(videos)}] [GAGAL] [{op_label}] {rel_path}: {err}",
                    flush=True,
                )
                continue

            elapsed_file = time.monotonic() - file_t0
            with stats_lock:
                stats["done"] += 1
            print(
                f"[{idx}/{len(videos)}] [{op_label}] Selesai ({_format_elapsed(elapsed_file)}), "
                f"mulai upload ke Drive: {rel_path}",
                flush=True,
            )

            job = (idx, len(videos), rel_path, src_path, local_out, dst_path, op_label, src_size)
            if async_upload:
                upload_queue.put(job)
            else:
                _finish_upload_job(job)
    except KeyboardInterrupt:
        print("\nDihentikan oleh pengguna. Menunggu upload yang sedang berjalan...", flush=True)
    finally:
        if async_upload and upload_thread is not None:
            upload_queue.put(None)
            upload_thread.join()

    total_elapsed = _format_elapsed(time.monotonic() - start_time)
    print(
        f"[{total_elapsed}] Ringkasan upscale: total={stats['total']} · "
        f"done={stats['done']} · uploaded={stats['uploaded']} · "
        f"skip={stats['skipped']} · fail={stats['failed']}",
        flush=True,
    )
    if shutdown:
        _shutdown_colab_runtime()
    return stats


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Upscale video khusus folder colab_belum/upscale dan langsung upload per file ke Drive"
    )
    parser.add_argument(
        "source_dir",
        nargs="?",
        default=DEFAULT_SOURCE_DIR,
        help=f"folder sumber upscale (default: {DEFAULT_SOURCE_DIR})",
    )
    parser.add_argument(
        "dest_dir",
        nargs="?",
        default=DEFAULT_DEST_DIR,
        help=f"folder tujuan Drive (default: {DEFAULT_DEST_DIR})",
    )
    parser.add_argument(
        "--work-dir",
        default=DEFAULT_WORK_DIR,
        help=f"folder kerja lokal sementara (default: {DEFAULT_WORK_DIR})",
    )
    parser.add_argument(
        "--mode",
        choices=("hybrid", "ai", "fast"),
        default="hybrid",
        help="mode upscale: hybrid (<=570p Real-ESRGAN, 571p-719p Lanczos+CAS), ai (semua <720p Real-ESRGAN), fast (semua <720p Lanczos+CAS)",
    )
    parser.add_argument(
        "--model",
        default=None,
        choices=sorted(video_upscale.MODEL_SPECS),
        help=f"model Real-ESRGAN (default: {video_upscale.DEFAULT_UPSCALE_MODEL})",
    )
    parser.add_argument(
        "--keep-source",
        action="store_true",
        help="jangan hapus file sumber di colab_belum/upscale setelah upload berhasil",
    )
    parser.add_argument(
        "--sync-upload",
        action="store_true",
        help="tunggu upload Drive selesai sebelum memulai video berikutnya",
    )
    parser.add_argument(
        "--shutdown",
        action="store_true",
        help="putus runtime Colab otomatis setelah selesai",
    )
    args = parser.parse_args(argv)
    convert._ensure_dependencies()
    stats = run_upscale_pipeline(
        source_dir=args.source_dir,
        dest_dir=args.dest_dir,
        work_dir=args.work_dir,
        mode=args.mode,
        model_name=args.model,
        keep_source=args.keep_source,
        shutdown=args.shutdown,
        async_upload=not args.sync_upload,
    )
    return 0 if stats["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
