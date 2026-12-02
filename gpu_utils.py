import glob
import os
import shutil
import subprocess
import sys

IS_WINDOWS = os.name == "nt"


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
                ffmpeg,
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=c=black:s=256x256:d=0.1",
                "-frames:v",
                "1",
                "-c:v",
                encoder,
                "-f",
                "null",
                "-",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=10,
        )
        return result.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def detect_gpu(codec="hevc"):
    """
    Detect an available GPU hardware encoder for the requested codec ('hevc' or 'h264').
    Returns a dict like {'backend': 'nvenc', 'encoder': 'hevc_nvenc'} or None.
    """
    nvidia = _has_nvidia_gpu()
    vaapi_device = _find_vaapi_device()
    is_macos = sys.platform == "darwin"

    if not nvidia and not vaapi_device and not is_macos and not IS_WINDOWS:
        return None

    encoders = _get_ffmpeg_encoders()
    if not encoders:
        return None

    nvenc_encoder = f"{codec}_nvenc"
    if nvidia and nvenc_encoder in encoders:
        return {"backend": "nvenc", "encoder": nvenc_encoder}

    if is_macos:
        vt_encoder = f"{codec}_videotoolbox"
        if vt_encoder in encoders:
            return {"backend": "videotoolbox", "encoder": vt_encoder}

    if vaapi_device:
        vaapi_encoder = f"{codec}_vaapi"
        if vaapi_encoder in encoders:
            return {"backend": "vaapi", "encoder": vaapi_encoder, "device": vaapi_device}

    qsv_encoder = f"{codec}_qsv"
    if (vaapi_device or IS_WINDOWS) and qsv_encoder in encoders:
        if _can_encode_with_lavfi(qsv_encoder):
            return {"backend": "qsv", "encoder": qsv_encoder}

    if IS_WINDOWS:
        amf_encoder = f"{codec}_amf"
        if amf_encoder in encoders and _can_encode_with_lavfi(amf_encoder):
            return {"backend": "amf", "encoder": amf_encoder}

    return None


def build_gpu_video_args(gpu_info, codec="hevc"):
    """Build ffmpeg input-device/filter/encoder arguments for the detected GPU."""
    backend = gpu_info["backend"]
    encoder = gpu_info["encoder"]

    if codec == "hevc":
        scale_filter = "scale=-2:720"
        quality = "23"
        extra_pix_fmt = []
    else:
        scale_filter = "scale=-2:'min(1080,ih)'"
        quality = "18"
        extra_pix_fmt = ["-pix_fmt", "yuv420p"]

    if backend == "nvenc":
        return [], [
            "-c:v",
            encoder,
            "-preset",
            "fast",
            "-cq",
            quality,
            "-vf",
            scale_filter,
            *extra_pix_fmt,
        ]

    if backend == "vaapi":
        device = gpu_info.get("device", "/dev/dri/renderD128")
        return ["-vaapi_device", device], [
            "-vf",
            f"{scale_filter},format=nv12,hwupload",
            "-c:v",
            encoder,
            "-qp",
            quality,
        ]

    if backend == "qsv":
        return [], [
            "-c:v",
            encoder,
            "-preset",
            "veryfast",
            "-global_quality",
            quality,
            "-vf",
            scale_filter,
            *extra_pix_fmt,
        ]

    if backend == "amf":
        return [], [
            "-c:v",
            encoder,
            "-quality",
            "speed",
            "-qp_i",
            quality,
            "-qp_p",
            quality,
            "-vf",
            scale_filter,
            *extra_pix_fmt,
        ]

    if backend == "videotoolbox":
        return [], [
            "-c:v",
            encoder,
            "-q:v",
            "65",
            "-vf",
            scale_filter,
            *extra_pix_fmt,
        ]

    raise ValueError(f"Unsupported GPU backend: {backend}")
