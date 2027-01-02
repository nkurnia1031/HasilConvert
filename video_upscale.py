import math
import os
import queue
import subprocess
import tempfile
import threading
import urllib.request
from typing import Callable, Optional

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

DEFAULT_UPSCALE_MODEL = "realesr-general-x4v3"
TARGET_SHORT_SIDE = 720
REALESRGAN_MAX_SHORT_SIDE = 570  # Beda >= 150p dari 720p pakai Real-ESRGAN general
FAST_UPSCALE_CAS_STRENGTH = 0.45
FAST_UPSCALE_DENOISE_FILTER = "hqdn3d=1.5:1.5:4:4"
DEFAULT_MAX_BATCH_SIZE = 16
DEFAULT_FALLBACK_BATCH_SIZE = 8

MODEL_SPECS = {
    "realesr-general-x4v3": {
        "arch": "srvgg",
        "scale": 4,
        "num_feat": 64,
        "num_conv": 32,
        "act_type": "prelu",
        "filename": "realesr-general-x4v3.pth",
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth",
    },
    "realesr-animevideov3": {
        "arch": "srvgg",
        "scale": 4,
        "num_feat": 64,
        "num_conv": 16,
        "act_type": "prelu",
        "filename": "realesr-animevideov3.pth",
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-animevideov3.pth",
    },
    "RealESRGAN_x2plus": {
        "arch": "rrdb",
        "scale": 2,
        "num_feat": 64,
        "num_block": 23,
        "num_grow_ch": 32,
        "filename": "RealESRGAN_x2plus.pth",
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth",
    },
    "RealESRGAN_x4plus": {
        "arch": "rrdb",
        "scale": 4,
        "num_feat": 64,
        "num_block": 23,
        "num_grow_ch": 32,
        "filename": "RealESRGAN_x4plus.pth",
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
    },
}

_GPU_UPSCALE_LOCK = threading.Lock()
_WEIGHT_LOCK = threading.Lock()
_MODEL_CACHE_LOCK = threading.Lock()
_MODEL_CACHE = {}


def needs_upscale(width, height, target_short_side=TARGET_SHORT_SIDE):
    if not width or not height or width <= 0 or height <= 0:
        return False
    return min(width, height) < target_short_side


def get_ai_max_short_side(default=REALESRGAN_MAX_SHORT_SIDE):
    raw = os.environ.get("HASILCONVERT_UPSCALE_AI_MAX_SHORT_SIDE", "").strip()
    if not raw:
        return int(default)
    try:
        value = int(raw)
    except ValueError:
        return int(default)
    return max(0, min(TARGET_SHORT_SIDE, value))


def classify_upscale_mode(
    width,
    height,
    target_short_side=TARGET_SHORT_SIDE,
    ai_max_short_side=None,
):
    if not needs_upscale(width, height, target_short_side=target_short_side):
        return None
    threshold = get_ai_max_short_side() if ai_max_short_side is None else int(ai_max_short_side)
    short_side = min(width, height)
    if short_side <= threshold:
        return "realesrgan"
    return "fast"


def choose_batch_size(
    width,
    height,
    requested_batch_size=None,
    scale=4,
    free_vram_bytes=None,
):
    if requested_batch_size is not None:
        return max(1, int(requested_batch_size))

    free_bytes = free_vram_bytes
    if free_bytes is None:
        try:
            import torch

            if torch.cuda.is_available():
                free_bytes, _ = torch.cuda.mem_get_info()
        except Exception:
            free_bytes = None

    if not free_bytes or free_bytes <= 0:
        return DEFAULT_FALLBACK_BATCH_SIZE

    pixels = max(1, int(width) * int(height))
    scale_int = max(1, int(scale or 4))
    # Estimasi konservatif VRAM per frame FP16 (aktivasi conv + output 4x + workspace cuDNN)
    bytes_per_frame = pixels * (64 * 6 + scale_int * scale_int * 3 * 4) * 2
    budget_bytes = int(free_bytes * 0.45)
    estimated = max(1, budget_bytes // max(1, bytes_per_frame))
    return max(1, min(DEFAULT_MAX_BATCH_SIZE, int(estimated)))


def compute_target_dimensions(width, height, target_short_side=TARGET_SHORT_SIDE):
    if not width or not height or width <= 0 or height <= 0:
        raise ValueError(f"Dimensi video tidak valid: {width}x{height}")
    if width >= height:
        target_h = int(target_short_side)
        scaled_w = width * target_h / height
        target_w = max(2, int(round(scaled_w / 2.0)) * 2)
    else:
        target_w = int(target_short_side)
        scaled_h = height * target_w / width
        target_h = max(2, int(round(scaled_h / 2.0)) * 2)
    return target_w, target_h


def _default_download_file(url, destination):
    req = urllib.request.Request(url, headers={"User-Agent": "HasilConvert/1.0"})
    with urllib.request.urlopen(req, timeout=120) as response, open(destination, "wb") as out:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)


def ensure_model_weights(model_name=DEFAULT_UPSCALE_MODEL, cache_dir=None, downloader=None):
    if model_name not in MODEL_SPECS:
        supported = ", ".join(sorted(MODEL_SPECS))
        raise ValueError(f"Model Real-ESRGAN tidak dikenal: {model_name}. Pilihan: {supported}")

    spec = MODEL_SPECS[model_name]
    models_dir = cache_dir or os.path.join(_SCRIPT_DIR, ".models")
    os.makedirs(models_dir, exist_ok=True)
    target_path = os.path.join(models_dir, spec["filename"])
    if os.path.isfile(target_path) and os.path.getsize(target_path) > 0:
        return target_path

    download_fn = downloader or _default_download_file
    with _WEIGHT_LOCK:
        if os.path.isfile(target_path) and os.path.getsize(target_path) > 0:
            return target_path
        fd, tmp_path = tempfile.mkstemp(prefix=".realesrgan_", suffix=".pth", dir=models_dir)
        os.close(fd)
        try:
            print(f"Mengunduh bobot Real-ESRGAN ({model_name})...", flush=True)
            download_fn(spec["url"], tmp_path)
            if not os.path.isfile(tmp_path) or os.path.getsize(tmp_path) == 0:
                raise RuntimeError(f"File bobot Real-ESRGAN kosong setelah diunduh: {model_name}")
            os.replace(tmp_path, target_path)
        except Exception:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
            raise
    return target_path


def _build_realesrgan_model(spec):
    import torch
    from torch import nn
    from torch.nn import functional as F

    if spec["arch"] == "srvgg":
        class SRVGGNetCompact(nn.Module):
            def __init__(self, num_in_ch=3, num_out_ch=3, num_feat=64,
                         num_conv=16, upscale=4, act_type="prelu"):
                super().__init__()
                self.upscale = upscale
                self.body = nn.ModuleList()
                self.body.append(nn.Conv2d(num_in_ch, num_feat, 3, 1, 1))
                self.body.append(self._make_act(act_type, num_feat))
                for _ in range(num_conv):
                    self.body.append(nn.Conv2d(num_feat, num_feat, 3, 1, 1))
                    self.body.append(self._make_act(act_type, num_feat))
                self.body.append(nn.Conv2d(num_feat, num_out_ch * upscale * upscale, 3, 1, 1))
                self.upsampler = nn.PixelShuffle(upscale)

            @staticmethod
            def _make_act(act_type, num_feat):
                if act_type == "relu":
                    return nn.ReLU(inplace=True)
                if act_type == "leakyrelu":
                    return nn.LeakyReLU(negative_slope=0.1, inplace=True)
                return nn.PReLU(num_parameters=num_feat)

            def forward(self, x):
                out = x
                for layer in self.body:
                    out = layer(out)
                out = self.upsampler(out)
                base = F.interpolate(x, scale_factor=self.upscale, mode="nearest")
                return out + base

        return SRVGGNetCompact(
            num_in_ch=3,
            num_out_ch=3,
            num_feat=spec["num_feat"],
            num_conv=spec["num_conv"],
            upscale=spec["scale"],
            act_type=spec.get("act_type", "prelu"),
        )

    if spec["arch"] == "rrdb":
        class ResidualDenseBlock(nn.Module):
            def __init__(self, num_feat=64, num_grow_ch=32):
                super().__init__()
                self.conv1 = nn.Conv2d(num_feat, num_grow_ch, 3, 1, 1)
                self.conv2 = nn.Conv2d(num_feat + num_grow_ch, num_grow_ch, 3, 1, 1)
                self.conv3 = nn.Conv2d(num_feat + 2 * num_grow_ch, num_grow_ch, 3, 1, 1)
                self.conv4 = nn.Conv2d(num_feat + 3 * num_grow_ch, num_grow_ch, 3, 1, 1)
                self.conv5 = nn.Conv2d(num_feat + 4 * num_grow_ch, num_feat, 3, 1, 1)
                self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

            def forward(self, x):
                x1 = self.lrelu(self.conv1(x))
                x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
                x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
                x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
                x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
                return x5 * 0.2 + x

        class RRDB(nn.Module):
            def __init__(self, num_feat, num_grow_ch=32):
                super().__init__()
                self.rdb1 = ResidualDenseBlock(num_feat, num_grow_ch)
                self.rdb2 = ResidualDenseBlock(num_feat, num_grow_ch)
                self.rdb3 = ResidualDenseBlock(num_feat, num_grow_ch)

            def forward(self, x):
                out = self.rdb1(x)
                out = self.rdb2(out)
                out = self.rdb3(out)
                return out * 0.2 + x

        class RRDBNet(nn.Module):
            def __init__(self, num_in_ch=3, num_out_ch=3, scale=4,
                         num_feat=64, num_block=23, num_grow_ch=32):
                super().__init__()
                self.scale = scale
                in_ch = num_in_ch * 4 if scale == 2 else num_in_ch
                self.conv_first = nn.Conv2d(in_ch, num_feat, 3, 1, 1)
                self.body = nn.Sequential(
                    *(RRDB(num_feat=num_feat, num_grow_ch=num_grow_ch) for _ in range(num_block))
                )
                self.conv_body = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
                self.conv_up1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
                self.conv_up2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
                self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
                self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
                self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

            def forward(self, x):
                feat = F.pixel_unshuffle(x, 2) if self.scale == 2 else x
                feat = self.conv_first(feat)
                body_feat = self.conv_body(self.body(feat))
                feat = feat + body_feat
                feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode="nearest")))
                feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode="nearest")))
                return self.conv_last(self.lrelu(self.conv_hr(feat)))

        return RRDBNet(
            num_in_ch=3,
            num_out_ch=3,
            scale=spec["scale"],
            num_feat=spec["num_feat"],
            num_block=spec["num_block"],
            num_grow_ch=spec["num_grow_ch"],
        )

    raise ValueError(f"Arsitektur model tidak didukung: {spec['arch']}")


def _load_state_dict(weights_path):
    import torch

    try:
        checkpoint = torch.load(weights_path, map_location="cpu", weights_only=True)
    except TypeError:
        checkpoint = torch.load(weights_path, map_location="cpu")
    if isinstance(checkpoint, dict):
        if "params_ema" in checkpoint:
            return checkpoint["params_ema"]
        if "params" in checkpoint:
            return checkpoint["params"]
    return checkpoint


class RealESRGANFrameUpscaler:
    """Pure-PyTorch CUDA Real-ESRGAN frame batch upscaler with Tensor Core NHWC, GPU YUV420p, and OOM tiling."""

    def __init__(self, model_name=DEFAULT_UPSCALE_MODEL, cache_dir=None,
                 tile_size=0, tile_pad=16, output_pix_fmt="yuv420p"):
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU tidak tersedia untuk PyTorch Real-ESRGAN.")
        if model_name not in MODEL_SPECS:
            raise ValueError(f"Model Real-ESRGAN tidak dikenal: {model_name}")

        self.model_name = model_name
        self.spec = MODEL_SPECS[model_name]
        self.scale = self.spec["scale"]
        self.tile_size = tile_size
        self.tile_pad = tile_pad
        self.device = torch.device("cuda")
        self.half = True
        self.output_pix_fmt = output_pix_fmt if output_pix_fmt in ("yuv420p", "rgb24") else "yuv420p"
        self.channels_last = True

        torch.backends.cudnn.benchmark = True
        if hasattr(torch.backends.cuda, "matmul"):
            torch.backends.cuda.matmul.allow_tf32 = True
        if hasattr(torch.backends.cudnn, "allow_tf32"):
            torch.backends.cudnn.allow_tf32 = True

        weights_path = ensure_model_weights(model_name, cache_dir=cache_dir)
        model = _build_realesrgan_model(self.spec)
        state_dict = _load_state_dict(weights_path)
        model.load_state_dict(state_dict, strict=True)
        model.eval()
        model = model.to(self.device)
        if self.half:
            model = model.half()
        try:
            model = model.to(memory_format=torch.channels_last)
        except Exception:
            self.channels_last = False

        compile_flag = os.environ.get("HASILCONVERT_UPSCALE_COMPILE", "").strip().lower()
        if compile_flag in ("1", "true", "yes", "on") and hasattr(torch, "compile"):
            try:
                model = torch.compile(model, dynamic=True)
            except Exception:
                pass
        self.model = model

    def _run_model(self, tensor, allow_tile_fallback=True):
        import torch
        from torch.nn import functional as F

        mod_pad_h = 0
        mod_pad_w = 0
        if self.scale == 2:
            _, _, h, w = tensor.shape
            mod_pad_h = (2 - h % 2) % 2
            mod_pad_w = (2 - w % 2) % 2
            if mod_pad_h or mod_pad_w:
                tensor = F.pad(tensor, (0, mod_pad_w, 0, mod_pad_h), mode="reflect")
                if self.channels_last:
                    tensor = tensor.contiguous(memory_format=torch.channels_last)

        if self.tile_size and self.tile_size > 0:
            output = self._run_tiled(tensor, self.tile_size)
        else:
            try:
                output = self.model(tensor)
            except RuntimeError as error:
                if "out of memory" not in str(error).lower():
                    raise
                torch.cuda.empty_cache()
                if not allow_tile_fallback:
                    raise
                # Hanya fallback tiling untuk frame ini tanpa mengunci permanen video lebih kecil
                output = self._run_tiled(tensor, 512)

        if mod_pad_h:
            output = output[:, :, :-mod_pad_h * self.scale, :]
        if mod_pad_w:
            output = output[:, :, :, :-mod_pad_w * self.scale]
        return output

    def _run_tiled(self, tensor, tile_size):
        import torch

        batch, channels, height, width = tensor.shape
        out_h = height * self.scale
        out_w = width * self.scale
        output = tensor.new_zeros((batch, channels, out_h, out_w))
        tiles_x = math.ceil(width / tile_size)
        tiles_y = math.ceil(height / tile_size)
        for ty in range(tiles_y):
            for tx in range(tiles_x):
                x0 = tx * tile_size
                y0 = ty * tile_size
                x1 = min(x0 + tile_size, width)
                y1 = min(y0 + tile_size, height)

                x0_pad = max(x0 - self.tile_pad, 0)
                y0_pad = max(y0 - self.tile_pad, 0)
                x1_pad = min(x1 + self.tile_pad, width)
                y1_pad = min(y1 + self.tile_pad, height)

                tile_in = tensor[:, :, y0_pad:y1_pad, x0_pad:x1_pad]
                if self.channels_last:
                    tile_in = tile_in.contiguous(memory_format=torch.channels_last)
                tile_out = self.model(tile_in)

                ox0 = x0 * self.scale
                oy0 = y0 * self.scale
                ox1 = x1 * self.scale
                oy1 = y1 * self.scale

                tx0 = (x0 - x0_pad) * self.scale
                ty0 = (y0 - y0_pad) * self.scale
                tx1 = (x1 - x0_pad) * self.scale
                ty1 = (y1 - y0_pad) * self.scale

                output[:, :, oy0:oy1, ox0:ox1] = tile_out[:, :, ty0:ty1, tx0:tx1]
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return output

    @staticmethod
    def _rgb_tensor_to_yuv420p_bytes(out, num_frames):
        """Convert clamped (N, 3, H, W) RGB [0..1] tensor to contiguous BT.601 YUV420p bytes."""
        import torch
        from torch.nn import functional as F

        r = out[:, 0]
        g = out[:, 1]
        b = out[:, 2]
        y = (65.481 * r + 128.553 * g + 24.966 * b + 16.0).round_().clamp_(16.0, 235.0).to(torch.uint8)

        chroma = F.avg_pool2d(out, kernel_size=2, stride=2)
        rc = chroma[:, 0]
        gc = chroma[:, 1]
        bc = chroma[:, 2]
        u = (-37.797 * rc - 74.203 * gc + 112.0 * bc + 128.0).round_().clamp_(16.0, 240.0).to(torch.uint8)
        v = (112.0 * rc - 93.786 * gc - 18.214 * bc + 128.0).round_().clamp_(16.0, 240.0).to(torch.uint8)

        yuv = torch.cat(
            (
                y.reshape(num_frames, -1),
                u.reshape(num_frames, -1),
                v.reshape(num_frames, -1),
            ),
            dim=1,
        ).contiguous()
        return yuv.cpu().numpy().tobytes()

    def upscale_batch(self, raw_batch, src_w, src_h, target_w, target_h, num_frames):
        import numpy as np
        import torch
        from torch.nn import functional as F

        frames = np.frombuffer(raw_batch, dtype=np.uint8).reshape(num_frames, src_h, src_w, 3)
        cpu_tensor = torch.from_numpy(frames.copy())
        if self.device.type == "cuda":
            try:
                cpu_tensor = cpu_tensor.pin_memory()
            except Exception:
                pass
        tensor = cpu_tensor.to(self.device, non_blocking=True)
        # (N, H, W, 3) -> permute(0, 3, 1, 2) sudah berformat NHWC (channels_last) tanpa salin ulang
        tensor = tensor.permute(0, 3, 1, 2)
        if self.channels_last:
            tensor = tensor.contiguous(memory_format=torch.channels_last)
        else:
            tensor = tensor.contiguous()
        tensor = tensor.half().div_(255.0) if self.half else tensor.float().div_(255.0)

        with torch.inference_mode():
            out = self._run_model(tensor, allow_tile_fallback=(num_frames == 1))
            if out.shape[2] != target_h or out.shape[3] != target_w:
                try:
                    out = F.interpolate(
                        out,
                        size=(target_h, target_w),
                        mode="bilinear",
                        align_corners=False,
                        antialias=True,
                    )
                except (RuntimeError, TypeError):
                    out = F.interpolate(
                        out.float(),
                        size=(target_h, target_w),
                        mode="bilinear",
                        align_corners=False,
                    )
            out = out.clamp_(0.0, 1.0)
            if self.output_pix_fmt == "yuv420p" and target_h % 2 == 0 and target_w % 2 == 0:
                return self._rgb_tensor_to_yuv420p_bytes(out, num_frames)
            out = out.mul_(255.0).round_().to(torch.uint8)
            out = out.permute(0, 2, 3, 1).contiguous().cpu().numpy()
        return out.tobytes()


def get_cached_upscaler(model_name=DEFAULT_UPSCALE_MODEL, cache_dir=None):
    key = (model_name, cache_dir)
    with _MODEL_CACHE_LOCK:
        upscaler = _MODEL_CACHE.get(key)
        if upscaler is None:
            upscaler = RealESRGANFrameUpscaler(model_name=model_name, cache_dir=cache_dir)
            _MODEL_CACHE[key] = upscaler
        return upscaler


def _read_exact(stream, size):
    chunks = []
    remaining = size
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _queue_put_cancellable(q, item, stop_event):
    while not stop_event.is_set():
        try:
            q.put(item, timeout=0.1)
            return True
        except queue.Full:
            continue
    return False


def upscale_video_to_hevc(
    input_path,
    output_path,
    width,
    height,
    fps=None,
    duration=None,
    model_name=DEFAULT_UPSCALE_MODEL,
    encoder_args=None,
    progress_callback: Optional[Callable[[float], None]] = None,
    frame_upscaler=None,
    gpu_lock=None,
    batch_size=None,
    target_short_side=TARGET_SHORT_SIDE,
):
    """Upscale video frames via Real-ESRGAN and stream asynchronously into an HEVC ffmpeg encoder."""
    target_w, target_h = compute_target_dimensions(width, height, target_short_side)
    effective_fps = float(fps) if (fps and fps > 0 and math.isfinite(fps)) else 30.0
    fps_str = f"{effective_fps:.6f}".rstrip("0").rstrip(".") or "30"
    hevc_args = list(encoder_args) if encoder_args else [
        "-c:v", "hevc_nvenc", "-preset", "p7", "-tune", "hq",
        "-rc", "vbr", "-cq", "29", "-b:v", "0",
        "-multipass", "fullres", "-rc-lookahead", "32",
        "-spatial-aq", "1", "-temporal-aq", "1", "-aq-strength", "8",
        "-bf", "3", "-b_ref_mode", "middle",
        "-tag:v", "hvc1", "-movflags", "+faststart",
    ]

    decode_cmd = [
        "ffmpeg", "-hide_banner", "-v", "error", "-nostdin", "-fflags", "+genpts",
        "-i", input_path,
        "-map", "0:v:0",
        "-r", fps_str,
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]

    frame_bytes = int(width) * int(height) * 3
    expected_frames = max(1, int(round(duration * effective_fps))) if (duration and duration > 0) else None
    lock = gpu_lock or _GPU_UPSCALE_LOCK

    with lock:
        decoder = None
        encoder = None
        dec_stderr = []
        enc_stderr = []
        dec_err_thread = None
        enc_err_thread = None
        reader_thread = None
        writer_thread = None
        stop_event = threading.Event()
        stage_errors = []
        try:
            upscaler = frame_upscaler or get_cached_upscaler(model_name=model_name)
            output_pix_fmt = getattr(upscaler, "output_pix_fmt", "rgb24")
            if output_pix_fmt == "yuv420p" and (target_h % 2 != 0 or target_w % 2 != 0):
                output_pix_fmt = "rgb24"
            model_scale = getattr(upscaler, "scale", MODEL_SPECS.get(model_name, {}).get("scale", 4))
            initial_batch = choose_batch_size(
                width,
                height,
                requested_batch_size=batch_size,
                scale=model_scale,
            )

            encode_cmd = [
                "ffmpeg", "-hide_banner", "-y", "-nostdin", "-v", "error",
                "-f", "rawvideo", "-pix_fmt", output_pix_fmt,
                "-s", f"{target_w}x{target_h}",
                "-r", fps_str,
                "-i", "-",
                "-i", input_path,
                "-map", "0:v:0", "-map", "1:a?",
                *hevc_args,
                "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "96k",
                output_path,
            ]

            decoder = subprocess.Popen(
                decode_cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            encoder = subprocess.Popen(
                encode_cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )

            def _drain(pipe, sink):
                if pipe is None:
                    return
                try:
                    data = pipe.read()
                    if data:
                        sink.append(data)
                except Exception:
                    pass

            dec_err_thread = threading.Thread(target=_drain, args=(decoder.stderr, dec_stderr), daemon=True)
            enc_err_thread = threading.Thread(target=_drain, args=(encoder.stderr, enc_stderr), daemon=True)
            dec_err_thread.start()
            enc_err_thread.start()

            read_queue = queue.Queue(maxsize=2)
            write_queue = queue.Queue(maxsize=2)
            batch_size_ref = [initial_batch]

            def _reader_loop():
                try:
                    while not stop_event.is_set():
                        target_batch = max(1, batch_size_ref[0])
                        raw_chunk = _read_exact(decoder.stdout, frame_bytes * target_batch)
                        if not raw_chunk:
                            break
                        usable_frames = len(raw_chunk) // frame_bytes
                        if usable_frames <= 0:
                            break
                        raw_chunk = raw_chunk[: usable_frames * frame_bytes]
                        if not _queue_put_cancellable(read_queue, (raw_chunk, usable_frames), stop_event):
                            break
                except Exception as error:
                    if not stop_event.is_set():
                        stage_errors.append(error)
                        stop_event.set()
                finally:
                    try:
                        read_queue.put_nowait(None)
                    except queue.Full:
                        pass

            def _writer_loop():
                try:
                    while True:
                        try:
                            chunk = write_queue.get(timeout=0.1)
                        except queue.Empty:
                            if stop_event.is_set():
                                break
                            continue
                        if chunk is None:
                            break
                        encoder.stdin.write(chunk)
                except Exception as error:
                    if not stop_event.is_set():
                        stage_errors.append(error)
                        stop_event.set()
                finally:
                    if encoder is not None and encoder.stdin is not None:
                        try:
                            encoder.stdin.close()
                        except Exception:
                            pass

            reader_thread = threading.Thread(target=_reader_loop, daemon=True)
            writer_thread = threading.Thread(target=_writer_loop, daemon=True)
            reader_thread.start()
            writer_thread.start()

            def _upscale_chunk_with_backoff(raw_chunk, usable_frames):
                offset_frames = 0
                parts = []
                while offset_frames < usable_frames:
                    step = min(batch_size_ref[0], usable_frames - offset_frames)
                    sub_chunk = raw_chunk[
                        offset_frames * frame_bytes : (offset_frames + step) * frame_bytes
                    ]
                    try:
                        parts.append(
                            upscaler.upscale_batch(
                                sub_chunk, width, height, target_w, target_h, step
                            )
                        )
                        offset_frames += step
                    except RuntimeError as error:
                        if "out of memory" in str(error).lower() and step > 1:
                            batch_size_ref[0] = max(1, step // 2)
                            continue
                        raise
                return parts[0] if len(parts) == 1 else b"".join(parts)

            processed_frames = 0
            while not stop_event.is_set():
                try:
                    item = read_queue.get(timeout=0.1)
                except queue.Empty:
                    if not reader_thread.is_alive():
                        break
                    continue
                if item is None:
                    break
                raw_chunk, usable_frames = item
                out_bytes = _upscale_chunk_with_backoff(raw_chunk, usable_frames)
                if not _queue_put_cancellable(write_queue, out_bytes, stop_event):
                    break
                processed_frames += usable_frames
                if progress_callback is not None:
                    if expected_frames:
                        percent = min(99.0, processed_frames / expected_frames * 99.0)
                    else:
                        percent = None
                    try:
                        progress_callback(percent)
                    except Exception:
                        pass

            if not stop_event.is_set():
                _queue_put_cancellable(write_queue, None, stop_event)
            reader_thread.join(timeout=5.0)
            writer_thread.join(timeout=15.0)

            if stage_errors:
                raise stage_errors[0]

            decoder.wait()
            encoder.wait()
            dec_err_thread.join(timeout=5.0)
            enc_err_thread.join(timeout=5.0)

            if processed_frames == 0:
                raise RuntimeError("Tidak ada frame video yang berhasil didecode untuk Real-ESRGAN.")
            if decoder.returncode != 0:
                detail = b"".join(dec_stderr).decode("utf-8", errors="replace").strip()
                raise RuntimeError(detail or f"Decode ffmpeg gagal (code {decoder.returncode})")
            if encoder.returncode != 0:
                detail = b"".join(enc_stderr).decode("utf-8", errors="replace").strip()
                raise RuntimeError(detail or f"Encode ffmpeg gagal (code {encoder.returncode})")
            return True, ""
        except Exception as error:
            stop_event.set()
            if output_path and os.path.exists(output_path):
                try:
                    os.remove(output_path)
                except OSError:
                    pass
            return False, str(error)
        finally:
            stop_event.set()
            for proc in (decoder, encoder):
                if proc is None:
                    continue
                if proc.poll() is None:
                    try:
                        proc.kill()
                        proc.wait(timeout=5.0)
                    except Exception:
                        pass
                for stream in (getattr(proc, "stdin", None), getattr(proc, "stdout", None), getattr(proc, "stderr", None)):
                    if stream is not None:
                        try:
                            stream.close()
                        except Exception:
                            pass
            for thread in (reader_thread, writer_thread, dec_err_thread, enc_err_thread):
                if thread is not None and thread.is_alive():
                    thread.join(timeout=2.0)
