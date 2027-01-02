# Hybrid Real-ESRGAN & Fast Lanczos+CAS video upscaling on Colab GPU

Videos whose shortest display side is below 720 pixels are upscaled to a 720-pixel shortest side when running with a CUDA GPU on Google Colab, while normal videos at or above 720p are normalized to the same shortest-side 720p target so landscape and portrait outputs stay consistent. To prioritize speed while keeping watchable visual quality on power-limited Colab GPUs (e.g., Tesla T4 70W), upscaling uses a hybrid threshold (`REALESRGAN_MAX_SHORT_SIDE = 570`, i.e., a gap of at least 150px below 720p; overridable via `HASILCONVERT_UPSCALE_AI_MAX_SHORT_SIDE`):

- **At or below 570p** (`min(w, h) <= 570`, gap >= 150p from 720p, e.g., 360p/480p/540p): upscaled with pure-PyTorch Real-ESRGAN (`realesr-general-x4v3` by default; `realesr-animevideov3` was rejected as default because its 16-conv output was less clean on live-action video) using `channels_last` (NHWC) Tensor Core execution, `cudnn.benchmark`, pinned host memory, FP16 anti-aliased downscaling, GPU BT.601 RGB-to-YUV420p conversion, adaptive VRAM-aware batch sizing with gradual OOM halving, and a 3-stage asynchronous decode/upscale/encode pipeline. During parallel GPU runs, heavy Real-ESRGAN jobs are capped at 1 active job in progress at a time while remaining worker slots run convert or fast-upscale jobs.
- **Above 570p up to 719p** (`570 < min(w, h) < 720`, gap < 150p from 720p, e.g., `608x1080 -> 720x1278`): upscaled via FFmpeg NVDEC + light denoise (`hqdn3d=1.5:1.5:4:4`) + accurate Lanczos (`lanczos+accurate_rnd+full_chroma_int`) + Contrast Adaptive Sharpening (`cas=0.45`) into `hevc_nvenc`, running in parallel across worker slots since the scale factor is small and full 4x AI super-resolution adds disproportionate compute cost.

Both upscale paths bypass the 30% size-reduction filter (since upscaling low-resolution video naturally grows bitrate) while still requiring full decode verification; if upscaling fails, the video is marked failed and the original file is preserved rather than silently falling back to an unsharpened bicubic scale.

## Considered Options

- **Install upstream `realesrgan` + `basicsr` packages**: Rejected because `basicsr` breaks on newer `torchvision`/PyTorch 2.x releases and adds slow Colab setup dependencies.
- **Extract frames to disk before upscaling**: Rejected because long videos can exhaust Colab's temporary disk quota.
- **Use `realesr-animevideov3` (16-conv) as default AI model**: Rejected after side-by-side testing because `realesr-general-x4v3` produced noticeably cleaner output on live-action video.
- **Run Real-ESRGAN x4 on videos within 150p of 720p (e.g., 608x1080)**: Superseded by hybrid mode because small-gap upscales run much faster in parallel with `hqdn3d` + Lanczos + `cas=0.45` while remaining clean to watch.
- **Fallback to plain bicubic `ffmpeg` upscale on Real-ESRGAN error**: Rejected so failures on low-resolution (<=570p) videos preserve the original file and surface the error clearly.
