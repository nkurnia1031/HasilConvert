# Standalone Hybrid Real-ESRGAN & Fast Lanczos+CAS video upscaling on Colab GPU

Video upscaling is separated from the main `jalan.py` convert-and-image-compression pipeline into a dedicated Colab cell (`upscale.py`). `jalan.py` only performs standard 720p HEVC conversion and image compression, and skips the top-level `upscale/` folder inside `colab_belum`. `upscale.py` exclusively targets `colab_belum/upscale`, processes videos locally on Colab SSD, verifies each encoded `.mp4`, and immediately uploads each finished file atomically to `colab/upscale` on Google Drive without waiting for 2000 MiB 7z grouping.

To balance speed and watchable visual quality on power-limited Colab GPUs (e.g., Tesla T4 70W), upscaling uses a hybrid threshold (`REALESRGAN_MAX_SHORT_SIDE = 570`, i.e., a gap of at least 150px below 720p; overridable via `--mode ai|fast|hybrid` or `HASILCONVERT_UPSCALE_AI_MAX_SHORT_SIDE`):

- **At or below 570p** (`min(w, h) <= 570`, gap >= 150p from 720p, e.g., 360p/480p/540p): upscaled with pure-PyTorch Real-ESRGAN (`realesr-general-x4v3` by default; `realesr-animevideov3` was rejected as default because its 16-conv output was less clean on live-action video) using `channels_last` (NHWC) Tensor Core execution, `cudnn.benchmark`, pinned host memory, FP16 anti-aliased downscaling, GPU BT.601 RGB-to-YUV420p conversion, adaptive VRAM-aware batch sizing with gradual OOM halving, and a 3-stage asynchronous decode/upscale/encode pipeline.
- **Above 570p up to 719p** (`570 < min(w, h) < 720`, gap < 150p from 720p, e.g., `608x1080 -> 720x1278`): upscaled via FFmpeg NVDEC + light denoise (`hqdn3d=1.5:1.5:4:4`) + accurate Lanczos (`lanczos+accurate_rnd+full_chroma_int`) + Contrast Adaptive Sharpening (`cas=0.45`) into `hevc_nvenc`.

Both upscale paths output 720p HEVC (`hevc_nvenc -cq 29` + AAC `96k`) and bypass the 30% size-reduction filter while requiring full decode verification; if upscaling or upload fails, the original file in `colab_belum/upscale` is preserved.

## Considered Options

- **Run upscaling inline inside `jalan.py` alongside convert & rolling 7z grouping**: Rejected after field testing because mixing slow GPU-heavy upscaling with fast convert/image batches and size-triggered 7z grouping complicated scheduling and slowed down regular conversion runs.
- **Install upstream `realesrgan` + `basicsr` packages**: Rejected because `basicsr` breaks on newer `torchvision`/PyTorch 2.x releases and adds slow Colab setup dependencies.
- **Extract frames to disk before upscaling**: Rejected because long videos can exhaust Colab's temporary disk quota.
- **Use `realesr-animevideov3` (16-conv) as default AI model**: Rejected after side-by-side testing because `realesr-general-x4v3` produced noticeably cleaner output on live-action video.
- **Fallback to plain bicubic `ffmpeg` upscale on Real-ESRGAN error**: Rejected so failures on low-resolution (<=570p) videos preserve the original file and surface the error clearly.
