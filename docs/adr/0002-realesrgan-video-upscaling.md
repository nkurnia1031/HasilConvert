# Real-ESRGAN video upscaling on Colab GPU

Videos whose shortest display side is below 720 pixels are upscaled to a 720-pixel shortest side using Real-ESRGAN (`realesr-general-x4v3` by default) when running with a CUDA GPU on Google Colab, and normal videos at or above 720p are normalized to the same shortest-side 720p target so landscape and portrait outputs stay consistent. We implement `SRVGGNetCompact` and `RRDBNet` directly in pure PyTorch on top of Colab's preinstalled CUDA stack and stream raw frames through `ffmpeg` pipes into `hevc_nvenc`, avoiding the fragile `basicsr`/`realesrgan` package chain on PyTorch 2.x and preventing disk blow-up from temporary frame PNGs. Upscaled outputs bypass the 30% size-reduction filter (since upscaling low-resolution video naturally grows bitrate) while still requiring decode verification; if upscaling fails, the video is marked failed and the original file is preserved rather than silently falling back to bicubic scaling.

## Considered Options

- **Install upstream `realesrgan` + `basicsr` packages**: Rejected because `basicsr` breaks on newer `torchvision`/PyTorch 2.x releases and adds slow Colab setup dependencies.
- **Extract frames to disk before upscaling**: Rejected because long videos can exhaust Colab's temporary disk quota.
- **Fallback to plain `ffmpeg` upscale on error**: Rejected because the user prefers preserving the low-resolution original and flagging failure over silently producing a blurry bicubic upscale.
