# HasilConvert

HasilConvert extracts and converts media files, then preserves the results in archives on Google Drive.

## Processing and handoff

**Grup arsip**:
A set of processed or preserved files packaged together as one 7z archive.

**Folder parsial**:
A source folder whose contents have been saved in one or more archive groups while other contents still await processing or archiving.

**Unit sumber**:
A source folder, file, or multipart archive group handled as one item and identified across sessions by its names and fingerprint.

**Catatan handoff**:
An encrypted record of which source items have been saved and which remain, so a later session can continue the work with the same password.

**Checkpoint**:
A completed or preserved source item packaged in a 7z group and recorded in the encrypted handoff, so a later session can skip saved work and retry unfinished work.

**Bagian volume 7z**:
One file in a split 7z archive; all parts are needed to restore that archive.

## Video quality

**Resolusi standar 720p**:
The normalized video target where the shortest display side is 720 pixels (preserving orientation for both landscape and portrait videos).

**Upscale Real-ESRGAN**:
AI super-resolution applied on Colab CUDA GPUs to videos whose shortest display side is below **Resolusi standar 720p**, then encoded to HEVC without the 30% size-reduction rejection rule.

