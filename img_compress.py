import argparse
import os
import re
import shutil
import stat
import subprocess
import tempfile
import zipfile


MAX_WIDTH = 1200
QUALITY = "80%"
RECODE_MARKER = "_recode"

FORMAT_ROW_RE = re.compile(
    r"^\s*([A-Z0-9]+)\*?\s+([A-Z0-9]+)\s+([r-][w-][+-])(?:\s|$)"
)

# These coders produce vector artwork, documents, video, or ImageMagick's
# synthetic images instead of ordinary raster image files.
NON_RASTER_CODERS = {
    "AI", "CGM", "DOT", "DXF", "EPDF", "EPS", "EPS2", "EPS3", "EPT",
    "FIG", "HPGL", "HTML", "MVG", "MSVG", "PCL", "PDF", "PLT", "POV",
    "PS", "PS2", "PS3", "SVG", "SVGZ", "VIDEO", "WMF", "WPG", "XPS",
}
PSEUDO_FORMATS = {
    "CANVAS", "CAPTION", "CLIPBOARD", "FD", "FILE", "GRADIENT", "LABEL",
    "MPR", "NULL", "PANGO", "PLASMA", "SCAN", "STREAM", "TILE", "XC",
}


def find_mogrify_command():
    mogrify = shutil.which("mogrify")
    if mogrify:
        return [mogrify]

    magick = shutil.which("magick")
    if magick:
        return [magick, "mogrify"]

    return None


def find_identify_command():
    magick = shutil.which("magick")
    if magick:
        return [magick, "identify"]

    identify = shutil.which("identify")
    if identify:
        return [identify]

    return None


def get_supported_image_extensions(mogrify_command):
    result = subprocess.run(
        mogrify_command + ["-list", "format"],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        detail = result.stderr.strip() or "unknown error"
        raise RuntimeError(f"Tidak bisa membaca daftar format ImageMagick: {detail}")

    supported = set()
    for line in result.stdout.splitlines():
        match = FORMAT_ROW_RE.match(line)
        if not match:
            continue

        alias, coder, mode = match.groups()
        if mode[0] != "r" or mode[1] != "w":
            continue
        if (coder in NON_RASTER_CODERS and alias != "APNG") or alias in PSEUDO_FORMATS:
            continue

        supported.add(f".{alias.lower()}")

    return supported


def get_frame_dimensions(image_path, identify_command):
    result = subprocess.run(
        identify_command + [
            "-regard-warnings",
            "-format",
            "%w %h\\n",
            os.path.abspath(image_path),
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0 or not result.stdout.strip():
        detail = result.stderr.strip() or "output kosong"
        raise RuntimeError(f"Verifikasi gambar gagal: {detail}")

    dimensions = []
    for line in result.stdout.splitlines():
        parts = line.split()
        if len(parts) != 2:
            raise RuntimeError(f"Dimensi gambar tidak dikenali: {line!r}")
        dimensions.append((int(parts[0]), int(parts[1])))

    return dimensions


def process_image(image_path, mogrify_command, identify_command):
    image_path = os.path.abspath(image_path)
    image_dir = os.path.dirname(image_path)
    filename = os.path.basename(image_path)
    stem, extension = os.path.splitext(filename)
    recoded_path = os.path.join(image_dir, f"{stem}{RECODE_MARKER}{extension}")

    if RECODE_MARKER in stem.lower():
        print(f"skipped (sudah bertanda {RECODE_MARKER}): {filename}")
        return None
    if os.path.exists(recoded_path):
        print(f"skipped (hasil sudah ada): {os.path.basename(recoded_path)}")
        return None

    temporary_path = None
    try:
        source_dimensions = get_frame_dimensions(image_path, identify_command)

        file_descriptor, temporary_path = tempfile.mkstemp(
            prefix=".img_compress_tmp_", suffix=extension, dir=image_dir
        )
        os.close(file_descriptor)
        shutil.copyfile(image_path, temporary_path)

        result = subprocess.run(
            mogrify_command + [
                "-resize",
                f"{MAX_WIDTH}x>",
                "-quality",
                QUALITY,
                temporary_path,
            ],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            detail = result.stderr.strip() or f"mogrify exit code {result.returncode}"
            raise RuntimeError(detail)
        if not os.path.isfile(temporary_path) or os.path.getsize(temporary_path) == 0:
            raise RuntimeError("mogrify tidak menghasilkan file yang valid")

        recoded_dimensions = get_frame_dimensions(temporary_path, identify_command)
        if len(source_dimensions) != len(recoded_dimensions):
            raise RuntimeError("jumlah frame berubah setelah diproses")
        for (source_width, _), (recoded_width, _) in zip(
            source_dimensions, recoded_dimensions
        ):
            if recoded_width > min(source_width, MAX_WIDTH):
                raise RuntimeError(
                    f"lebar hasil {recoded_width}px melewati batas "
                    f"{min(source_width, MAX_WIDTH)}px"
                )

        if os.path.exists(recoded_path):
            print(f"skipped (hasil muncul saat proses): {os.path.basename(recoded_path)}")
            return None

        source_mode = stat.S_IMODE(os.stat(image_path).st_mode)
        os.chmod(temporary_path, source_mode)
        os.replace(temporary_path, recoded_path)
        temporary_path = None

        os.remove(image_path)
        print(f"Berhasil: {filename} -> {os.path.basename(recoded_path)}")
        return True
    except Exception as error:
        print(f"Gagal memproses {filename}: {error}")
        return False
    finally:
        if temporary_path and os.path.exists(temporary_path):
            try:
                os.remove(temporary_path)
            except OSError:
                pass


def next_images_archive_path(folder):
    archive_path = os.path.join(folder, "images.zip")
    suffix = 2
    while os.path.exists(archive_path):
        archive_path = os.path.join(folder, f"images_{suffix}.zip")
        suffix += 1
    return archive_path


def archive_images_in_folder(folder, supported_extensions):
    temporary_archive = None
    try:
        image_paths = sorted(
            os.path.join(folder, filename)
            for filename in os.listdir(folder)
            if not filename.startswith(".img_compress_tmp_")
            and not filename.startswith(".img_compress_zip_tmp_")
            and os.path.splitext(filename)[1].lower() in supported_extensions
            and os.path.isfile(os.path.join(folder, filename))
        )
        if not image_paths:
            return True

        file_descriptor, temporary_archive = tempfile.mkstemp(
            prefix=".img_compress_zip_tmp_", suffix=".zip", dir=folder
        )
        os.close(file_descriptor)

        with zipfile.ZipFile(
            temporary_archive, "w", compression=zipfile.ZIP_DEFLATED
        ) as archive:
            for image_path in image_paths:
                archive.write(image_path, arcname=os.path.basename(image_path))

        expected_names = [os.path.basename(path) for path in image_paths]
        with zipfile.ZipFile(temporary_archive, "r") as archive:
            if archive.testzip() is not None:
                raise RuntimeError("pemeriksaan CRC ZIP gagal")
            if archive.namelist() != expected_names:
                raise RuntimeError("isi ZIP tidak sesuai dengan daftar gambar")

        archive_path = next_images_archive_path(folder)
        os.replace(temporary_archive, archive_path)
        temporary_archive = None

        for image_path in image_paths:
            os.remove(image_path)
        print(
            f"ZIP dibuat: {os.path.basename(archive_path)} "
            f"({len(image_paths)} gambar)"
        )
        return True
    except Exception as error:
        print(f"Gagal membuat ZIP gambar di {folder}: {error}")
        return False
    finally:
        if temporary_archive and os.path.exists(temporary_archive):
            try:
                os.remove(temporary_archive)
            except OSError:
                pass


def compress_images(source_folder):
    if not os.path.isdir(source_folder):
        print(f"Folder tidak ditemukan: {source_folder}")
        return 2

    mogrify_command = find_mogrify_command()
    if not mogrify_command:
        print("ImageMagick tidak ditemukan: perintah mogrify atau magick tidak tersedia.")
        return 2

    identify_command = find_identify_command()
    if not identify_command:
        print("ImageMagick identify tidak ditemukan; hasil tidak bisa diverifikasi.")
        return 2

    try:
        supported_extensions = get_supported_image_extensions(mogrify_command)
    except RuntimeError as error:
        print(error)
        return 2

    failures = 0
    for root, _, files in os.walk(source_folder):
        for filename in files:
            if filename.startswith(".img_compress_tmp_"):
                continue
            extension = os.path.splitext(filename)[1].lower()
            if extension not in supported_extensions:
                continue
            if RECODE_MARKER in os.path.splitext(filename)[0].lower():
                print(f"skipped (sudah bertanda {RECODE_MARKER}): {filename}")
                continue

            image_path = os.path.join(root, filename)
            if process_image(image_path, mogrify_command, identify_command) is False:
                failures += 1

    archive_failures = 0
    for root, _, _ in os.walk(source_folder):
        if not archive_images_in_folder(root, supported_extensions):
            archive_failures += 1

    return 1 if failures or archive_failures else 0


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Compress supported raster images recursively and archive them per folder."
        )
    )
    parser.add_argument("source_folder", help="folder containing images to process")
    args = parser.parse_args()
    return compress_images(args.source_folder)


if __name__ == "__main__":
    raise SystemExit(main())
