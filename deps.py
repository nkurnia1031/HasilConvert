import importlib
import os
import shutil
import subprocess
import sys

IS_WINDOWS = os.name == "nt"

PACKAGE_MANAGERS = (
    ("apt-get", "apt"),
    ("dnf", "dnf"),
    ("yum", "yum"),
    ("pacman", "pacman"),
    ("apk", "apk"),
    ("brew", "brew"),
    ("winget", "winget"),
    ("choco", "choco"),
)

PACKAGE_MAP = {
    "apt": {
        "ffmpeg": "ffmpeg",
        "ffprobe": "ffmpeg",
        "imagemagick": "imagemagick",
        "7z": "p7zip-full",
        "unar": "unar",
    },
    "dnf": {
        "ffmpeg": "ffmpeg",
        "ffprobe": "ffmpeg",
        "imagemagick": "ImageMagick",
        "7z": "p7zip-plugins",
        "unar": "unar",
    },
    "yum": {
        "ffmpeg": "ffmpeg",
        "ffprobe": "ffmpeg",
        "imagemagick": "ImageMagick",
        "7z": "p7zip-plugins",
        "unar": "unar",
    },
    "pacman": {
        "ffmpeg": "ffmpeg",
        "ffprobe": "ffmpeg",
        "imagemagick": "imagemagick",
        "7z": "p7zip",
        "unar": "unar",
    },
    "apk": {
        "ffmpeg": "ffmpeg",
        "ffprobe": "ffmpeg",
        "imagemagick": "imagemagick",
        "7z": "p7zip",
        "unar": "unar",
    },
    "brew": {
        "ffmpeg": "ffmpeg",
        "ffprobe": "ffmpeg",
        "imagemagick": "imagemagick",
        "7z": "p7zip",
        "unar": "unar",
    },
    "winget": {
        "ffmpeg": "Gyan.FFmpeg",
        "ffprobe": "Gyan.FFmpeg",
        "imagemagick": "ImageMagick.ImageMagick",
        "7z": "7zip.7zip",
    },
    "choco": {
        "ffmpeg": "ffmpeg",
        "ffprobe": "ffmpeg",
        "imagemagick": "imagemagick",
        "7z": "7zip",
        "unar": "unar",
    },
}


def is_tool_available(name):
    if name == "imagemagick":
        return bool(shutil.which("mogrify") or shutil.which("magick"))
    return bool(shutil.which(name))


def detect_package_manager():
    for binary, manager in PACKAGE_MANAGERS:
        if shutil.which(binary):
            return manager
    return None


def _with_sudo(cmd):
    if not IS_WINDOWS and hasattr(os, "geteuid") and os.geteuid() != 0:
        sudo = shutil.which("sudo")
        if sudo:
            return [sudo] + cmd
    return cmd


def ensure_python_dependencies(requirements_file=None):
    """Install Python dependencies from requirements.txt when missing."""
    if requirements_file is None:
        requirements_file = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "requirements.txt"
        )

    if os.path.isfile(requirements_file):
        base_cmd = [sys.executable, "-m", "pip", "install", "-r", requirements_file]
        print(f"Dependensi Python belum lengkap. Menjalankan: {' '.join(base_cmd)}")
    else:
        base_cmd = [sys.executable, "-m", "pip", "install", "rich>=13.9,<16"]
        print(f"Dependensi Python belum lengkap. Menjalankan: {' '.join(base_cmd)}")

    result = subprocess.run(base_cmd, stderr=subprocess.PIPE, text=True)
    if result.returncode != 0 and result.stderr and "externally-managed-environment" in result.stderr:
        retry_cmd = base_cmd + ["--break-system-packages"]
        result = subprocess.run(retry_cmd, stderr=subprocess.PIPE, text=True)

    if result.returncode != 0:
        if result.stderr:
            print(result.stderr, end="" if result.stderr.endswith("\n") else "\n")
        return False

    importlib.invalidate_caches()
    return True


def _build_install_commands(manager, packages):
    if manager == "apt":
        return [
            _with_sudo(["apt-get", "update"]),
            _with_sudo(["apt-get", "install", "-y"] + packages),
        ]
    if manager == "dnf":
        return [_with_sudo(["dnf", "install", "-y"] + packages)]
    if manager == "yum":
        return [_with_sudo(["yum", "install", "-y"] + packages)]
    if manager == "pacman":
        return [_with_sudo(["pacman", "-S", "--noconfirm"] + packages)]
    if manager == "apk":
        return [_with_sudo(["apk", "add"] + packages)]
    if manager == "brew":
        return [["brew", "install"] + packages]
    if manager == "winget":
        return [
            [
                "winget",
                "install",
                "--id",
                pkg,
                "-e",
                "--accept-package-agreements",
                "--accept-source-agreements",
            ]
            for pkg in packages
        ]
    if manager == "choco":
        return [["choco", "install", "-y"] + packages]
    return []


def ensure_dependencies(required):
    """Ensure required external CLI tools are installed, installing missing ones first."""
    missing = [tool for tool in required if not is_tool_available(tool)]
    if not missing:
        return True

    manager = detect_package_manager()
    if not manager:
        print(
            f"Dependensi belum terpasang ({', '.join(missing)}), "
            "dan package manager tidak ditemukan untuk instalasi otomatis."
        )
        return False

    pkg_map = PACKAGE_MAP.get(manager, {})
    packages = []
    unmapped = []
    for tool in missing:
        pkg = pkg_map.get(tool)
        if not pkg:
            unmapped.append(tool)
        elif pkg not in packages:
            packages.append(pkg)

    if unmapped:
        print(
            f"Peringatan: paket untuk {', '.join(unmapped)} tidak diketahui pada {manager}."
        )

    if not packages:
        return False

    print(
        f"Dependensi belum terpasang ({', '.join(missing)}). "
        f"Menjalankan instalasi ({', '.join(packages)})..."
    )
    for cmd in _build_install_commands(manager, packages):
        result = subprocess.run(cmd)
        if result.returncode != 0:
            print(f"Gagal menjalankan instalasi: {' '.join(cmd)}")
            return False

    still_missing = [tool for tool in required if not is_tool_available(tool)]
    if still_missing:
        print(f"Dependensi masih belum tersedia setelah instalasi: {', '.join(still_missing)}")
        return False

    return True
