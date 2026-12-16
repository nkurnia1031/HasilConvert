import os
import re
import shutil
import argparse
import subprocess
from getpass import getpass
from sevenzip import run_7z

IS_WINDOWS = os.name == "nt"


def _with_sudo(cmd):
    if not IS_WINDOWS and hasattr(os, "geteuid") and os.geteuid() != 0:
        sudo = shutil.which("sudo")
        if sudo:
            return [sudo] + cmd
    return cmd


def _ensure_dependencies():
    required = ("7z",)
    missing = [tool for tool in required if not shutil.which(tool)]
    if not missing:
        return True

    if shutil.which("apt-get"):
        packages = ["p7zip-full" if tool == "7z" else tool for tool in missing]
        print(f"Dependensi belum terpasang ({', '.join(missing)}). Menjalankan instalasi ({', '.join(packages)})...")
        subprocess.run(_with_sudo(["apt-get", "update"]))
        return subprocess.run(_with_sudo(["apt-get", "install", "-y"] + packages)).returncode == 0
    if shutil.which("dnf"):
        packages = ["p7zip-plugins" if tool == "7z" else tool for tool in missing]
        return subprocess.run(_with_sudo(["dnf", "install", "-y"] + packages)).returncode == 0
    if shutil.which("pacman"):
        packages = ["p7zip" if tool == "7z" else tool for tool in missing]
        return subprocess.run(_with_sudo(["pacman", "-S", "--noconfirm"] + packages)).returncode == 0
    if shutil.which("brew"):
        packages = ["p7zip" if tool == "7z" else tool for tool in missing]
        return subprocess.run(["brew", "install"] + packages).returncode == 0
    print(f"Dependensi belum terpasang ({', '.join(missing)}), dan package manager tidak ditemukan.")
    return False


def get_folder_password(folder):
    abs_folder = os.path.abspath(folder)
    name = os.path.basename(abs_folder)
    return name if name else abs_folder


# =============================
# MULTIPART DETECTION
# =============================
def get_multipart_group(filepath):
    folder = os.path.dirname(filepath)
    filename = os.path.basename(filepath)

    rar_match = re.match(r'(.+)\.part\d+\.rar$', filename, re.IGNORECASE)
    if rar_match:
        base = rar_match.group(1)
        return [
            os.path.join(folder, f)
            for f in os.listdir(folder)
            if f.lower().startswith(base.lower()) and (
                re.search(r'\.part\d+\.rar$', f.lower()) or
                re.search(r'\.r\d+$', f.lower())
            )
        ]

    if re.match(r'.+\.r\d+$', filename.lower()):
        base = re.sub(r'\.r\d+$', '', filename, flags=re.IGNORECASE)
        return [
            os.path.join(folder, f)
            for f in os.listdir(folder)
            if f.lower().startswith(base.lower())
        ]

    seven_match = re.match(r'(.+\.7z)\.\d+$', filename, re.IGNORECASE)
    if seven_match:
        base = seven_match.group(1)
        return [
            os.path.join(folder, f)
            for f in os.listdir(folder)
            if f.lower().startswith(base.lower() + '.')
        ]

    zip_part_match = re.match(r'(.+\.zip)\.\d+$', filename, re.IGNORECASE)
    if zip_part_match:
        base = zip_part_match.group(1)
        return [
            os.path.join(folder, f)
            for f in os.listdir(folder)
            if f.lower().startswith(base.lower() + '.')
        ]

    zip_match = re.match(r'(.+)\.zip$', filename, re.IGNORECASE)
    if zip_match:
        base = zip_match.group(1)
        parts = [
            os.path.join(folder, f)
            for f in os.listdir(folder)
            if f.lower().startswith(base.lower()) and (
                f.lower().endswith('.zip') or re.search(r'\.z\d+$', f.lower())
            )
        ]
        return parts if len(parts) > 1 else [filepath]

    return [filepath]


def is_main_part(filename):
    lower = filename.lower()

    # Untuk RAR multipart, cukup proses volume pertama. Pengecekan ini harus
    # dilakukan sebelum endswith('.rar') agar part2, part3, dst. tidak ikut.
    if re.match(r'.+\.part\d+\.rar$', lower):
        return bool(re.match(r'.+\.part0*1\.rar$', lower))

    return (
        lower.endswith('.7z') or
        lower.endswith('.zip') or
        lower.endswith('.rar') or
        lower.endswith('.7z.001') or
        lower.endswith('.zip.001')
    )


def get_extract_folder_name(filename):
    part_rar_match = re.match(r'(.+)\.part\d+\.rar$', filename, re.IGNORECASE)
    if part_rar_match:
        return os.path.basename(part_rar_match.group(1))

    seven_part_match = re.match(r'(.+)\.7z\.\d+$', filename, re.IGNORECASE)
    if seven_part_match:
        return os.path.basename(seven_part_match.group(1))

    zip_part_match = re.match(r'(.+)\.zip\.\d+$', filename, re.IGNORECASE)
    if zip_part_match:
        return os.path.basename(zip_part_match.group(1))

    return os.path.splitext(filename)[0]


# =============================
# RUN COMMAND
# =============================
def run_extract(cmd, folder, quiet=False, password=None):
    if cmd and cmd[0] == '7z':
        return run_7z(cmd, cwd=folder, password=password, quiet=quiet).returncode == 0
    kwargs = {"cwd": folder}
    if quiet:
        kwargs["stdout"] = subprocess.DEVNULL
        kwargs["stderr"] = subprocess.DEVNULL
    result = subprocess.run(cmd, **kwargs)
    return result.returncode == 0


def cleanup_empty_directory(path):
    if not os.path.isdir(path):
        return False

    try:
        if not os.listdir(path):
            os.rmdir(path)
            return True
    except Exception as e:
        print(f'[!] Gagal hapus folder kosong {path}: {e}')

    return False


# =============================
# INTERACTIVE PASSWORD LOOP
# =============================
def try_extract_with_prompt(filepath, cmd_builder, default_password,
                            interactive=True, quiet=False):
    folder = os.path.abspath(os.path.dirname(filepath) or '.')
    filename = os.path.basename(filepath)

    password = default_password
    tried = set()
    tried_dot_pass = False  # Flag agar file .pass hanya dicoba sekali

    while True:
        cmd = cmd_builder(password)

        if not quiet:
            print('=' * 60)
            print(f'[+] Extracting : {filename}')
            print('[+] Password   : [entered]')
            print('-' * 60)

        success = run_extract(
            cmd,
            folder,
            quiet=quiet,
            password=password,
        )

        if success:
            return True

        if not quiet:
            print('[x] Password salah / extract gagal')

        tried.add(password)

        # ===== CEK FILE .pass =====
        pass_file = os.path.join(folder, '.pass')
        if not tried_dot_pass and os.path.isfile(pass_file):
            tried_dot_pass = True
            try:
                with open(pass_file, 'r', encoding='utf-8') as f:
                    dot_password = f.read().strip()

                # Pastikan password dari .pass tidak kosong dan belum pernah dicoba
                if dot_password and dot_password not in tried:
                    if not quiet:
                        print('[!] Menemukan file .pass, mencoba password tersebut')
                    password = dot_password
                    continue
            except Exception as e:
                if not quiet:
                    print(f'[!] Gagal membaca file .pass: {e}')

        if not interactive:
            return False

        # ===== USER INPUT =====
        new_pass = getpass('[?] Masukkan password baru (kosong = skip): ').strip()

        if not new_pass:
            print('[!] Skip archive ini')
            return False

        if new_pass in tried:
            print('[!] Password sudah dicoba')
            continue

        password = new_pass


# =============================
# EXTRACTION
# =============================
def extract_archive(filepath, password=None, interactive=True, quiet=False):
    filepath = os.path.abspath(filepath)
    folder = os.path.dirname(filepath)
    filename = os.path.basename(filepath)

    if not is_main_part(filename):
        if not quiet:
            print(f'[!] Skip non-main part: {filename}')
        return False

    if password is None:
        password = get_folder_password(folder)

    lower = filename.lower()

    base_name = get_extract_folder_name(filename)
    extract_dir = os.path.join(folder, base_name)
    extract_dir_preexisting = os.path.isdir(extract_dir)

    if lower.endswith(('.7z', '.7z.001', '.zip', '.zip.001', '.rar')):
        def builder(_password):
            return [
                '7z', 'x',
                '-y',
                filepath,
                f'-o{extract_dir}',
            ]

    else:
        return False

    success = try_extract_with_prompt(
        filepath, builder, password, interactive=interactive, quiet=quiet
    )

    if success:
        if not quiet:
            print('[OK] Extract berhasil')

        parts = get_multipart_group(filepath)

        for part in parts:
            try:
                os.remove(part)
                if not quiet:
                    print(f'[OK] Hapus: {os.path.basename(part)}')
            except Exception as e:
                if not quiet:
                    print(f'[!] Gagal hapus {part}: {e}')
        return True
    elif not extract_dir_preexisting:
        cleanup_empty_directory(extract_dir)
    return False


# =============================
# SCAN
# =============================
def scan_directory(base_dir, password):
    base_dir = os.path.abspath(base_dir)

    for root, _, files in os.walk(base_dir):
        for file in files:
            if is_main_part(file):
                filepath = os.path.join(root, file)
                # Daftar `files` adalah snapshot. Arsip mungkin sudah terhapus
                # sebagai bagian dari grup multipart yang baru selesai diproses.
                if os.path.isfile(filepath):
                    extract_archive(filepath, password)


# =============================
# MAIN
# =============================
def main():
    parser = argparse.ArgumentParser(description='Auto Extract (Interactive Password)')
    parser.add_argument('dir', nargs='?', default='.')
    parser.add_argument('-p', '--password')

    args = parser.parse_args()
    _ensure_dependencies()
    scan_directory(args.dir, args.password)


if __name__ == '__main__':
    main()
