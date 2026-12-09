import importlib
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from collections import deque
from contextlib import redirect_stderr, redirect_stdout

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)


def _with_sudo(cmd):
    if os.name != "nt" and hasattr(os, "geteuid") and os.geteuid() != 0:
        sudo = shutil.which("sudo")
        if sudo:
            return [sudo] + cmd
    return cmd


def _ensure_python_dependencies():
    req_file = os.path.join(_SCRIPT_DIR, "requirements.txt")
    if os.path.isfile(req_file):
        base_cmd = [sys.executable, "-m", "pip", "install", "-r", req_file]
    else:
        base_cmd = [sys.executable, "-m", "pip", "install", "rich>=13.9,<16"]
    print(f"Dependensi Python belum lengkap. Menjalankan: {' '.join(base_cmd)}")
    result = subprocess.run(base_cmd, stderr=subprocess.PIPE, text=True)
    if result.returncode != 0 and result.stderr and "externally-managed-environment" in result.stderr:
        result = subprocess.run(base_cmd + ["--break-system-packages"], stderr=subprocess.PIPE, text=True)
    if result.returncode != 0:
        return False
    importlib.invalidate_caches()
    return True


def _ensure_dependencies():
    missing = []
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        missing.append(("ffmpeg", "ffmpeg"))
    if not shutil.which("mogrify") and not shutil.which("magick"):
        missing.append(("imagemagick", "imagemagick"))
    if not shutil.which("7z"):
        missing.append(("7z", "p7zip-full"))
    if not shutil.which("unar"):
        missing.append(("unar", "unar"))
    if not missing:
        return True

    names = [name for name, _ in missing]
    if shutil.which("apt-get"):
        pkgs = [pkg for _, pkg in missing]
        print(f"Dependensi belum terpasang ({', '.join(names)}). Menjalankan instalasi ({', '.join(pkgs)})...")
        subprocess.run(_with_sudo(["apt-get", "update"]))
        return subprocess.run(_with_sudo(["apt-get", "install", "-y"] + pkgs)).returncode == 0
    for mgr, pkg_map in (
        ("dnf", {"ffmpeg": "ffmpeg", "imagemagick": "ImageMagick", "7z": "p7zip-plugins", "unar": "unar"}),
        ("yum", {"ffmpeg": "ffmpeg", "imagemagick": "ImageMagick", "7z": "p7zip-plugins", "unar": "unar"}),
        ("pacman", {"ffmpeg": "ffmpeg", "imagemagick": "imagemagick", "7z": "p7zip", "unar": "unar"}),
        ("apk", {"ffmpeg": "ffmpeg", "imagemagick": "imagemagick", "7z": "p7zip", "unar": "unar"}),
        ("brew", {"ffmpeg": "ffmpeg", "imagemagick": "imagemagick", "7z": "p7zip", "unar": "unar"}),
        ("choco", {"ffmpeg": "ffmpeg", "imagemagick": "imagemagick", "7z": "7zip", "unar": "unar"}),
    ):
        if shutil.which(mgr):
            pkgs = [pkg_map[k] for k, _ in missing]
            cmd = [mgr, "install", "-y"] + pkgs if mgr != "pacman" else [mgr, "-S", "--noconfirm"] + pkgs
            if mgr == "apk":
                cmd = ["apk", "add"] + pkgs
            elif mgr == "brew":
                cmd = ["brew", "install"] + pkgs
            full_cmd = cmd if mgr in ("brew", "choco") else _with_sudo(cmd)
            return subprocess.run(full_cmd).returncode == 0
    print(f"Dependensi belum terpasang ({', '.join(names)}), dan package manager tidak ditemukan.")
    return False


try:
    from rich.console import Console, Group
    from rich.live import Live
    from rich.markup import escape
    from rich.panel import Panel
    from rich.progress import BarColumn, Column, Progress, SpinnerColumn, TextColumn
    from rich.text import Text
except ImportError:
    _ensure_python_dependencies()
    from rich.console import Console, Group
    from rich.live import Live
    from rich.markup import escape
    from rich.panel import Panel
    from rich.progress import BarColumn, Column, Progress, SpinnerColumn, TextColumn
    from rich.text import Text

import convert
import extract
import img_compress


TERMINAL_STATUSES = {"completed", "skipped", "failed"}


class ProcessLogStream:
    """Collect ordinary Python output for the dashboard's log panel."""

    def __init__(self, changed, max_lines=5):
        self.changed = changed
        self.lines = deque(maxlen=max_lines)
        self.pending = ""
        self.lock = threading.Lock()

    def write(self, value):
        if not value:
            return 0
        value = str(value)
        with self.lock:
            fragments = value.replace("\r\n", "\n").replace("\r", "\n").split("\n")
            self.pending += fragments[0]
            for fragment in fragments[1:]:
                self.lines.append(self.pending)
                self.pending = fragment
            visible = list(self.lines)
            if self.pending:
                visible.append(self.pending)
        self.changed(visible)
        return len(value)

    def flush(self):
        with self.lock:
            if self.pending:
                self.lines.append(self.pending)
                self.pending = ""
            visible = list(self.lines)
        self.changed(visible)

    def isatty(self):
        return False

    @property
    def encoding(self):
        return "utf-8"


class FolderProgress:
    def __init__(
        self,
        console,
        source_folder,
        source_index,
        source_total,
        directory_files,
    ):
        self.console = console
        self.source_folder = os.path.abspath(source_folder)
        self.source_index = source_index
        self.source_total = source_total
        self.directory_files = directory_files
        self.directory_paths = list(directory_files)
        self.directory_indexes = {
            self._path_key(path): index
            for index, path in enumerate(self.directory_paths, start=1)
        }
        self.directory_files_by_key = {
            self._path_key(path): files
            for path, files in directory_files.items()
        }
        self.directory_children = {self._path_key(path): [] for path in self.directory_paths}
        for directory in self.directory_paths:
            parent_key = self._path_key(os.path.dirname(directory))
            directory_key = self._path_key(directory)
            if parent_key in self.directory_children:
                self.directory_children[parent_key].append(directory_key)
        self.video_done = set()
        self.image_done = set()
        self.zip_done = {
            self._path_key(directory)
            for directory, files in directory_files.items()
            if not files["images"]
        }
        self.finished_directories = set()
        self.active_directory = self._path_key(self.source_folder)
        self.active_file = None
        self.active_stage = "Waiting for media file..."
        self.active_lock = threading.RLock()
        self.log_lines = []

        self.directory_progress = Progress(
            TextColumn("{task.description}"),
            BarColumn(),
            TextColumn("{task.fields[count_label]}"),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            console=console,
            auto_refresh=False,
            expand=True,
        )
        self.directory_task = self.directory_progress.add_task(
            "Directories in source tree",
            total=max(1, len(directory_files)),
            completed=0,
            count_label=f"0/{len(directory_files)} folders",
        )

        self.video_progress = self._make_type_progress()
        self.video_task = self.video_progress.add_task(
            "Video files · waiting for active folder",
            total=1,
            completed=0,
            count_label="0/0 files",
        )
        self.image_progress = self._make_type_progress()
        self.image_task = self.image_progress.add_task(
            "Photo files · waiting for active folder",
            total=1,
            completed=0,
            count_label="0/0 files",
        )
        self.media_stages = {
            "video": {
                "files_key": "videos",
                "done": self.video_done,
                "progress": self.video_progress,
                "task": self.video_task,
                "label": "Video files",
                "item_label": "Video",
            },
            "image": {
                "files_key": "images",
                "done": self.image_done,
                "progress": self.image_progress,
                "task": self.image_task,
                "label": "Photo files",
                "item_label": "Photo",
            },
        }

        self.active_progress = Progress(
            SpinnerColumn(),
            TextColumn(
                "{task.description}",
                table_column=Column(ratio=1, overflow="fold"),
            ),
            BarColumn(),
            TextColumn("{task.fields[progress_label]}"),
            console=console,
            auto_refresh=False,
            expand=True,
        )
        self.active_task = self.active_progress.add_task(
            "Waiting for media file...",
            total=100,
            completed=0,
            progress_label="0%",
        )

        self.zip_progress = Progress(
            TextColumn(
                "{task.description}",
                table_column=Column(ratio=1, max_width=80, overflow="ellipsis"),
            ),
            BarColumn(),
            TextColumn("{task.fields[completed_count]}/{task.fields[count_total]}"),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            console=console,
            auto_refresh=False,
            expand=True,
        )
        self.zip_task = self.zip_progress.add_task(
            "Waiting for image ZIP...",
            total=1,
            completed=0,
            completed_count=0,
            count_total=0,
        )

        self.live = Live(
            self.render(),
            console=console,
            refresh_per_second=10,
            transient=False,
            redirect_stdout=False,
            redirect_stderr=False,
        )
        self.log_stream = ProcessLogStream(self._log_changed)
        for stage in self.media_stages:
            self._refresh_type_progress(self.active_directory, stage)

        for directory, files in directory_files.items():
            directory_key = self._path_key(directory)
            if (
                not files["videos"]
                and not files["images"]
                and not self.directory_children[directory_key]
            ):
                self.finished_directories.add(directory_key)
        self._refresh_directory_progress()

    def _make_type_progress(self):
        return Progress(
            TextColumn(
                "{task.description}",
                table_column=Column(ratio=1, overflow="fold"),
            ),
            BarColumn(),
            TextColumn("{task.fields[count_label]}"),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            console=self.console,
            auto_refresh=False,
            expand=True,
        )

    def __enter__(self):
        self.live.start()
        return self

    def __exit__(self, exception_type, exception, traceback):
        self.log_stream.flush()
        self.live.stop()

    def render(self):
        with self.active_lock:
            active_directory = self._display_path(self.active_directory)
            active_directory_index = self.directory_indexes.get(
                self.active_directory, 0
            )
            active_title = f"{self.active_stage} · {self.active_file or active_directory}"
            log = "\n".join(escape(line) for line in self.log_lines)
            if not log:
                log = "No script output yet"
            return Group(
                Panel(
                    self.directory_progress,
                    title=(
                        "Folders finished · processed/skipped/failed · "
                        f"source {self.source_index}/{self.source_total}"
                    ),
                    border_style="blue",
                ),
                Panel(
                    Group(
                        Text(
                            f"Folder {active_directory_index}/{len(self.directory_paths)}: "
                            f"{active_directory}",
                            overflow="fold",
                        ),
                        self.video_progress,
                        self.image_progress,
                    ),
                    title="Active folder",
                    border_style="bright_blue",
                ),
                Panel(
                    Group(Text(active_title, overflow="fold"), self.active_progress),
                    title="Current file · full path",
                    border_style="purple",
                ),
                Panel(
                    self.zip_progress,
                    title="Image ZIP progress",
                    border_style="cyan",
                ),
                Panel(log, title="Process log", border_style="yellow"),
            )

    def update(self, event):
        with self.active_lock:
            previous_directory = self.active_directory
            event_directory = os.path.dirname(os.path.abspath(event.path))
            directory_key = self._path_key(event_directory)
            if directory_key not in self.directory_files_by_key:
                directory_key = self._path_key(self.source_folder)
            self.active_directory = directory_key

            if directory_key != previous_directory:
                for stage in self.media_stages:
                    self._refresh_type_progress(directory_key, stage)

            if event.stage == "zip":
                self._update_zip(event, directory_key)
            else:
                self._update_media_file(event, directory_key)

            self._refresh_directory_progress()
            self._refresh()

    def _update_media_file(self, event, directory_key):
        media_stage = self.media_stages[event.stage]
        files = self.directory_files_by_key.get(
            directory_key,
            {"videos": [], "images": []},
        )
        paths = files[media_stage["files_key"]]
        keys = media_stage["done"]
        event_key = self._path_key(event.path)
        file_index = next(
            (index for index, path in enumerate(paths, start=1)
             if self._path_key(path) == event_key),
            0,
        )
        if not file_index:
            # Some compressors emit a recoded path for ZIP events; ordinary
            # file events should always refer to a discovered source file.
            file_index = 1 if paths else 0

        self.active_file = os.path.abspath(event.path)
        self.active_stage = (
            f"{media_stage['item_label']} {file_index}/{len(paths)}"
            if paths
            else media_stage["item_label"]
        )
        filename = os.path.basename(event.path)
        label = f"{media_stage['item_label']} · {filename}"
        if event.operation:
            label = f"{event.operation} · {label}"
        if event.status in TERMINAL_STATUSES:
            label = f"{event.status.capitalize()} · {label}"

        percent = event.percent
        if percent is None and event.status == "started":
            percent = 0
        if event.status in TERMINAL_STATUSES:
            percent = 100
        update = {"description": escape(label)}
        if percent is None and event.status == "progress":
            update.update(total=None, completed=0, progress_label="working")
        else:
            update.update(total=100, progress_label=f"{percent or 0:.0f}%")
            if event.status in TERMINAL_STATUSES:
                update["completed"] = 100
            elif percent is not None:
                update["completed"] = min(100, max(0, percent))
            else:
                update["completed"] = 0
        self.active_progress.update(self.active_task, **update)

        if event.status in TERMINAL_STATUSES and event_key not in keys:
            keys.add(event_key)
            self._refresh_type_progress(directory_key, event.stage)

    def _refresh_type_progress(self, directory_key, stage):
        files = self.directory_files_by_key.get(
            directory_key,
            {"videos": [], "images": []},
        )
        media_stage = self.media_stages[stage]
        paths = files[media_stage["files_key"]]
        done = media_stage["done"]
        completed = sum(self._path_key(path) in done for path in paths)
        total = len(paths)
        directory = self._display_path(directory_key)
        media_stage["progress"].update(
            media_stage["task"],
            description=f"{media_stage['label']} · {directory}",
            total=max(1, total),
            completed=completed,
            count_label=f"{completed}/{total} files",
        )

    def _update_zip(self, event, directory_key):
        total = event.total or 0
        completed = event.completed or 0
        label = f"ZIP {completed}/{total} · {event.path}"
        if event.status in TERMINAL_STATUSES:
            label = f"{event.status.capitalize()} · {label}"
        self.zip_progress.update(
            self.zip_task,
            description=escape(label),
            total=max(1, total),
            completed=min(max(0, completed), max(1, total)),
            completed_count=completed,
            count_total=total,
        )
        if event.status in TERMINAL_STATUSES:
            self.zip_done.add(directory_key)

    def finish_unreported(self):
        """Close out discovered files even when a tool exits without callbacks."""
        with self.active_lock:
            notices = []
            for directory, files in self.directory_files.items():
                directory_key = self._path_key(directory)
                for stage, media_stage in self.media_stages.items():
                    paths = files[media_stage["files_key"]]
                    done = media_stage["done"]
                    for path in paths:
                        if self._path_key(path) in done:
                            continue
                        done.add(self._path_key(path))
                        notices.append(
                            f"Failed {stage}: no terminal progress event · {path}"
                        )
                    if directory_key == self.active_directory:
                        self._refresh_type_progress(directory_key, stage)
                if files["images"] and directory_key not in self.zip_done:
                    self.zip_done.add(directory_key)
                    notices.append(f"ZIP outcome not reported · {directory}")
            self._refresh_directory_progress()
            if notices:
                self.log_stream.write("\n".join(notices) + "\n")
            self._refresh()

    def log(self, message):
        self.log_stream.write(f"{message}\n")

    def _log_changed(self, lines):
        with self.active_lock:
            self.log_lines = lines
            self._refresh()

    def _refresh_directory_progress(self):
        changed = True
        while changed:
            changed = False
            for directory, files in self.directory_files.items():
                key = self._path_key(directory)
                if key in self.finished_directories:
                    continue
                videos_finished = all(
                    self._path_key(path) in self.video_done for path in files["videos"]
                )
                images_finished = all(
                    self._path_key(path) in self.image_done for path in files["images"]
                )
                zip_finished = not files["images"] or key in self.zip_done
                children_finished = all(
                    child_key in self.finished_directories
                    for child_key in self.directory_children[key]
                )
                if videos_finished and images_finished and zip_finished and children_finished:
                    self.finished_directories.add(key)
                    changed = True

        completed = len(self.finished_directories)
        total = len(self.directory_files)
        self.directory_progress.update(
            self.directory_task,
            completed=completed,
            count_label=f"{completed}/{total} folders",
        )

    def _refresh(self):
        if self.live.is_started:
            self.live.update(self.render(), refresh=True)

    def _display_path(self, path):
        return path

    @staticmethod
    def _path_key(path):
        return os.path.normcase(os.path.abspath(path))


def is_colab():
    return bool(
        os.environ.get("COLAB_RELEASE_TAG")
        or os.environ.get("COLAB_GPU")
        or "google.colab" in sys.modules
    )


class PlainFolderProgress:
    """Plain line-by-line progress logger for Google Colab and non-TTY outputs."""

    def __init__(self, source_folder, source_index, source_total, directory_files):
        self.source_folder = os.path.abspath(source_folder)
        self.source_index = source_index
        self.source_total = source_total
        self.directory_files = directory_files
        self._stdout = sys.stdout
        self._lock = threading.Lock()
        self._total_videos = sum(len(v["videos"]) for v in directory_files.values())
        self._total_images = sum(len(v["images"]) for v in directory_files.values())
        self._total = self._total_videos + self._total_images
        self._done = 0
        self._skipped = 0
        self._failed = 0
        self._counted = set()

    def __enter__(self):
        print(
            f"[{self.source_index}/{self.source_total}] Memproses "
            f"(video: {self._total_videos}, gambar: {self._total_images})",
            file=self._stdout,
            flush=True,
        )
        return self

    def __exit__(self, exception_type, exception, traceback):
        return False

    def log(self, message):
        with self._lock:
            print(message, file=self._stdout, flush=True)

    def finish_unreported(self):
        pass

    def update(self, event):
        if event.stage not in ("video", "image"):
            return
        if event.status not in TERMINAL_STATUSES:
            return
        key = (event.stage, event.path)
        with self._lock:
            if key in self._counted:
                return
            self._counted.add(key)
            if event.status == "completed":
                self._done += 1
            elif event.status == "skipped":
                self._skipped += 1
            elif event.status == "failed":
                self._failed += 1
            processed = self._done + self._skipped + self._failed
            print(
                f"proses {processed}/{self._total} skipped:{self._skipped} done:{self._done}",
                file=self._stdout,
                flush=True,
            )


def discover_media(source_folder):
    source_folder = os.path.abspath(source_folder)
    video_files = [os.path.abspath(path) for path in convert.find_video_files(source_folder)]
    image_files = []
    mogrify_command = img_compress.find_mogrify_command()
    if mogrify_command:
        try:
            supported_extensions = img_compress.get_supported_image_extensions(
                mogrify_command
            )
            image_files = [
                os.path.abspath(path)
                for path in img_compress.find_supported_image_files(
                    source_folder, supported_extensions
                )
            ]
        except (OSError, RuntimeError):
            pass

    directory_files = {}
    for root, dirs, _ in os.walk(source_folder):
        dirs.sort()
        directory = os.path.abspath(root)
        directory_files[directory] = {"videos": [], "images": []}
    for path in video_files:
        directory_files.setdefault(
            os.path.dirname(path), {"videos": [], "images": []}
        )["videos"].append(path)
    for path in image_files:
        directory_files.setdefault(
            os.path.dirname(path), {"videos": [], "images": []}
        )["images"].append(path)

    directory_files = dict(
        sorted(
            directory_files.items(),
            key=lambda item: (
                os.path.relpath(item[0], source_folder) != ".",
                os.path.relpath(item[0], source_folder).casefold(),
            ),
        )
    )
    for files in directory_files.values():
        files["videos"].sort()
        files["images"].sort()
    return video_files, image_files, directory_files


def find_media_files(source_folder):
    video_files, image_files, _ = discover_media(source_folder)
    return video_files + image_files


def _format_size(num_bytes):
    value = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024 or unit == "TB":
            return f"{value:.2f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024
    return f"{int(num_bytes)} B"


def _folder_total_bytes(folder_path):
    if not os.path.isdir(folder_path):
        return 0
    total = 0
    for root, _, files in os.walk(folder_path):
        for filename in files:
            filepath = os.path.join(root, filename)
            try:
                total += os.path.getsize(filepath)
            except OSError:
                pass
    return total


MAX_GROUP_BYTES = 2000 * 1024 * 1024  # 2000 MiB (~1.95 GiB)
DRIVE_BACKUP_DIR = "/content/drive/MyDrive/backup/colab/hasil"
RCLONE_COMMON_FLAGS = ["--transfers", "4", "--checkers", "4", "--tpslimit", "4"]
_RCLONE_REMOTE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]+:")


def _is_rclone_remote(path):
    if not path:
        return False
    return bool(_RCLONE_REMOTE_RE.match(str(path).strip()))


def _rclone_remote_name(path):
    return str(path).strip().split(":", 1)[0]


def _rclone_join(remote_dir, name):
    cleaned = str(remote_dir).strip()
    if cleaned.endswith(":"):
        return f"{cleaned}{name}"
    return f"{cleaned.rstrip('/')}/{name}"


def _ensure_rclone():
    if shutil.which("rclone"):
        return True
    if shutil.which("apt-get"):
        print("Dependensi belum terpasang (rclone). Menjalankan instalasi (rclone)...", flush=True)
        subprocess.run(_with_sudo(["apt-get", "update"]))
        return subprocess.run(_with_sudo(["apt-get", "install", "-y", "rclone"])).returncode == 0
    print("rclone tidak ditemukan. Pasang rclone terlebih dahulu.", flush=True)
    return False


def _rclone_list_entries(remote_dir):
    cmd = ["rclone", "lsjson", "--no-mimetype", "--no-modtime", remote_dir]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if result.returncode != 0:
        err = (result.stderr or "").strip()
        raise RuntimeError(
            f"rclone lsjson gagal untuk {remote_dir}: {err or f'exit {result.returncode}'}"
        )
    data = json.loads(result.stdout or "[]")
    return data if isinstance(data, list) else []


def _rclone_total_bytes(remote_dir):
    cmd = ["rclone", "size", "--json", remote_dir]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if result.returncode != 0:
        return 0
    try:
        data = json.loads(result.stdout or "{}")
        return int(data.get("bytes", 0))
    except (ValueError, TypeError):
        return 0


def _rclone_copy_to_local(remote_dir, name, is_dir, local_dest):
    remote_src = _rclone_join(remote_dir, name)
    if is_dir:
        os.makedirs(local_dest, exist_ok=True)
        cmd = ["rclone", "copy", remote_src, local_dest, *RCLONE_COMMON_FLAGS]
    else:
        os.makedirs(os.path.dirname(local_dest), exist_ok=True)
        cmd = ["rclone", "copyto", remote_src, local_dest, *RCLONE_COMMON_FLAGS]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if result.returncode != 0:
        err = (result.stderr or "").strip()
        raise RuntimeError(
            f"rclone gagal menyalin {remote_src}: {err or f'exit {result.returncode}'}"
        )


def _rclone_cleanup_remote_dir(remote_dir):
    del_res = subprocess.run(
        ["rclone", "delete", remote_dir, *RCLONE_COMMON_FLAGS],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if del_res.returncode != 0:
        err = (del_res.stderr or "").strip()
        print(f"Peringatan gagal membersihkan file di {remote_dir}: {err}", flush=True)
        return False
    subprocess.run(
        ["rclone", "rmdirs", remote_dir, "--leave-root"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    return True


def _entry_size_bytes(entry_path):
    if os.path.isfile(entry_path):
        try:
            return os.path.getsize(entry_path)
        except OSError:
            return 0
    return _folder_total_bytes(entry_path)


def _read_path_password(root_path):
    abs_root = os.path.abspath(root_path)
    pass_file = os.path.join(abs_root, ".pass")
    if os.path.isfile(pass_file):
        try:
            with open(pass_file, "r", encoding="utf-8") as file:
                for line in file:
                    password = line.strip()
                    if password:
                        return password
        except OSError:
            pass
    return os.path.basename(abs_root)


def _is_archive_or_meta(filename):
    lower = filename.lower()
    if lower == ".pass":
        return True
    return lower.endswith(".7z") or ".7z." in lower


def group_items_by_size(root_path, max_bytes=MAX_GROUP_BYTES):
    abs_root = os.path.abspath(root_path)
    if not os.path.isdir(abs_root):
        return []

    items = []
    for name in sorted(os.listdir(abs_root)):
        if name.startswith(".") or name.lower().startswith("group "):
            continue
        item_path = os.path.join(abs_root, name)
        if os.path.isfile(item_path) and _is_archive_or_meta(name):
            continue
        if os.path.isdir(item_path) or os.path.isfile(item_path):
            items.append((name, item_path, _entry_size_bytes(item_path)))

    if not items:
        return []

    # First-fit decreasing bin packing with max_bytes per group
    items.sort(key=lambda item: (-item[2], item[0].casefold()))
    groups = []
    for name, item_path, size in items:
        placed = False
        for group in groups:
            if group["size"] + size <= max_bytes:
                group["items"].append((name, item_path))
                group["size"] += size
                placed = True
                break
        if not placed:
            groups.append({"size": size, "items": [(name, item_path)]})

    group_names = []
    for index, group in enumerate(groups, start=1):
        group_name = f"group {index}"
        group_dir = os.path.join(abs_root, group_name)
        os.makedirs(group_dir, exist_ok=True)
        for name, item_path in group["items"]:
            shutil.move(item_path, os.path.join(group_dir, name))
        group_names.append(group_name)
    return group_names


def compress_groups_with_7z(root_path, group_names=None, quiet=False):
    abs_root = os.path.abspath(root_path)
    if group_names is None:
        group_names = [
            name
            for name in sorted(os.listdir(abs_root))
            if os.path.isdir(os.path.join(abs_root, name)) and not name.startswith(".")
        ]
    if not group_names:
        return True

    password = _read_path_password(abs_root)
    all_ok = True
    for group_name in group_names:
        output_file = f"{group_name}.7z"
        cmd = [
            "7z", "a",
            output_file,
            group_name,
            "-v2000m",
            "-mx=0",
            "-mhe=on",
            f"-p{password}",
            "-sdel",
        ]
        kwargs = {}
        if quiet:
            kwargs["stdout"] = subprocess.DEVNULL
            kwargs["stderr"] = subprocess.DEVNULL
        result = subprocess.run(cmd, cwd=abs_root, **kwargs)
        if result.returncode != 0:
            print(f"Gagal kompress 7z: {group_name} (exit {result.returncode})", flush=True)
            all_ok = False
        else:
            group_dir = os.path.join(abs_root, group_name)
            if os.path.isdir(group_dir):
                try:
                    os.rmdir(group_dir)
                except OSError:
                    pass
    return all_ok


def move_to_drive_backup(root_path, backup_root=DRIVE_BACKUP_DIR):
    abs_root = os.path.abspath(root_path)
    if not os.path.isdir(abs_root):
        return False

    if _is_rclone_remote(backup_root):
        if not _ensure_rclone():
            return False
        dest_remote = _rclone_join(backup_root, os.path.basename(abs_root))
        cmd = [
            "rclone",
            "copy",
            abs_root,
            dest_remote,
            "--exclude",
            ".pass",
            *RCLONE_COMMON_FLAGS,
        ]
        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if result.returncode != 0:
            err = (result.stderr or "").strip()
            print(
                f"Gagal upload backup via rclone ke {dest_remote}: {err or f'exit {result.returncode}'}",
                flush=True,
            )
            return False
        shutil.rmtree(abs_root, ignore_errors=True)
        return True

    if backup_root.startswith("/content/drive/MyDrive") and not os.path.isdir("/content/drive/MyDrive"):
        print("Google Drive belum ter-mount (/content/drive/MyDrive tidak ditemukan); pemindahan dilewati.", flush=True)
        return False

    os.makedirs(backup_root, exist_ok=True)
    dest_dir = os.path.join(backup_root, os.path.basename(abs_root))
    if not os.path.exists(dest_dir):
        shutil.move(abs_root, dest_dir)
        return True

    for name in os.listdir(abs_root):
        src_item = os.path.join(abs_root, name)
        dst_item = os.path.join(dest_dir, name)
        if os.path.isdir(dst_item):
            shutil.rmtree(dst_item)
        elif os.path.exists(dst_item):
            os.remove(dst_item)
        shutil.move(src_item, dst_item)
    shutil.rmtree(abs_root, ignore_errors=True)
    return True


def archive_and_backup_path(root_path, backup_root=DRIVE_BACKUP_DIR,
                            max_bytes=MAX_GROUP_BYTES, quiet=False):
    group_names = group_items_by_size(root_path, max_bytes=max_bytes)
    if group_names:
        ok = compress_groups_with_7z(root_path, group_names=group_names, quiet=quiet)
        if not ok:
            return False
    return move_to_drive_backup(root_path, backup_root=backup_root)


def process_file(file_path, console=None, video_converter=None, image_compressor=None,
                 plain=None, backup=False, backup_root=DRIVE_BACKUP_DIR):
    if plain is None:
        plain = is_colab() and console is None
    video_converter = video_converter or convert.convert_all_ts_files
    image_compressor = image_compressor or img_compress.compress_images

    with open(file_path, "r", encoding="utf-8") as file:
        paths = [path.strip() for path in file if path.strip()]

    grand_before = 0
    grand_after = 0

    for source_index, path in enumerate(paths, start=1):
        grand_before += _folder_total_bytes(path)
        _, _, directory_files = discover_media(path)
        if plain:
            with PlainFolderProgress(
                path,
                source_index,
                len(paths),
                directory_files,
            ) as progress:
                with open(os.devnull, "w", encoding="utf-8") as devnull:
                    with redirect_stdout(devnull), redirect_stderr(devnull):
                        try:
                            video_converter(
                                path,
                                threads=convert.default_threads(),
                                cpu_quota=convert.default_cpu_quota(),
                                progress_callback=progress.update,
                            )
                        except Exception as error:
                            progress.log(f"Error saat memproses video: {error}")

                        try:
                            image_compressor(path, progress_callback=progress.update)
                        except Exception as error:
                            progress.log(f"Error saat memproses gambar: {error}")

                progress.finish_unreported()
                progress.log(f"Selesai [{source_index}/{len(paths)}]")
        else:
            console = console or Console()
            with FolderProgress(
                console,
                path,
                source_index,
                len(paths),
                directory_files,
            ) as progress:
                with redirect_stdout(progress.log_stream), redirect_stderr(
                    progress.log_stream
                ):
                    try:
                        video_converter(
                            path,
                            threads=convert.default_threads(),
                            cpu_quota=convert.default_cpu_quota(),
                            progress_callback=progress.update,
                        )
                    except Exception as error:
                        progress.log(f"Error saat memproses video di {path}: {error}")

                    try:
                        image_compressor(path, progress_callback=progress.update)
                    except Exception as error:
                        progress.log(f"Error saat memproses gambar di {path}: {error}")

                    progress.finish_unreported()
                    progress.log(f"Processed: {path}")

        grand_after += _folder_total_bytes(path)

        if backup:
            archive_and_backup_path(path, backup_root=backup_root, quiet=plain)

    if grand_before > 0:
        saved_pct = (grand_before - grand_after) / grand_before * 100
        summary = (
            f"Total penghematan: {_format_size(grand_before)} -> "
            f"{_format_size(grand_after)} (hemat {saved_pct:.1f}%)"
        )
        if plain:
            print(summary, flush=True)
        elif console is not None:
            console.print(summary)


def shutdown_colab_runtime():
    try:
        from google.colab import runtime
        print("Mematikan runtime Google Colab...", flush=True)
        runtime.unassign()
    except Exception as error:
        print(f"Tidak bisa mematikan runtime otomatis: {error}", flush=True)


_ARCHIVE_EXTS = (".zip", ".7z", ".rar")


def _archive_group_key(filename):
    lower = filename.lower()
    for pattern in (
        r"^(.+)\.part\d+\.rar$",
        r"^(.+)\.r\d+$",
        r"^(.+)\.7z\.\d+$",
        r"^(.+)\.zip\.\d+$",
        r"^(.+)\.z\d+$",
    ):
        match = re.match(pattern, lower)
        if match:
            return ("archive", match.group(1))
    if lower.endswith(_ARCHIVE_EXTS):
        return ("archive", os.path.splitext(lower)[0])
    return ("file", filename)


def _group_source_entries(source_dir):
    if _is_rclone_remote(source_dir):
        entries = _rclone_list_entries(source_dir)
        units = []
        grouped_files = {}
        for entry in sorted(entries, key=lambda item: item.get("Name", "")):
            name = entry.get("Name", "")
            if not name or name.startswith("."):
                continue
            if entry.get("IsDir"):
                units.append(("dir", [name]))
            else:
                kind, key = _archive_group_key(name)
                grouped_files.setdefault((kind, key), []).append(name)
        for (kind, _), names in grouped_files.items():
            units.append((kind, sorted(names)))
        return units

    if not os.path.isdir(source_dir):
        return []
    units = []
    grouped_files = {}
    for name in sorted(os.listdir(source_dir)):
        if name.startswith("."):
            continue
        full_path = os.path.join(source_dir, name)
        if os.path.isdir(full_path):
            units.append(("dir", [name]))
        elif os.path.isfile(full_path):
            kind, key = _archive_group_key(name)
            grouped_files.setdefault((kind, key), []).append(name)
    for (kind, _), names in grouped_files.items():
        units.append((kind, sorted(names)))
    return units


def _merge_move_dir(src_dir, dst_dir):
    if not os.path.exists(dst_dir):
        shutil.move(src_dir, dst_dir)
        return
    for name in os.listdir(src_dir):
        src_item = os.path.join(src_dir, name)
        dst_item = os.path.join(dst_dir, name)
        if os.path.isdir(src_item) and os.path.isdir(dst_item):
            _merge_move_dir(src_item, dst_item)
        else:
            if os.path.exists(dst_item):
                if os.path.isdir(dst_item):
                    shutil.rmtree(dst_item)
                else:
                    os.remove(dst_item)
            shutil.move(src_item, dst_item)
    shutil.rmtree(src_dir, ignore_errors=True)


class ColabLiveDisplay:
    """In-place HTML realtime dashboard for Google Colab (with plain text fallback)."""

    def __init__(self, total_units=0, total_copy_bytes=0):
        self.total_units = total_units
        self.total_copy_bytes = total_copy_bytes
        self.copy_done = 0
        self.copy_bytes = 0
        self.live_staging_bytes = 0
        self.extract_done = 0
        self.live_extract_bytes = 0
        self.folders_discovered = 0
        self.folders_done = 0
        self.files_discovered = 0
        self.videos_discovered = 0
        self.images_discovered = 0
        self.done = 0
        self.skipped = 0
        self.failed = 0
        self.active_files = {}
        self.before_bytes = 0
        self.after_bytes = 0
        self.live_convert_bytes = 0
        self.phase = "Menyiapkan pipeline..."
        self._start_time = time.monotonic()
        self._last_update = 0.0
        self._lock = threading.Lock()
        self._handle = None
        self._html_cls = None
        try:
            from IPython import get_ipython
            from IPython.display import HTML, display

            if get_ipython() is not None:
                self._html_cls = HTML
                self._handle = display(HTML(self._render_html()), display_id=True)
        except Exception:
            self._handle = None

    @property
    def is_html(self):
        return self._handle is not None and self._html_cls is not None

    def _elapsed_str(self):
        secs = max(0, int(time.monotonic() - self._start_time))
        mins, rem = divmod(secs, 60)
        hours, mins = divmod(mins, 60)
        if hours:
            return f"{hours:02d}:{mins:02d}:{rem:02d}"
        return f"{mins:02d}:{rem:02d}"

    @staticmethod
    def _bar(pct, color):
        pct = min(100.0, max(0.0, pct))
        return (
            "<div style='background:#2b2f3a;border-radius:6px;height:10px;overflow:hidden;'>"
            f"<div style='width:{pct:.1f}%;background:{color};height:100%;'></div>"
            "</div>"
        )

    def _render_html(self):
        processed = self.done + self.skipped + self.failed
        current_copy_bytes = self.copy_bytes + self.live_staging_bytes
        if self.total_copy_bytes > 0:
            copy_pct = min(100.0, current_copy_bytes / self.total_copy_bytes * 100)
            copy_label = (
                f"{self.copy_done}/{self.total_units} item "
                f"({_format_size(current_copy_bytes)} / {_format_size(self.total_copy_bytes)})"
            )
        else:
            copy_pct = (self.copy_done / self.total_units * 100) if self.total_units else 0.0
            copy_label = f"{self.copy_done}/{self.total_units} item ({_format_size(current_copy_bytes)})"

        extract_pct = (self.extract_done / self.total_units * 100) if self.total_units else 0.0
        extract_extra = (
            f" ({_format_size(self.live_extract_bytes)})"
            if self.live_extract_bytes > 0
            else ""
        )

        active_frac = sum(self.active_files.values()) / 100.0
        file_pct = (
            min(100.0, (processed + active_frac) / self.files_discovered * 100)
            if self.files_discovered
            else 0.0
        )
        active_count = len(self.active_files)
        active_label = f" · aktif {active_count}" if active_count else ""

        current_after = self.after_bytes + self.live_convert_bytes
        saved_pct = (
            (self.before_bytes - current_after) / self.before_bytes * 100
            if self.before_bytes > 0
            else 0.0
        )
        return (
            "<div style='font-family:ui-sans-serif,system-ui,sans-serif;background:#161922;"
            "color:#e5e7eb;border:1px solid #2e3444;border-radius:10px;padding:14px 16px;"
            "max-width:680px;line-height:1.45;'>"
            "<div style='display:flex;justify-content:space-between;align-items:center;"
            "margin-bottom:10px;'>"
            f"<strong style='font-size:14px;color:#fff;'>HasilConvert · {self.phase}</strong>"
            f"<span style='font-size:12px;color:#9ca3af;'>Waktu: {self._elapsed_str()}</span>"
            "</div>"
            "<div style='display:grid;gap:8px;font-size:12px;'>"
            f"<div><div style='display:flex;justify-content:space-between;margin-bottom:3px;'>"
            f"<span>Copy Drive</span><span>{copy_label}</span></div>"
            f"{self._bar(copy_pct, '#3b82f6')}</div>"
            f"<div><div style='display:flex;justify-content:space-between;margin-bottom:3px;'>"
            f"<span>Extract</span><span>{self.extract_done}/{self.total_units} item{extract_extra}</span></div>"
            f"{self._bar(extract_pct, '#a855f7')}</div>"
            f"<div><div style='display:flex;justify-content:space-between;margin-bottom:3px;'>"
            f"<span>Convert &amp; Compress</span><span>{processed}/{self.files_discovered} file "
            f"(folder {self.folders_done}/{self.folders_discovered}{active_label}) · {file_pct:.0f}%</span></div>"
            f"{self._bar(file_pct, '#10b981')}</div>"
            "</div>"
            "<div style='display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin-top:12px;"
            "padding-top:10px;border-top:1px solid #2e3444;font-size:12px;'>"
            f"<div><span style='color:#9ca3af;'>Media:</span> {self.videos_discovered} video, {self.images_discovered} gambar</div>"
            f"<div><span style='color:#9ca3af;'>Status:</span> done {self.done} · skip {self.skipped} · fail {self.failed}</div>"
            f"<div><span style='color:#9ca3af;'>Ukuran:</span> {_format_size(self.before_bytes)} &rarr; {_format_size(current_after)} ({saved_pct:.1f}%)</div>"
            "</div>"
            "</div>"
        )

    def refresh(self, force=False, text_line=None):
        with self._lock:
            now = time.monotonic()
            if self.is_html:
                if not force and (now - self._last_update) < 0.25:
                    return
                self._last_update = now
                self._handle.update(self._html_cls(self._render_html()))
            elif text_line:
                print(text_line, flush=True)


def run_colab_pipeline(source_dir, work_dir, backup_root=DRIVE_BACKUP_DIR,
                       max_bytes=MAX_GROUP_BYTES, backup=True,
                       cleanup_source=True, shutdown=False, quiet=None,
                       video_converter=None, image_compressor=None,
                       extractor=None):
    source_is_remote = _is_rclone_remote(source_dir)
    backup_is_remote = _is_rclone_remote(backup_root)
    if source_is_remote or (backup and backup_is_remote):
        if not _ensure_rclone():
            return False

    source_dir = source_dir.strip() if source_is_remote else os.path.abspath(source_dir)
    work_dir = os.path.abspath(work_dir)
    if quiet is None:
        quiet = is_colab()
    video_converter = video_converter or convert.convert_all_ts_files
    image_compressor = image_compressor or img_compress.compress_images
    extractor = extractor or extract.extract_archive

    if not source_is_remote and not os.path.isdir(source_dir):
        print(f"Folder sumber tidak ditemukan: {source_dir}", flush=True)
        return False

    os.makedirs(work_dir, exist_ok=True)
    staging_dir = os.path.join(work_dir, ".staging")
    extracting_dir = os.path.join(work_dir, ".extracting")
    os.makedirs(staging_dir, exist_ok=True)
    os.makedirs(extracting_dir, exist_ok=True)

    password = _read_path_password(work_dir)
    try:
        units = _group_source_entries(source_dir)
    except Exception as error:
        print(f"Gagal membaca folder sumber {source_dir}: {error}", flush=True)
        return False
    total_units = len(units)
    total_copy_bytes = (
        _rclone_total_bytes(source_dir)
        if source_is_remote
        else _folder_total_bytes(source_dir)
    )
    dashboard = ColabLiveDisplay(
        total_units=total_units,
        total_copy_bytes=total_copy_bytes,
    )
    dashboard.phase = "Copy, Extract & Convert"
    dashboard.refresh(
        force=True,
        text_line=f"Pipeline dimulai: {total_units} item dari sumber.",
    )

    extract_queue = queue.Queue()
    convert_queue = queue.Queue()
    copy_errors = []
    extract_errors = []
    active_convert_dir = [None]
    stop_ticker = threading.Event()

    def _ticker_worker():
        while not stop_ticker.wait(1.0):
            staging_bytes = _folder_total_bytes(staging_dir) if os.path.isdir(staging_dir) else 0
            extract_bytes = _folder_total_bytes(extracting_dir) if os.path.isdir(extracting_dir) else 0
            conv_dir = active_convert_dir[0]
            conv_bytes = _folder_total_bytes(conv_dir) if conv_dir and os.path.isdir(conv_dir) else 0
            with dashboard._lock:
                dashboard.live_staging_bytes = staging_bytes
                dashboard.live_extract_bytes = extract_bytes
                dashboard.live_convert_bytes = conv_bytes
            dashboard.refresh(force=True)

    ticker_thread = threading.Thread(target=_ticker_worker, daemon=True)
    if dashboard.is_html:
        ticker_thread.start()

    def _enqueue_convert(kind, path):
        if kind == "dir":
            vids, imgs, _ = discover_media(path)
            with dashboard._lock:
                dashboard.folders_discovered += 1
                dashboard.videos_discovered += len(vids)
                dashboard.images_discovered += len(imgs)
                dashboard.files_discovered += len(vids) + len(imgs)
        else:
            with dashboard._lock:
                dashboard.files_discovered += 1
                if path.lower().endswith(convert.VIDEO_EXT):
                    dashboard.videos_discovered += 1
                else:
                    dashboard.images_discovered += 1
        dashboard.refresh()
        convert_queue.put((kind, path))

    def _copy_worker():
        try:
            for idx, (kind, names) in enumerate(units, start=1):
                staged_paths = []
                unit_bytes = 0
                for name in names:
                    stg_item = os.path.join(staging_dir, name)
                    if source_is_remote:
                        if kind == "dir" and os.path.exists(stg_item):
                            shutil.rmtree(stg_item)
                        _rclone_copy_to_local(source_dir, name, kind == "dir", stg_item)
                    else:
                        src_item = os.path.join(source_dir, name)
                        if os.path.isdir(src_item):
                            if os.path.exists(stg_item):
                                shutil.rmtree(stg_item)
                            shutil.copytree(src_item, stg_item)
                        else:
                            shutil.copy2(src_item, stg_item)
                    unit_bytes += _entry_size_bytes(stg_item)
                    staged_paths.append((name, stg_item))

                ready_paths = []
                for name, stg_item in staged_paths:
                    dst_item = os.path.join(work_dir, name)
                    if os.path.isdir(stg_item):
                        _merge_move_dir(stg_item, dst_item)
                    else:
                        if os.path.exists(dst_item):
                            os.remove(dst_item)
                        shutil.move(stg_item, dst_item)
                    ready_paths.append(dst_item)

                with dashboard._lock:
                    dashboard.copy_done += 1
                    dashboard.copy_bytes += unit_bytes
                    dashboard.live_staging_bytes = 0
                dashboard.refresh(
                    text_line=f"[copy] {idx}/{total_units}: siap ({_format_size(unit_bytes)})"
                )
                extract_queue.put((idx, kind, ready_paths))
        except Exception as error:
            copy_errors.append(error)
        finally:
            shutil.rmtree(staging_dir, ignore_errors=True)
            extract_queue.put(None)

    def _extract_worker():
        try:
            while True:
                item = extract_queue.get()
                if item is None:
                    break
                idx, kind, ready_paths = item
                try:
                    if kind == "archive":
                        job_dir = os.path.join(extracting_dir, f"job_{idx}")
                        os.makedirs(job_dir, exist_ok=True)
                        moved_paths = []
                        main_part = None
                        for p in ready_paths:
                            dst = os.path.join(job_dir, os.path.basename(p))
                            shutil.move(p, dst)
                            moved_paths.append(dst)
                            if extract.is_main_part(os.path.basename(dst)):
                                main_part = dst

                        if main_part:
                            base_name = extract.get_extract_folder_name(
                                os.path.basename(main_part)
                            )
                            ok = extractor(
                                main_part,
                                password=password,
                                interactive=False,
                                quiet=quiet,
                            )
                            extracted_src = os.path.join(job_dir, base_name)
                            if ok and os.path.isdir(extracted_src):
                                target_dir = os.path.join(work_dir, base_name)
                                _merge_move_dir(extracted_src, target_dir)
                                shutil.rmtree(job_dir, ignore_errors=True)
                                with dashboard._lock:
                                    dashboard.extract_done += 1
                                    dashboard.live_extract_bytes = 0
                                dashboard.refresh(
                                    text_line=f"[extract] {idx}/{total_units}: selesai"
                                )
                                _enqueue_convert("dir", target_dir)
                                continue

                        # Fallback: kembalikan file ke work_dir jika gagal extract
                        for mp in moved_paths:
                            if os.path.exists(mp):
                                shutil.move(mp, os.path.join(work_dir, os.path.basename(mp)))
                        shutil.rmtree(job_dir, ignore_errors=True)
                        with dashboard._lock:
                            dashboard.extract_done += 1
                            dashboard.live_extract_bytes = 0
                        dashboard.refresh(
                            text_line=f"[extract] {idx}/{total_units}: dilewati"
                        )
                    elif kind == "dir":
                        dir_path = ready_paths[0]
                        for root, _, files in os.walk(dir_path):
                            for filename in sorted(files):
                                if extract.is_main_part(filename):
                                    fpath = os.path.join(root, filename)
                                    if os.path.isfile(fpath):
                                        extractor(
                                            fpath,
                                            password=password,
                                            interactive=False,
                                            quiet=quiet,
                                        )
                        with dashboard._lock:
                            dashboard.extract_done += 1
                            dashboard.live_extract_bytes = 0
                        dashboard.refresh()
                        _enqueue_convert("dir", dir_path)
                    else:
                        with dashboard._lock:
                            dashboard.extract_done += 1
                            dashboard.live_extract_bytes = 0
                        dashboard.refresh()
                        for p in ready_paths:
                            _enqueue_convert("file", p)
                except Exception as error:
                    extract_errors.append(error)
        finally:
            shutil.rmtree(extracting_dir, ignore_errors=True)
            convert_queue.put(None)

    copy_thread = threading.Thread(target=_copy_worker, daemon=True)
    extract_thread = threading.Thread(target=_extract_worker, daemon=True)
    copy_thread.start()
    extract_thread.start()

    grand_before = 0
    grand_after = 0

    def _on_progress(event):
        if event.stage not in ("video", "image"):
            return
        if event.status == "started":
            with dashboard._lock:
                dashboard.active_files[event.path] = 0.0
            dashboard.refresh()
            return
        if event.status == "progress":
            if event.percent is not None:
                with dashboard._lock:
                    dashboard.active_files[event.path] = float(event.percent)
                dashboard.refresh()
            return
        if event.status not in TERMINAL_STATUSES:
            return
        with dashboard._lock:
            dashboard.active_files.pop(event.path, None)
            if event.status == "completed":
                dashboard.done += 1
            elif event.status == "skipped":
                dashboard.skipped += 1
            elif event.status == "failed":
                dashboard.failed += 1
            processed = dashboard.done + dashboard.skipped + dashboard.failed
            total_files = dashboard.files_discovered
            skipped = dashboard.skipped
            done = dashboard.done
        dashboard.refresh(
            text_line=f"proses {processed}/{total_files} skipped:{skipped} done:{done}"
        )

    try:
        while True:
            task = convert_queue.get()
            if task is None:
                break
            kind, target_path = task
            if kind == "dir":
                item_before = _folder_total_bytes(target_path)
                grand_before += item_before
                active_convert_dir[0] = target_path
                with dashboard._lock:
                    dashboard.before_bytes = grand_before
                    dashboard.live_convert_bytes = item_before
                dashboard.refresh(force=True)
                with open(os.devnull, "w", encoding="utf-8") as devnull:
                    ctx_out = redirect_stdout(devnull) if quiet else redirect_stdout(sys.stdout)
                    ctx_err = redirect_stderr(devnull) if quiet else redirect_stderr(sys.stderr)
                    with ctx_out, ctx_err:
                        try:
                            video_converter(
                                target_path,
                                threads=convert.default_threads(),
                                cpu_quota=convert.default_cpu_quota(),
                                progress_callback=_on_progress,
                            )
                        except Exception as error:
                            print(f"Error video: {error}", file=sys.__stdout__, flush=True)
                        try:
                            image_compressor(target_path, progress_callback=_on_progress)
                        except Exception as error:
                            print(f"Error gambar: {error}", file=sys.__stdout__, flush=True)
                active_convert_dir[0] = None
                item_after = _folder_total_bytes(target_path)
                grand_after += item_after
                with dashboard._lock:
                    dashboard.folders_done += 1
                    dashboard.live_convert_bytes = 0
                    dashboard.after_bytes = grand_after
                dashboard.refresh(force=True)
            else:
                item_before = _entry_size_bytes(target_path)
                grand_before += item_before
                with dashboard._lock:
                    dashboard.before_bytes = grand_before
                dashboard.refresh(force=True)
                lower = target_path.lower()
                if lower.endswith(convert.VIDEO_EXT) and "recode" not in os.path.basename(lower):
                    base_name, _ = os.path.splitext(target_path)
                    recode_path = f"{base_name}_recode.mp4"
                    with open(os.devnull, "w", encoding="utf-8") as devnull:
                        ctx_out = redirect_stdout(devnull) if quiet else redirect_stdout(sys.stdout)
                        ctx_err = redirect_stderr(devnull) if quiet else redirect_stderr(sys.stderr)
                        with ctx_out, ctx_err:
                            convert.convert_ts_to_mp4(
                                target_path,
                                threads=convert.default_threads(),
                                cpu_quota=convert.default_cpu_quota(),
                                progress_callback=_on_progress,
                            )
                    if not os.path.isfile(target_path) and os.path.isfile(recode_path):
                        grand_after += _entry_size_bytes(recode_path)
                    else:
                        grand_after += _entry_size_bytes(target_path)
                else:
                    grand_after += _entry_size_bytes(target_path)
                with dashboard._lock:
                    dashboard.after_bytes = grand_after
                dashboard.refresh(force=True)

        copy_thread.join()
        extract_thread.join()
    finally:
        stop_ticker.set()
        if ticker_thread.is_alive():
            ticker_thread.join(timeout=2.0)

    if copy_errors:
        print(f"Peringatan error copy: {copy_errors[0]}", flush=True)
    if extract_errors:
        print(f"Peringatan error extract: {extract_errors[0]}", flush=True)

    if grand_before > 0:
        saved_pct = (grand_before - grand_after) / grand_before * 100
        dashboard.refresh(
            force=True,
            text_line=(
                f"Total penghematan: {_format_size(grand_before)} -> "
                f"{_format_size(grand_after)} (hemat {saved_pct:.1f}%)"
            ),
        )

    ok = True
    if backup:
        with dashboard._lock:
            dashboard.phase = "Grouping, 7z & Backup Drive"
        dashboard.refresh(force=True)
        ok = archive_and_backup_path(
            work_dir, backup_root=backup_root, max_bytes=max_bytes, quiet=quiet
        )
        if ok and cleanup_source and not copy_errors:
            if backup_is_remote:
                dest_remote = _rclone_join(backup_root, os.path.basename(work_dir))
                try:
                    dest_entries = _rclone_list_entries(dest_remote)
                except Exception:
                    dest_entries = []
                has_archives = any(
                    ".7z" in entry.get("Name", "").lower()
                    for entry in dest_entries
                    if not entry.get("IsDir")
                )
            else:
                dest_dir = os.path.join(backup_root, os.path.basename(work_dir))
                has_archives = any(
                    ".7z" in name.lower()
                    for name in os.listdir(dest_dir)
                ) if os.path.isdir(dest_dir) else False
            if has_archives:
                if source_is_remote:
                    if _rclone_cleanup_remote_dir(source_dir):
                        print("Isi folder sumber telah dibersihkan setelah backup terverifikasi.", flush=True)
                else:
                    for item in os.listdir(source_dir):
                        item_path = os.path.join(source_dir, item)
                        if os.path.isdir(item_path):
                            shutil.rmtree(item_path)
                        else:
                            os.remove(item_path)
                    print("Isi folder sumber telah dibersihkan setelah backup terverifikasi.", flush=True)

    with dashboard._lock:
        dashboard.phase = "Selesai" if ok else "Selesai dengan catatan"
    dashboard.refresh(force=True)

    if shutdown:
        shutdown_colab_runtime()
    return ok


def _parse_flag_value(argv, flag):
    if flag in argv:
        idx = argv.index(flag)
        if idx + 1 < len(argv):
            return argv[idx + 1]
    return None


def main():
    if "--background" in sys.argv or "-b" in sys.argv:
        child_args = [arg for arg in sys.argv[1:] if arg not in ("--background", "-b")]
        if "--plain" not in child_args:
            child_args.append("--plain")
        log_path = os.path.abspath("jalan.log")
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        with open(log_path, "w", encoding="utf-8") as log_file:
            proc = subprocess.Popen(
                [sys.executable, os.path.abspath(__file__), *child_args],
                stdin=subprocess.DEVNULL,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                env=env,
                start_new_session=True,
            )
        print(f"Berjalan di background (PID {proc.pid}). Log: {log_path}")
        return

    _ensure_dependencies()
    if "--backup" in sys.argv:
        backup = True
    elif "--no-backup" in sys.argv:
        backup = False
    else:
        backup = is_colab()
    shutdown = "--shutdown" in sys.argv
    explicit_backup_dir = _parse_flag_value(sys.argv, "--backup-dir")

    if "--pipeline" in sys.argv:
        idx = sys.argv.index("--pipeline")
        positional = []
        skip_next = False
        for arg in sys.argv[idx + 1:]:
            if skip_next:
                skip_next = False
                continue
            if arg == "--backup-dir":
                skip_next = True
                continue
            if arg.startswith("-"):
                continue
            positional.append(arg)
        source_dir = positional[0] if len(positional) >= 1 else "/content/drive/MyDrive/backup/colab_belum"
        work_dir = positional[1] if len(positional) >= 2 else "/content/colab"
        if explicit_backup_dir:
            backup_root = explicit_backup_dir
        elif _is_rclone_remote(source_dir):
            backup_root = f"{_rclone_remote_name(source_dir)}:backup/colab/hasil"
        else:
            backup_root = DRIVE_BACKUP_DIR
        run_colab_pipeline(
            source_dir,
            work_dir,
            backup_root=backup_root,
            backup=backup,
            cleanup_source=("--keep-source" not in sys.argv),
            shutdown=shutdown,
        )
        return

    backup_root = explicit_backup_dir or DRIVE_BACKUP_DIR
    plain = is_colab() or "--plain" in sys.argv
    if plain:
        try:
            process_file("list.txt", plain=True, backup=backup, backup_root=backup_root)
        except Exception as error:
            print(f"Error: {error}")
        if shutdown:
            shutdown_colab_runtime()
        return

    console = Console()
    try:
        process_file("list.txt", console=console, plain=False, backup=backup, backup_root=backup_root)
    except Exception as error:
        console.print(
            Panel(
                escape(f"Error: {error}"),
                title="Process log",
                border_style="red",
            )
        )
    if shutdown:
        shutdown_colab_runtime()


if __name__ == "__main__":
    main()
