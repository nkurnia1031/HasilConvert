import html
import importlib
import hashlib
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
from dataclasses import dataclass, field
from getpass import getpass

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
    if not missing:
        return True

    names = [name for name, _ in missing]
    if shutil.which("apt-get"):
        pkgs = [pkg for _, pkg in missing]
        print(f"Dependensi belum terpasang ({', '.join(names)}). Menjalankan instalasi ({', '.join(pkgs)})...")
        subprocess.run(_with_sudo(["apt-get", "update"]))
        return subprocess.run(_with_sudo(["apt-get", "install", "-y"] + pkgs)).returncode == 0
    for mgr, pkg_map in (
        ("dnf", {"ffmpeg": "ffmpeg", "imagemagick": "ImageMagick", "7z": "p7zip-plugins"}),
        ("yum", {"ffmpeg": "ffmpeg", "imagemagick": "ImageMagick", "7z": "p7zip-plugins"}),
        ("pacman", {"ffmpeg": "ffmpeg", "imagemagick": "imagemagick", "7z": "p7zip"}),
        ("apk", {"ffmpeg": "ffmpeg", "imagemagick": "imagemagick", "7z": "p7zip"}),
        ("brew", {"ffmpeg": "ffmpeg", "imagemagick": "imagemagick", "7z": "p7zip"}),
        ("choco", {"ffmpeg": "ffmpeg", "imagemagick": "imagemagick", "7z": "7zip"}),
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

try:
    import cryptography  # noqa: F401
    import pexpect  # noqa: F401
except ImportError:
    if not _ensure_python_dependencies():
        raise RuntimeError("Dependensi enkripsi dan 7-Zip tidak dapat dipasang.")

from handoff import (
    FORMAT_VERSION as HANDOFF_VERSION,
    HandoffError,
    load_handoff,
    save_handoff,
)

import convert
import extract
import img_compress
from sevenzip import run_7z


TERMINAL_STATUS_COUNTERS = {
    "completed": "done",
    "skipped": "skipped",
    "failed": "failed",
}
TERMINAL_STATUSES = set(TERMINAL_STATUS_COUNTERS)
IMAGE_COMPRESSION_TEMP_PREFIXES = (
    ".img_compress_tmp_",
    ".img_compress_zip_tmp_",
)


@dataclass
class CheckpointFile:
    source_path: str
    status: str
    resume_skip: bool


@dataclass(frozen=True)
class SourceUnit:
    key: str
    names: tuple
    fingerprint: object


@dataclass
class CheckpointBatch:
    upload_path: str
    job_dir: str
    folder_name: str
    source_unit: SourceUnit
    destination: str
    files: list
    complete_children: list
    unit_complete: bool
    completed_child_paths: dict
    completed_source_units: dict = field(default_factory=dict)
    partial_source_unit: object = None


@dataclass
class ConversionCheckpoint:
    source_unit: SourceUnit
    target_path: str
    folder_name: str
    children: dict = field(default_factory=dict)
    child_expected: dict = field(default_factory=dict)
    child_done: dict = field(default_factory=dict)
    child_source_units: dict = field(default_factory=dict)
    parent_pending: list = field(default_factory=list)
    parent_bytes: int = 0
    parent_deferred_upscale: list = field(default_factory=list)
    parent_deferred_upscale_bytes: int = 0
    parent_deferred_source_units: dict = field(default_factory=dict)
    parent_children: list = field(default_factory=list)
    parent_source_units: dict = field(default_factory=dict)
    all_source_paths: set = field(default_factory=set)
    single_file: bool = False
    terminal_paths: set = field(default_factory=set)
    moved_total_bytes: int = 0
    moved_dir_bytes: dict = field(default_factory=dict)
    lock: object = field(default_factory=threading.Lock)


def _new_checkpoint_child_state():
    return {
        "pending": [],
        "bytes": 0,
        "pending_bytes": 0,
        "deferred_upscale": [],
        "deferred_upscale_bytes": 0,
        "uses_child_destination": False,
        "complete": False,
    }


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
DRIVE_BACKUP_DIR = "/content/drive/MyDrive/backup/colab"
COLAB_PASS_FILE = "/content/colab_belum/.pass"


def _entry_size_bytes(entry_path):
    if os.path.isfile(entry_path):
        try:
            return os.path.getsize(entry_path)
        except OSError:
            return 0
    return _folder_total_bytes(entry_path)


def _dir_direct_bytes(dir_path):
    if not os.path.isdir(dir_path):
        return 0
    total = 0
    try:
        for name in os.listdir(dir_path):
            filepath = os.path.join(dir_path, name)
            if os.path.isfile(filepath):
                try:
                    total += os.path.getsize(filepath)
                except OSError:
                    pass
    except OSError:
        pass
    return total


def _read_pass_file(pass_file):
    if not pass_file or not os.path.isfile(pass_file):
        return None
    try:
        with open(pass_file, "r", encoding="utf-8") as file:
            for line in file:
                password = line.strip()
                if password:
                    return password
    except OSError:
        pass
    return None


def _read_path_password(root_path, extra_dirs=()):
    session_password = os.environ.get("HASILCONVERT_PASSWORD", "").strip()
    if session_password:
        return session_password

    abs_root = os.path.abspath(root_path)
    candidates = [os.path.join(abs_root, ".pass")]
    for directory in extra_dirs or ():
        if directory:
            candidates.append(os.path.join(os.path.abspath(directory), ".pass"))

    parent = os.path.dirname(abs_root)
    while parent and parent != abs_root:
        candidates.append(os.path.join(parent, ".pass"))
        next_parent = os.path.dirname(parent)
        if next_parent == parent:
            break
        parent = next_parent

    candidates.append(COLAB_PASS_FILE)
    candidates.append(os.path.join(_SCRIPT_DIR, ".pass"))

    seen = set()
    for candidate in candidates:
        norm = os.path.normcase(os.path.abspath(candidate))
        if norm in seen:
            continue
        seen.add(norm)
        password = _read_pass_file(candidate)
        if password:
            return password

    return None


def _handoff_path(source_dir):
    return os.path.join(source_dir, ".handoff", "state.enc")


def _source_unit_key(source_names):
    names = sorted({str(name) for name in source_names}, key=lambda name: name.casefold())
    encoded = json.dumps(names, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _source_fingerprint(source_dir, source_names):
    entries = []

    def append_stat(path, relative_path, entry_type):
        try:
            stat = os.stat(path)
        except OSError:
            return False
        entries.append(
            {
                "path": relative_path.replace(os.sep, "/"),
                "type": entry_type,
                "size": stat.st_size if entry_type == "file" else 0,
                "mtime_ns": (
                    getattr(stat, "st_mtime_ns", int(stat.st_mtime * 1_000_000_000))
                    if entry_type == "file"
                    else 0
                ),
                "ctime_ns": (
                    getattr(stat, "st_ctime_ns", int(stat.st_ctime * 1_000_000_000))
                    if entry_type == "file"
                    else 0
                ),
            }
        )
        return True

    for name in sorted(source_names, key=lambda item: item.casefold()):
        source_path = os.path.join(source_dir, *name.split("/"))
        if os.path.isdir(source_path):
            if not append_stat(source_path, name, "directory"):
                return None
            for current_root, directories, files in os.walk(source_path):
                directories.sort(key=str.casefold)
                files.sort(key=str.casefold)
                relative_root = os.path.relpath(current_root, source_dir)
                for directory in directories:
                    directory_path = os.path.join(current_root, directory)
                    relative_path = os.path.join(relative_root, directory)
                    if not append_stat(directory_path, relative_path, "directory"):
                        return None
                for filename in files:
                    file_path = os.path.join(current_root, filename)
                    relative_path = os.path.join(relative_root, filename)
                    if not append_stat(file_path, relative_path, "file"):
                        return None
        elif os.path.isfile(source_path):
            if not append_stat(source_path, name, "file"):
                return None
        else:
            return None

    encoded = json.dumps(entries, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _is_7z_archive(filename):
    lower = filename.lower()
    return lower.endswith(".7z") or re.search(r"\.7z\.\d+$", lower) is not None


def _iter_7z_archives(directory, recursive=False):
    if not os.path.isdir(directory):
        return
    if recursive:
        for current_root, directories, files in os.walk(directory):
            directories[:] = sorted(
                (name for name in directories if not name.startswith(".")),
                key=str.casefold,
            )
            for filename in sorted(files, key=str.casefold):
                if _is_7z_archive(filename):
                    yield os.path.join(current_root, filename)
    else:
        for filename in sorted(os.listdir(directory), key=str.casefold):
            if _is_7z_archive(filename):
                yield os.path.join(directory, filename)


def _archive_part_record(archive_path, backup_root):
    try:
        size_bytes = os.path.getsize(archive_path)
    except OSError:
        return None
    return {
        "path": os.path.relpath(archive_path, backup_root).replace(os.sep, "/"),
        "size_bytes": size_bytes,
    }


def _archive_inventory(destination_dir, backup_root):
    inventory = []
    for archive_path in _iter_7z_archives(destination_dir, recursive=True):
        part = _archive_part_record(archive_path, backup_root)
        if part:
            inventory.append(part)
    return sorted(inventory, key=lambda part: part["path"].casefold())


def _verified_archive_parts(archive_parts, backup_root):
    if not isinstance(archive_parts, list) or not archive_parts:
        return False

    root = os.path.realpath(backup_root)
    volume_numbers = {}
    for part in archive_parts:
        if not isinstance(part, dict):
            return False
        relative_path = part.get("path")
        expected_size = part.get("size_bytes")
        if not isinstance(relative_path, str) or not isinstance(expected_size, int):
            return False
        archive_path = os.path.realpath(os.path.join(root, relative_path))
        try:
            if os.path.commonpath((root, archive_path)) != root:
                return False
            actual_size = os.path.getsize(archive_path) if os.path.isfile(archive_path) else -1
            if actual_size != expected_size or actual_size <= 0 or actual_size > MAX_GROUP_BYTES:
                return False
        except (OSError, ValueError):
            return False
        volume_match = re.search(r"^(.*\.7z)\.(\d+)$", relative_path, re.IGNORECASE)
        if volume_match:
            base, number = volume_match.groups()
            volume_numbers.setdefault(base.casefold(), []).append(int(number))

    return all(
        sorted(numbers) == list(range(1, len(numbers) + 1))
        for numbers in volume_numbers.values()
    )


def _verified_handoff_record(record, fingerprint, backup_root):
    if (
        not isinstance(record, dict)
        or record.get("status") not in ("partial", "uploaded")
        or record.get("fingerprint") != fingerprint
    ):
        return False
    if not _verified_archive_parts(record.get("archive_parts"), backup_root):
        return False
    if record.get("status") == "partial":
        files = record.get("files")
        return isinstance(files, dict) and all(
            isinstance(file_record, dict)
            and _verified_archive_parts(file_record.get("archive_parts"), backup_root)
            for file_record in files.values()
        )
    return True


def _move_archive_batch_to_drive(batch_dir, backup_root, destination, before_parts=()):
    if not _ensure_drive_mount_ready(backup_root):
        return []

    destination_dir = os.path.join(backup_root, *destination.split("/"))
    os.makedirs(destination_dir, exist_ok=True)
    before_paths = {part["path"] for part in before_parts if isinstance(part, dict)}

    archive_names = [
        os.path.basename(path) for path in _iter_7z_archives(batch_dir)
    ]
    if not archive_names:
        return []

    existing_indexes = []
    for name in os.listdir(destination_dir):
        match = re.match(r"^group (\d+)\.7z(?:\.\d+)?$", name, re.IGNORECASE)
        if match:
            existing_indexes.append(int(match.group(1)))
    next_index = max(existing_indexes, default=0) + 1

    renamed = {}
    logical_archives = []
    expected_sizes = {}
    for name in archive_names:
        match = re.match(r"^(.*\.7z)(\.\d+)?$", name, re.IGNORECASE)
        if not match:
            continue
        old_base, volume_suffix = match.groups()
        if old_base not in renamed:
            renamed[old_base] = f"group {next_index + len(logical_archives)}.7z"
            logical_archives.append(old_base)
        new_name = renamed[old_base] + (volume_suffix or "")
        source_path = os.path.join(batch_dir, name)
        expected_sizes[new_name] = os.path.getsize(source_path)
        shutil.move(source_path, os.path.join(destination_dir, new_name))

    moved_parts = []
    for name, expected_size in expected_sizes.items():
        archive_path = os.path.join(destination_dir, name)
        part = _archive_part_record(archive_path, backup_root)
        if (
            part is None
            or part["path"] in before_paths
            or part["size_bytes"] != expected_size
        ):
            return []
        moved_parts.append(part)
    return moved_parts if _verified_archive_parts(moved_parts, backup_root) else []


def _is_archive_or_meta(filename):
    lower = filename.lower()
    if lower == ".pass":
        return True
    return lower.endswith(".7z") or ".7z." in lower


def group_items_by_size(root_path, max_bytes=MAX_GROUP_BYTES, files_only=False):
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
        if files_only and not os.path.isfile(item_path):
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


def compress_groups_with_7z(root_path, group_names=None, quiet=False, password=None):
    abs_root = os.path.abspath(root_path)
    if group_names is None:
        group_names = [
            name
            for name in sorted(os.listdir(abs_root))
            if os.path.isdir(os.path.join(abs_root, name)) and not name.startswith(".")
        ]
    if not group_names:
        return True

    resolved_password = (password.strip() if password else None) or _read_path_password(abs_root)
    if not resolved_password:
        print("Password arsip belum diisi.", flush=True)
        return False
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
            "-p",
            "-sdel",
        ]
        result = run_7z(
            cmd,
            cwd=abs_root,
            password=resolved_password,
            quiet=quiet,
        )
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


def _ensure_drive_mount_ready(backup_root):
    if backup_root.startswith("/content/drive/MyDrive") and not os.path.isdir("/content/drive/MyDrive"):
        print("Google Drive belum ter-mount (/content/drive/MyDrive tidak ditemukan); pemindahan dilewati.", flush=True)
        return False
    return True


def move_to_drive_backup(root_path, backup_root=DRIVE_BACKUP_DIR):
    abs_root = os.path.abspath(root_path)
    if not os.path.isdir(abs_root):
        return False

    if not _ensure_drive_mount_ready(backup_root):
        return False

    pass_file = os.path.join(abs_root, ".pass")
    if os.path.isfile(pass_file):
        try:
            os.remove(pass_file)
        except OSError:
            pass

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
                            max_bytes=MAX_GROUP_BYTES, quiet=False, password=None):
    resolved_password = (password.strip() if password else None) or _read_path_password(root_path)
    if not resolved_password:
        print("Password arsip belum diisi.", flush=True)
        return False
    group_names = group_items_by_size(root_path, max_bytes=max_bytes)
    if group_names:
        ok = compress_groups_with_7z(
            root_path,
            group_names=group_names,
            quiet=quiet,
            password=resolved_password,
        )
        if not ok:
            return False
    return move_to_drive_backup(root_path, backup_root=backup_root)


def _backup_loose_files(work_dir, backup_root=DRIVE_BACKUP_DIR,
                        max_bytes=MAX_GROUP_BYTES, quiet=False, password=None):
    loose_groups = group_items_by_size(
        work_dir, max_bytes=max_bytes, files_only=True
    )
    if not loose_groups:
        return True, []
    if not compress_groups_with_7z(
        work_dir,
        group_names=loose_groups,
        quiet=quiet,
        password=password,
    ):
        return False, []
    if not _ensure_drive_mount_ready(backup_root):
        return False, []

    os.makedirs(backup_root, exist_ok=True)
    moved_targets = []
    for name in sorted(os.listdir(work_dir)):
        if name.startswith("."):
            continue
        src_item = os.path.join(work_dir, name)
        if os.path.isfile(src_item):
            dst_item = os.path.join(backup_root, name)
            if os.path.exists(dst_item):
                os.remove(dst_item)
            shutil.move(src_item, dst_item)
            moved_targets.append(dst_item)
    return True, moved_targets


def process_file(file_path, console=None, video_converter=None, image_compressor=None,
                 plain=None, backup=False, backup_root=DRIVE_BACKUP_DIR, password=None):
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
            folder_password = (password.strip() if password else None) or _read_path_password(path)
            archive_and_backup_path(
                path,
                backup_root=backup_root,
                quiet=plain,
                password=folder_password,
            )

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


def _is_multipart_archive_name(filename):
    lower = filename.lower()
    return any(
        re.match(pattern, lower)
        for pattern in (
            r"^.+?\.part\d+\.rar$",
            r"^.+?\.r\d+$",
            r"^.+?\.7z\.\d+$",
            r"^.+?\.zip\.\d+$",
            r"^.+?\.z\d+$",
        )
    )


def _has_missing_multipart_gap(filenames):
    lowers = [os.path.basename(name).lower() for name in filenames]
    numbered = []
    for name in lowers:
        for pattern in (
            r"^.+?\.7z\.(\d+)$",
            r"^.+?\.zip\.(\d+)$",
            r"^.+?\.part(\d+)\.rar$",
        ):
            match = re.match(pattern, name)
            if match:
                numbered.append(int(match.group(1)))
                break
    if numbered:
        unique = sorted(set(numbered))
        if unique != list(range(1, unique[-1] + 1)):
            return True

    z_parts = []
    for name in lowers:
        match = re.match(r"^.+?\.z(\d+)$", name)
        if match:
            z_parts.append(int(match.group(1)))
    if z_parts:
        if not any(name.endswith(".zip") for name in lowers):
            return True
        unique = sorted(set(z_parts))
        if unique != list(range(1, unique[-1] + 1)):
            return True

    r_parts = []
    for name in lowers:
        match = re.match(r"^.+?\.r(\d+)$", name)
        if match:
            r_parts.append(int(match.group(1)))
    if r_parts:
        if not any(name.endswith(".rar") for name in lowers):
            return True
        unique = sorted(set(r_parts))
        if unique != list(range(0, unique[-1] + 1)):
            return True

    return False


def _find_sibling_archive_parts(directory, archive_key):
    if not directory or not os.path.isdir(directory):
        return []
    found = []
    try:
        for name in sorted(os.listdir(directory)):
            if name.startswith("."):
                continue
            full_path = os.path.join(directory, name)
            if os.path.isfile(full_path):
                kind, key = _archive_group_key(name)
                if kind == "archive" and key == archive_key:
                    found.append(name)
    except OSError:
        pass
    return found


def _dir_contains_archive(dir_path):
    for _, _, files in os.walk(dir_path):
        for filename in files:
            if extract.is_main_part(filename) or _is_multipart_archive_name(filename):
                return True
    return False


def _dir_has_files(dir_path):
    if not os.path.isdir(dir_path):
        return False
    for _, dirs, files in os.walk(dir_path):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        if any(not f.startswith(".") for f in files):
            return True
    return False


def _is_non_owner_drive_source(source_dir):
    for candidate in (os.path.abspath(source_dir), os.path.realpath(source_dir)):
        parts = [p.lower() for p in candidate.replace("\\", "/").split("/") if p]
        if ".shortcut-targets-by-id" in parts or "shared with me" in parts:
            return True
    return False


def _source_parent_folder(rel_name):
    if not rel_name or "/" not in rel_name:
        return None
    return rel_name.rsplit("/", 1)[0]


def _collect_dir_source_units(source_dir, rel_dir):
    full_path = os.path.join(source_dir, *rel_dir.split("/"))
    sub_results = []
    direct_grouped = {}
    has_direct_archives = False
    for sub_name in sorted(os.listdir(full_path)):
        if sub_name.startswith("."):
            continue
        sub_path = os.path.join(full_path, sub_name)
        rel_name = f"{rel_dir}/{sub_name}"
        if os.path.isdir(sub_path):
            sub_results.append(_collect_dir_source_units(source_dir, rel_name))
        elif os.path.isfile(sub_path):
            kind, key = _archive_group_key(sub_name)
            if kind == "archive":
                has_direct_archives = True
            direct_grouped.setdefault((kind, key), []).append(rel_name)

    tree_has_archives = has_direct_archives or any(
        sub_has_archives for sub_has_archives, _ in sub_results
    )
    if not tree_has_archives:
        return False, [("dir", [rel_dir])]

    collected = []
    for _, sub_units in sub_results:
        collected.extend(sub_units)
    for (kind, _), rel_names in direct_grouped.items():
        collected.append((kind, sorted(rel_names)))
    return True, collected


def _group_source_entries(source_dir):
    if not os.path.isdir(source_dir):
        return []
    units = []
    grouped_files = {}
    for name in sorted(os.listdir(source_dir)):
        if name.startswith("."):
            continue
        full_path = os.path.join(source_dir, name)
        if os.path.isdir(full_path):
            _, dir_units = _collect_dir_source_units(source_dir, name)
            units.extend(dir_units)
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

    def __init__(self, total_units=0, total_copy_bytes=0, log_path=None,
                 heartbeat_interval=30.0):
        self.total_units = total_units
        self.total_copy_bytes = total_copy_bytes
        self.log_path = log_path
        self.heartbeat_interval = heartbeat_interval
        self.copy_done = 0
        self.copy_bytes = 0
        self.live_staging_bytes = 0
        self.extract_done = 0
        self.live_extract_bytes = 0
        self.folders_discovered = 0
        self.folders_done = 0
        self.groups_created = 0
        self.upload_done = 0
        self.upload_parts = 0
        self.upload_active = 0
        self.files_discovered = 0
        self.videos_discovered = 0
        self.images_discovered = 0
        self.done = 0
        self.skipped = 0
        self.failed = 0
        self.upscaled = 0
        self.active_files = {}
        self.active_operations = {}
        self.active_folder_info = ""
        self.active_folder_detail = ""
        self.before_bytes = 0
        self.after_bytes = 0
        self.live_convert_bytes = 0
        self.phase = "Menyiapkan pipeline..."
        self._start_time = time.monotonic()
        self._last_update = 0.0
        self._last_log_write = 0.0
        self._last_heartbeat = self._start_time
        self._last_logged_line = None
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

    def _active_file_entries(self):
        entries = []
        for path in sorted(self.active_files):
            pct = float(self.active_files[path])
            op = self.active_operations.get(path) or "Convert"
            entries.append((os.path.basename(path), op, pct))
        return entries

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

        upload_denom = max(self.groups_created, self.upload_done, self.folders_discovered)
        upload_pct = (
            min(100.0, self.upload_done / upload_denom * 100)
            if upload_denom
            else 0.0
        )
        upload_active_label = f" · aktif {self.upload_active}" if self.upload_active else ""

        current_after = self.after_bytes + self.live_convert_bytes
        saved_pct = (
            (self.before_bytes - current_after) / self.before_bytes * 100
            if self.before_bytes > 0
            else 0.0
        )
        upscale_note = f" (upscale {self.upscaled})" if self.upscaled else ""
        active_entries = self._active_file_entries()
        active_html = ""
        if active_entries:
            rows = []
            for filename, op, pct in active_entries[:8]:
                op_lower = op.lower()
                if op_lower.startswith("upscale"):
                    badge_bg = "#7c3aed"
                elif op_lower.startswith("gambar") or op_lower.startswith("image"):
                    badge_bg = "#059669"
                else:
                    badge_bg = "#2563eb"
                rows.append(
                    "<div style='display:flex;justify-content:space-between;align-items:center;"
                    "gap:8px;font-size:11px;margin-top:4px;'>"
                    "<div style='display:flex;align-items:center;gap:6px;min-width:0;'>"
                    f"<span style='background:{badge_bg};color:#fff;padding:1px 6px;"
                    f"border-radius:4px;font-size:10px;white-space:nowrap;'>{html.escape(op)}</span>"
                    f"<span style='overflow:hidden;text-overflow:ellipsis;white-space:nowrap;"
                    f"color:#d1d5db;'>{html.escape(filename)}</span>"
                    "</div>"
                    f"<span style='color:#9ca3af;white-space:nowrap;'>{pct:.0f}%</span>"
                    "</div>"
                )
            active_html = (
                "<div style='margin-top:10px;padding-top:8px;border-top:1px solid #2e3444;'>"
                "<div style='font-size:11px;color:#9ca3af;margin-bottom:2px;'>Sedang diproses:</div>"
                + "".join(rows)
                + "</div>"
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
            f"<div><div style='display:flex;justify-content:space-between;margin-bottom:3px;'>"
            f"<span>Grouping, 7z &amp; Upload</span><span>{self.upload_done} upload · {self.groups_created} grup"
            f"{upload_active_label} · {upload_pct:.0f}%</span></div>"
            f"{self._bar(upload_pct, '#f59e0b')}</div>"
            "</div>"
            "<div style='display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin-top:12px;"
            "padding-top:10px;border-top:1px solid #2e3444;font-size:12px;'>"
            f"<div><span style='color:#9ca3af;'>Media:</span> {self.videos_discovered} video, {self.images_discovered} gambar</div>"
            f"<div><span style='color:#9ca3af;'>Status:</span> done {self.done}{upscale_note} · skip {self.skipped} · fail {self.failed}</div>"
            f"<div><span style='color:#9ca3af;'>Ukuran:</span> {_format_size(self.before_bytes)} &rarr; {_format_size(current_after)} ({saved_pct:.1f}%)</div>"
            "</div>"
            f"{active_html}"
            "</div>"
        )

    def _render_text_summary(self):
        processed = self.done + self.skipped + self.failed
        current_copy_bytes = self.copy_bytes + self.live_staging_bytes
        current_after = self.after_bytes + self.live_convert_bytes
        saved_pct = (
            (self.before_bytes - current_after) / self.before_bytes * 100
            if self.before_bytes > 0
            else 0.0
        )
        folder_part = f" | Aktif: {self.active_folder_info}" if self.active_folder_info else ""
        detail_part = f"\n{self.active_folder_detail}" if self.active_folder_detail else ""
        active_entries = self._active_file_entries()
        active_part = ""
        if active_entries:
            active_part = "\n" + "\n".join(
                f"  - [{op}] {filename} ({pct:.0f}%)"
                for filename, op, pct in active_entries
            )
        return (
            f"[{self._elapsed_str()}] {self.phase} | "
            f"Copy {self.copy_done}/{self.total_units} ({_format_size(current_copy_bytes)}) | "
            f"Extract {self.extract_done}/{self.total_units} | "
            f"Media {processed}/{self.files_discovered} "
            f"(done:{self.done} skip:{self.skipped} fail:{self.failed} aktif:{len(self.active_files)}) | "
            f"Grouping {self.groups_created} grup | "
            f"Upload {self.upload_done} ({self.upload_parts} arsip){folder_part} | "
            f"Ukuran {_format_size(self.before_bytes)} -> {_format_size(current_after)} ({saved_pct:.1f}%)"
            f"{detail_part}"
            f"{active_part}"
        )

    def render_final_summary(self, grand_before, grand_after):
        processed = self.done + self.skipped + self.failed
        saved_pct = (
            (grand_before - grand_after) / grand_before * 100
            if grand_before > 0
            else 0.0
        )
        lines = [
            f"[{self._elapsed_str()}] Ringkasan akhir:",
            f"- Copy Drive   : {self.copy_done}/{self.total_units} item ({_format_size(self.copy_bytes)})",
            f"- Extract      : {self.extract_done}/{self.total_units} item",
            f"- Convert      : {processed}/{self.files_discovered} file (done:{self.done} skip:{self.skipped} fail:{self.failed})",
        ]
        if self.upscaled > 0:
            lines.append(f"- Upscale      : {self.upscaled} video")
        lines.extend(
            [
                f"- Grouping 7z  : {self.groups_created} grup",
                f"- Upload Drive : {self.upload_done} grup ({self.upload_parts} file arsip)",
                f"- Penghematan  : {_format_size(grand_before)} -> {_format_size(grand_after)} (hemat {saved_pct:.1f}%)",
            ]
        )
        return "\n".join(lines)

    def _write_log_line(self, now, force=False, text_line=None):
        if not self.log_path:
            return
        line = text_line or self._render_text_summary()
        if not force and (now - self._last_log_write) < 5.0:
            return
        if line == self._last_logged_line and (now - self._last_log_write) < 15.0:
            return
        try:
            os.makedirs(os.path.dirname(self.log_path), exist_ok=True)
            with open(self.log_path, "a", encoding="utf-8") as log_file:
                log_file.write(line + "\n")
            self._last_log_write = now
            self._last_logged_line = line
        except OSError:
            pass

    def refresh(self, force=False, text_line=None):
        with self._lock:
            now = time.monotonic()
            self._write_log_line(now, force=force, text_line=text_line)
            if self.is_html:
                if (
                    self.heartbeat_interval is not None
                    and (now - self._last_heartbeat) >= self.heartbeat_interval
                ):
                    self._last_heartbeat = now
                    print(self._render_text_summary(), flush=True)
                if not force and (now - self._last_update) < 0.25:
                    return
                self._last_update = now
                try:
                    self._handle.update(self._html_cls(self._render_html()))
                except Exception:
                    self._handle = None
                    print(text_line or self._render_text_summary(), flush=True)
            elif text_line:
                print(text_line, flush=True)


def run_colab_pipeline(source_dir, work_dir, backup_root=DRIVE_BACKUP_DIR,
                       max_bytes=MAX_GROUP_BYTES, backup=True,
                       cleanup_source=True, shutdown=False, quiet=None,
                       video_converter=None, image_compressor=None,
                       extractor=None, password=None):
    source_dir = os.path.abspath(source_dir)
    work_dir = os.path.abspath(work_dir)
    if quiet is None:
        quiet = is_colab()
    video_converter = video_converter or convert.convert_all_ts_files
    image_compressor = image_compressor or img_compress.compress_images
    extractor = extractor or extract.extract_archive

    if not os.path.isdir(source_dir):
        print(f"Folder sumber tidak ditemukan: {source_dir}", flush=True)
        return False

    password = (password.strip() if password else None) or _read_path_password(
        work_dir, extra_dirs=(source_dir,)
    )
    handoff_path = _handoff_path(source_dir)
    if backup and not password:
        print("Password arsip dan handoff belum diisi.", flush=True)
        return False
    try:
        handoff_state = (
            load_handoff(handoff_path, password)
            if backup
            else {"version": HANDOFF_VERSION, "sources": {}}
        )
    except HandoffError as error:
        print(f"Catatan handoff tidak dapat dibuka: {error}", flush=True)
        return False

    os.makedirs(work_dir, exist_ok=True)
    staging_dir = os.path.join(work_dir, ".staging")
    extracting_dir = os.path.join(work_dir, ".extracting")
    uploading_dir = os.path.join(work_dir, ".uploading")
    os.makedirs(staging_dir, exist_ok=True)
    os.makedirs(extracting_dir, exist_ok=True)
    if backup:
        os.makedirs(uploading_dir, exist_ok=True)

    units = _group_source_entries(source_dir)
    source_fingerprints = {
        _source_unit_key(names): _source_fingerprint(source_dir, names)
        for _, names in units
    }
    saved_units = set()
    saved_records = {}
    if backup:
        for _, names in units:
            unit_key = _source_unit_key(names)
            record = handoff_state["sources"].get(unit_key)
            fingerprint = source_fingerprints.get(unit_key)
            if _verified_handoff_record(record, fingerprint, backup_root):
                saved_records[unit_key] = record
                if record.get("status") == "uploaded":
                    saved_units.add(unit_key)

    total_units = len(units)
    total_copy_bytes = _folder_total_bytes(source_dir)
    progress_log_path = os.path.join(work_dir, ".progress.log")
    dashboard = ColabLiveDisplay(
        total_units=total_units,
        total_copy_bytes=total_copy_bytes,
        log_path=progress_log_path,
    )
    dashboard.phase = "Copy, Extract, Convert & Upload" if backup else "Copy, Extract & Convert"
    dashboard.refresh(
        force=True,
        text_line=f"Pipeline dimulai: {total_units} item dari sumber.",
    )

    extract_queue = queue.Queue()
    convert_queue = queue.Queue()
    backup_queue = queue.Queue()
    copy_errors = []
    extract_errors = []
    backup_errors = []
    backup_failed = [False]
    cleaned_source_names = set()
    active_convert_dir = [None]
    stop_ticker = threading.Event()
    handoff_lock = threading.Lock()
    checkpoint_serial = [0]
    active_checkpoint = [None]
    interrupted = [False]
    conversion_incomplete = [False]

    def _mark_interrupted():
        interrupted[0] = True
        print(
            "Proses dihentikan; menyimpan checkpoint yang sudah siap.",
            file=sys.__stdout__,
            flush=True,
        )

    pending_root = os.path.join(uploading_dir, ".pending")
    had_pending_leftovers = _dir_has_files(pending_root)
    if backup:
        os.makedirs(pending_root, exist_ok=True)

    ready_units_path = os.path.join(work_dir, ".ready_units.json")
    ready_units_lock = threading.Lock()
    try:
        with open(ready_units_path, "r", encoding="utf-8") as ready_file:
            loaded_ready = json.load(ready_file)
            ready_units = loaded_ready if isinstance(loaded_ready, dict) else {}
    except (OSError, ValueError):
        ready_units = {}

    def _save_ready_units_locked():
        try:
            tmp_path = f"{ready_units_path}.tmp"
            with open(tmp_path, "w", encoding="utf-8") as out_file:
                json.dump(ready_units, out_file)
            os.replace(tmp_path, ready_units_path)
        except OSError:
            pass

    def _mark_ready_local_unit(unit_key, fingerprint, ready_kind, ready_path):
        if not unit_key or not ready_path:
            return
        try:
            rel_path = os.path.relpath(ready_path, work_dir).replace(os.sep, "/")
        except ValueError:
            return
        if rel_path.startswith("..") or rel_path == ".":
            return
        with ready_units_lock:
            ready_units[unit_key] = {
                "fingerprint": fingerprint,
                "kind": ready_kind,
                "path": rel_path,
            }
            _save_ready_units_locked()

    def _clear_ready_local_unit(unit_key):
        with ready_units_lock:
            if unit_key in ready_units:
                ready_units.pop(unit_key, None)
                _save_ready_units_locked()

    def _resolve_ready_local_unit(kind, names, expected_fingerprint):
        unit_key = _source_unit_key(names)
        with ready_units_lock:
            entry = dict(ready_units.get(unit_key) or {})
        if entry:
            if entry.get("fingerprint") == expected_fingerprint and entry.get("path"):
                candidate = os.path.join(work_dir, *entry["path"].split("/"))
                entry_kind = entry.get("kind")
                if entry_kind == "dir" and _dir_has_files(candidate) and not _dir_contains_archive(candidate):
                    return "dir", candidate, False
                if entry_kind == "file" and os.path.isfile(candidate):
                    return "file", candidate, False
                return None, None, False
            return None, None, True

        if had_pending_leftovers or not names:
            return None, None, False

        if kind == "archive":
            main_name = next(
                (n for n in names if extract.is_main_part(os.path.basename(n))),
                names[0],
            )
            parent_folder = _source_parent_folder(main_name)
            base_name = extract.get_extract_folder_name(os.path.basename(main_name))
            candidate = (
                os.path.join(work_dir, *parent_folder.split("/"), base_name)
                if parent_folder
                else os.path.join(work_dir, base_name)
            )
            any_part_in_work = any(
                os.path.isfile(os.path.join(work_dir, *n.split("/"))) for n in names
            )
            if not any_part_in_work and _dir_has_files(candidate) and not _dir_contains_archive(candidate):
                return "dir", candidate, False
        elif kind == "dir" and len(names) == 1:
            candidate = os.path.join(work_dir, *names[0].split("/"))
            if _dir_has_files(candidate) and not _dir_contains_archive(candidate):
                return "dir", candidate, False
        elif kind == "file" and len(names) == 1:
            candidate = os.path.join(work_dir, *names[0].split("/"))
            src_file = os.path.join(source_dir, *names[0].split("/"))
            if (
                os.path.isfile(candidate)
                and os.path.isfile(src_file)
                and os.path.getsize(candidate) == os.path.getsize(src_file)
            ):
                return "file", candidate, False
        return None, None, False

    move_source_to_done = _is_non_owner_drive_source(source_dir)

    def _cleanup_source_names(names, expected_fingerprint=None):
        if expected_fingerprint is not None:
            current_fingerprint = _source_fingerprint(source_dir, names)
            if current_fingerprint != expected_fingerprint:
                print(
                    f"Sumber berubah selama proses; tidak dihapus: {', '.join(names)}",
                    flush=True,
                )
                return False
        parent_dirs = set()
        done_root = os.path.join(source_dir, ".selesai")
        for name in names:
            if name in cleaned_source_names:
                continue
            item_path = os.path.join(source_dir, *name.split("/"))
            if move_source_to_done:
                if os.path.exists(item_path):
                    dst_path = os.path.join(done_root, *name.split("/"))
                    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
                    if os.path.isdir(item_path):
                        _merge_move_dir(item_path, dst_path)
                    else:
                        if os.path.exists(dst_path):
                            if os.path.isdir(dst_path):
                                shutil.rmtree(dst_path)
                            else:
                                os.remove(dst_path)
                        shutil.move(item_path, dst_path)
            else:
                if os.path.isdir(item_path):
                    shutil.rmtree(item_path)
                elif os.path.exists(item_path):
                    os.remove(item_path)
            cleaned_source_names.add(name)
            ancestor = _source_parent_folder(name)
            while ancestor:
                parent_dirs.add(ancestor)
                ancestor = _source_parent_folder(ancestor)
        if not move_source_to_done:
            for parent_name in sorted(
                parent_dirs, key=lambda p: (-p.count("/"), p)
            ):
                parent_path = os.path.join(source_dir, *parent_name.split("/"))
                if os.path.isdir(parent_path):
                    try:
                        if not os.listdir(parent_path):
                            os.rmdir(parent_path)
                    except OSError:
                        pass
        _clear_ready_local_unit(_source_unit_key(names))
        return True

    def _ticker_worker():
        while not stop_ticker.wait(1.0):
            staging_bytes = _folder_total_bytes(staging_dir) if os.path.isdir(staging_dir) else 0
            extract_bytes = _folder_total_bytes(extracting_dir) if os.path.isdir(extracting_dir) else 0
            conv_dir = active_convert_dir[0]
            conv_bytes = _folder_total_bytes(conv_dir) if conv_dir and os.path.isdir(conv_dir) else 0
            cp = active_checkpoint[0]
            if conv_dir and cp is not None and not cp.single_file:
                conv_bytes += cp.moved_total_bytes
            with dashboard._lock:
                dashboard.live_staging_bytes = staging_bytes
                dashboard.live_extract_bytes = extract_bytes
                dashboard.live_convert_bytes = conv_bytes
            dashboard.refresh(force=True)

    ticker_thread = threading.Thread(target=_ticker_worker, daemon=True)
    if dashboard.is_html:
        ticker_thread.start()

    def _hide_resumed_files(target_path, source_names):
        record = saved_records.get(_source_unit_key(source_names))
        if not record or record.get("status") != "partial":
            return
        target_name = os.path.basename(target_path)
        target_root = os.path.realpath(target_path)
        for relative_path, file_record in record.get("files", {}).items():
            if not file_record.get("resume_skip"):
                continue
            parts = relative_path.replace("\\", "/").split("/")
            if any(part in ("", ".", "..") for part in parts):
                continue
            candidates = [parts]
            if len(parts) > 1 and parts[0] == target_name:
                candidates.append(parts[1:])
            for candidate_parts in candidates:
                file_path = os.path.realpath(os.path.join(target_path, *candidate_parts))
                try:
                    if os.path.commonpath((target_root, file_path)) != target_root:
                        continue
                except ValueError:
                    continue
                if os.path.isfile(file_path):
                    try:
                        os.remove(file_path)
                    except OSError:
                        pass
                    break

    def _pending_payload_path(checkpoint, archive_rel):
        parts = []
        if checkpoint.folder_name:
            parts.extend(checkpoint.folder_name.split("/"))
        parts.extend(archive_rel.split("/"))
        return os.path.join(pending_root, *parts)

    def _queue_checkpoint_batch(entries, destination, checkpoint,
                                complete_children=(), unit_complete=False,
                                completed_source_units=None):
        entries = list(entries)
        checkpoint_serial[0] += 1
        job_id = f"checkpoint_{checkpoint_serial[0]:06d}"
        job_dir = os.path.join(uploading_dir, job_id)
        upload_path = os.path.join(job_dir, "payload")
        os.makedirs(upload_path, exist_ok=True)
        if (
            checkpoint.folder_name
            and destination.startswith(checkpoint.folder_name + "/")
        ):
            destination_child = destination[len(checkpoint.folder_name) + 1:]
        elif not checkpoint.folder_name and "/" in destination:
            destination_child = destination.split("/")[-1]
        else:
            destination_child = None
        files = []
        completed_child_paths = {
            child: checkpoint.children.get(child, {}).get("all_paths", [])
            for child in complete_children
        }
        resolved_source_units = dict(completed_source_units or {})
        for child in complete_children:
            if child in checkpoint.child_source_units:
                resolved_source_units[child] = checkpoint.child_source_units[child]
        partial_source_unit = (
            checkpoint.child_source_units.get(destination_child)
            if destination_child and not complete_children
            else None
        )
        for entry in entries:
            archive_rel = entry["archive_rel"]
            pack_rel = archive_rel
            if destination_child and entry.get("child") == destination_child:
                prefix_with_sep = destination_child + "/"
                if pack_rel.startswith(prefix_with_sep):
                    pack_rel = pack_rel[len(prefix_with_sep):]
            source_path = _pending_payload_path(checkpoint, archive_rel)
            target_file = os.path.join(upload_path, pack_rel)
            os.makedirs(os.path.dirname(target_file), exist_ok=True)
            if not os.path.isfile(source_path):
                backup_failed[0] = True
                backup_errors.append(FileNotFoundError(source_path))
                shutil.rmtree(job_dir, ignore_errors=True)
                return
            shutil.move(source_path, target_file)
            files.append(
                CheckpointFile(
                    source_path=entry["source_path"],
                    status=entry.get("status", "preserved"),
                    resume_skip=bool(entry.get("resume_skip", True)),
                )
            )
        backup_queue.put(
            CheckpointBatch(
                upload_path=upload_path,
                job_dir=job_dir,
                folder_name=checkpoint.folder_name,
                source_unit=checkpoint.source_unit,
                destination=destination,
                files=files,
                complete_children=list(complete_children),
                unit_complete=unit_complete,
                completed_child_paths=completed_child_paths,
                completed_source_units=resolved_source_units,
                partial_source_unit=partial_source_unit,
            )
        )

    def _flush_parent_checkpoint(checkpoint, unit_complete=False, include_deferred=False):
        if include_deferred and (
            checkpoint.parent_deferred_upscale or checkpoint.parent_deferred_source_units
        ):
            checkpoint.parent_pending.extend(checkpoint.parent_deferred_upscale)
            checkpoint.parent_bytes += checkpoint.parent_deferred_upscale_bytes
            checkpoint.parent_deferred_upscale = []
            checkpoint.parent_deferred_upscale_bytes = 0
            checkpoint.parent_source_units.update(checkpoint.parent_deferred_source_units)
            checkpoint.parent_deferred_source_units = {}
        if (
            not checkpoint.parent_pending
            and not checkpoint.parent_children
            and not checkpoint.parent_source_units
            and not unit_complete
        ):
            return
        _queue_checkpoint_batch(
            checkpoint.parent_pending,
            checkpoint.folder_name,
            checkpoint,
            complete_children=checkpoint.parent_children,
            unit_complete=unit_complete,
            completed_source_units=checkpoint.parent_source_units,
        )
        checkpoint.parent_pending = []
        checkpoint.parent_bytes = 0
        checkpoint.parent_children = []
        checkpoint.parent_source_units = {}

    def _store_checkpoint_payload(checkpoint, source_path, status,
                                  resume_skip=True, source_rel=None,
                                  defer_grouping=False):
        if not os.path.isfile(source_path):
            return
        if os.path.basename(source_path).lower() == ".pass":
            try:
                os.remove(source_path)
            except OSError:
                pass
            return
        if os.path.basename(source_path).startswith(IMAGE_COMPRESSION_TEMP_PREFIXES):
            return
        source_rel = source_rel or os.path.relpath(
            source_path, checkpoint.target_path
        ).replace(os.sep, "/")
        archive_rel = os.path.relpath(
            source_path, checkpoint.target_path
        ).replace(os.sep, "/")
        child = source_rel.split("/", 1)[0] if "/" in source_rel else None
        target = _pending_payload_path(checkpoint, archive_rel)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        if os.path.exists(target):
            return
        size_bytes = os.path.getsize(source_path)
        source_dir_key = os.path.normcase(os.path.dirname(os.path.abspath(source_path)))
        shutil.move(source_path, target)
        checkpoint.moved_total_bytes += size_bytes
        checkpoint.moved_dir_bytes[source_dir_key] = (
            checkpoint.moved_dir_bytes.get(source_dir_key, 0) + size_bytes
        )
        entry = {
            "archive_rel": archive_rel,
            "source_path": source_rel,
            "size_bytes": size_bytes,
            "status": status,
            "resume_skip": resume_skip,
            "child": child,
        }
        checkpoint.all_source_paths.add(source_rel)
        if child:
            child_state = checkpoint.children.setdefault(
                child, _new_checkpoint_child_state()
            )
            if defer_grouping:
                child_state["deferred_upscale"].append(entry)
                child_state["deferred_upscale_bytes"] += size_bytes
                return
            if child_state["uses_child_destination"]:
                _flush_parent_checkpoint(checkpoint)
            child_state["pending"].append(entry)
            child_state["bytes"] += size_bytes
            child_state["pending_bytes"] += size_bytes
            if child_state["pending_bytes"] >= max_bytes:
                child_state["uses_child_destination"] = True
                _flush_parent_checkpoint(checkpoint)
                _queue_checkpoint_batch(
                    child_state["pending"],
                    f"{checkpoint.folder_name}/{child}",
                    checkpoint,
                )
                child_state["pending"] = []
                child_state["pending_bytes"] = 0
        else:
            if defer_grouping:
                checkpoint.parent_deferred_upscale.append(entry)
                checkpoint.parent_deferred_upscale_bytes += size_bytes
                return
            checkpoint.parent_pending.append(entry)
            checkpoint.parent_bytes += size_bytes
            if checkpoint.parent_bytes >= max_bytes:
                _flush_parent_checkpoint(checkpoint)

    def _finalize_checkpoint_child(checkpoint, child, mark_complete=True,
                                   resume_skip=True):
        child_state = checkpoint.children.setdefault(
            child, _new_checkpoint_child_state()
        )
        if child_state["complete"]:
            return
        child_root = os.path.join(checkpoint.target_path, child)
        if os.path.isdir(child_root):
            for current_root, directories, files in os.walk(child_root):
                directories.sort(key=str.casefold)
                for filename in sorted(files, key=str.casefold):
                    if filename.startswith(IMAGE_COMPRESSION_TEMP_PREFIXES):
                        continue
                    _store_checkpoint_payload(
                        checkpoint,
                        os.path.join(current_root, filename),
                        "preserved",
                        resume_skip=resume_skip,
                    )
        if child_state["deferred_upscale"]:
            child_state["pending"].extend(child_state["deferred_upscale"])
            child_state["bytes"] += child_state["deferred_upscale_bytes"]
            child_state["pending_bytes"] += child_state["deferred_upscale_bytes"]
            child_state["deferred_upscale"] = []
            child_state["deferred_upscale_bytes"] = 0
            if child_state["pending_bytes"] >= max_bytes:
                child_state["uses_child_destination"] = True
        child_state["complete"] = mark_complete
        if mark_complete:
            child_state["all_paths"] = sorted(
                path for path in checkpoint.all_source_paths
                if path == child or path.startswith(child + "/")
            )
        if child_state["uses_child_destination"] or not mark_complete:
            if not child_state["uses_child_destination"]:
                _flush_parent_checkpoint(checkpoint)
            if child_state["pending"]:
                _queue_checkpoint_batch(
                    child_state["pending"],
                    f"{checkpoint.folder_name}/{child}",
                    checkpoint,
                    complete_children=(child,) if mark_complete else (),
                )
                child_state["pending"] = []
                child_state["pending_bytes"] = 0
            elif mark_complete:
                _queue_checkpoint_batch(
                    [], f"{checkpoint.folder_name}/{child}", checkpoint,
                    complete_children=(child,),
                )
        else:
            checkpoint.parent_pending.extend(child_state["pending"])
            checkpoint.parent_bytes += child_state["bytes"]
            if mark_complete:
                checkpoint.parent_children.append(child)
            child_state["pending"] = []
            child_state["pending_bytes"] = 0
            if checkpoint.parent_bytes >= max_bytes:
                _flush_parent_checkpoint(checkpoint)

    def _flush_checkpoint(checkpoint, unit_complete=True):
        if checkpoint.single_file:
            if checkpoint.parent_pending or checkpoint.parent_deferred_upscale:
                _flush_parent_checkpoint(
                    checkpoint, unit_complete=unit_complete, include_deferred=True
                )
            elif unit_complete:
                _queue_checkpoint_batch(
                    [], checkpoint.folder_name, checkpoint,
                    unit_complete=True,
                )
            return

        for child in sorted(checkpoint.children, key=str.casefold):
            child_state = checkpoint.children[child]
            expected = checkpoint.child_expected.get(child, 0)
            done = checkpoint.child_done.get(child, 0)
            child_complete = child_state["complete"] or (
                expected > 0 and done >= expected
            )
            if unit_complete or child_complete:
                _finalize_checkpoint_child(checkpoint, child)
            else:
                _finalize_checkpoint_child(
                    checkpoint,
                    child,
                    mark_complete=False,
                    resume_skip=False,
                )
        # The root itself may contain non-media, failed, or unsupported files.
        for current_root, _, files in os.walk(checkpoint.target_path):
            for filename in sorted(files, key=str.casefold):
                if filename.startswith(IMAGE_COMPRESSION_TEMP_PREFIXES):
                    continue
                _store_checkpoint_payload(
                    checkpoint,
                    os.path.join(current_root, filename),
                    "preserved",
                    resume_skip=unit_complete,
                )
        for current_root, directories, files in os.walk(
            checkpoint.target_path, topdown=False
        ):
            if not files and not directories:
                try:
                    os.rmdir(current_root)
                except OSError:
                    pass
        if checkpoint.parent_pending or checkpoint.parent_deferred_upscale:
            _flush_parent_checkpoint(
                checkpoint, unit_complete=unit_complete, include_deferred=True
            )
        elif unit_complete:
            _queue_checkpoint_batch(
                [], checkpoint.folder_name, checkpoint,
                unit_complete=True,
            )

    def _enqueue_convert(kind, path, source_names=()):
        if kind == "dir":
            _hide_resumed_files(path, source_names)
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
        source_names = tuple(source_names)
        source_fingerprint = source_fingerprints.get(_source_unit_key(source_names))
        convert_queue.put((kind, path, source_names, source_fingerprint))

    def _copy_worker():
        try:
            for idx, (kind, names) in enumerate(units, start=1):
                unit_key = _source_unit_key(names)
                record = saved_records.get(unit_key, {})
                saved_loose_file = False
                if kind == "file" and len(names) == 1 and record.get("status") == "partial":
                    file_record = record.get("files", {}).get(names[0], {})
                    saved_loose_file = bool(
                        file_record.get("resume_skip")
                        and _verified_archive_parts(
                            file_record.get("archive_parts"), backup_root
                        )
                    )
                if unit_key in saved_units or saved_loose_file:
                    if cleanup_source:
                        _cleanup_source_names(names, source_fingerprints.get(unit_key))
                    with dashboard._lock:
                        dashboard.copy_done += 1
                        dashboard.extract_done += 1
                    dashboard.refresh(
                        text_line=f"[resume] {idx}/{total_units}: dilewati, arsip terverifikasi"
                    )
                    continue

                ready_kind, ready_local_path, stale_mismatch = _resolve_ready_local_unit(
                    kind, names, source_fingerprints.get(unit_key)
                )
                if ready_kind and ready_local_path:
                    local_bytes = _entry_size_bytes(ready_local_path)
                    _mark_ready_local_unit(
                        unit_key, source_fingerprints.get(unit_key), ready_kind, ready_local_path
                    )
                    with dashboard._lock:
                        dashboard.copy_done += 1
                        dashboard.copy_bytes += local_bytes
                        dashboard.extract_done += 1
                    dashboard.refresh(
                        force=True,
                        text_line=(
                            f"[local] {idx}/{total_units}: sudah siap di workspace "
                            f"({_format_size(local_bytes)}), langsung convert"
                        ),
                    )
                    _enqueue_convert(ready_kind, ready_local_path, source_names=tuple(names))
                    continue

                if stale_mismatch:
                    _clear_ready_local_unit(unit_key)

                if kind == "archive" and names:
                    first_name = names[0]
                    arc_parent = _source_parent_folder(first_name)
                    _, arc_key = _archive_group_key(os.path.basename(first_name))
                    src_scan_dir = (
                        os.path.join(source_dir, *arc_parent.split("/"))
                        if arc_parent
                        else source_dir
                    )
                    sibling_basenames = _find_sibling_archive_parts(src_scan_dir, arc_key)
                    if sibling_basenames:
                        refreshed = [
                            f"{arc_parent}/{b}" if arc_parent else b
                            for b in sibling_basenames
                        ]
                        if set(refreshed) != set(names):
                            names = sorted(set(names) | set(refreshed))
                            source_fingerprints[_source_unit_key(names)] = _source_fingerprint(
                                source_dir, names
                            )

                staged_paths = []
                unit_bytes = 0
                for name in names:
                    src_item = os.path.join(source_dir, *name.split("/"))
                    stg_item = os.path.join(staging_dir, *name.split("/"))
                    os.makedirs(os.path.dirname(stg_item), exist_ok=True)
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
                    dst_item = os.path.join(work_dir, *name.split("/"))
                    os.makedirs(os.path.dirname(dst_item), exist_ok=True)
                    if os.path.isdir(stg_item):
                        if stale_mismatch and os.path.isdir(dst_item):
                            shutil.rmtree(dst_item)
                        _merge_move_dir(stg_item, dst_item)
                    else:
                        if os.path.exists(dst_item):
                            os.remove(dst_item)
                        shutil.move(stg_item, dst_item)
                    ready_paths.append(dst_item)

                needs_extract = (
                    kind == "archive"
                    or (kind == "dir" and ready_paths and _dir_contains_archive(ready_paths[0]))
                )
                with dashboard._lock:
                    dashboard.copy_done += 1
                    dashboard.copy_bytes += unit_bytes
                    dashboard.live_staging_bytes = 0
                    if not needs_extract:
                        dashboard.extract_done += 1

                if needs_extract:
                    dashboard.refresh(
                        text_line=f"[copy] {idx}/{total_units}: siap ({_format_size(unit_bytes)})"
                    )
                    extract_queue.put((idx, kind, ready_paths, tuple(names)))
                else:
                    dashboard.refresh(
                        text_line=(
                            f"[copy] {idx}/{total_units}: siap ({_format_size(unit_bytes)}), "
                            "langsung antre convert"
                        )
                    )
                    if kind == "dir" and ready_paths:
                        _mark_ready_local_unit(
                            _source_unit_key(names),
                            source_fingerprints.get(_source_unit_key(names)),
                            "dir",
                            ready_paths[0],
                        )
                        _enqueue_convert("dir", ready_paths[0], source_names=tuple(names))
                    else:
                        for p in ready_paths:
                            file_source_names = (
                                tuple(names)
                                if len(ready_paths) == 1 and names
                                else (os.path.basename(p),)
                            )
                            _mark_ready_local_unit(
                                _source_unit_key(file_source_names),
                                source_fingerprints.get(_source_unit_key(file_source_names)),
                                "file",
                                p,
                            )
                            _enqueue_convert("file", p, source_names=file_source_names)
        except Exception as error:
            copy_errors.append(error)
        finally:
            shutil.rmtree(staging_dir, ignore_errors=True)
            extract_queue.put(None)

    def _extract_worker():
        deferred_archives = {}
        retry_serial = [0]

        def _extract_nested_archives_recursively(root_dir):
            attempted = set()
            while True:
                found_any = False
                for walk_root, dirs, files in os.walk(root_dir):
                    dirs.sort()
                    for filename in sorted(files):
                        if not extract.is_main_part(filename):
                            continue
                        fpath = os.path.join(walk_root, filename)
                        norm_fpath = os.path.normcase(os.path.abspath(fpath))
                        if norm_fpath in attempted or not os.path.isfile(fpath):
                            continue
                        attempted.add(norm_fpath)
                        found_any = True
                        extractor(
                            fpath,
                            password=password,
                            interactive=False,
                            quiet=quiet,
                        )
                if not found_any:
                    break

        def _attempt_archive_extract(idx, part_paths, source_names, parent_folder,
                                     archive_key, allow_defer=True, is_retry=False):
            retry_serial[0] += 1
            job_dir = os.path.join(
                extracting_dir,
                f"retry_{retry_serial[0]}" if is_retry else f"job_{idx}",
            )
            os.makedirs(job_dir, exist_ok=True)
            moved_paths = []
            main_part = None
            for p in part_paths:
                if not os.path.isfile(p):
                    continue
                dst = os.path.join(job_dir, os.path.basename(p))
                shutil.move(p, dst)
                moved_paths.append(dst)
                if extract.is_main_part(os.path.basename(dst)):
                    main_part = dst

            part_names = [os.path.basename(mp) for mp in moved_paths]
            is_multipart = any(_is_multipart_archive_name(name) for name in part_names)
            has_gap = _has_missing_multipart_gap(part_names)

            if main_part and not has_gap:
                base_name = extract.get_extract_folder_name(os.path.basename(main_part))
                ok = extractor(
                    main_part,
                    password=password,
                    interactive=False,
                    quiet=quiet,
                )
                extracted_src = os.path.join(job_dir, base_name)
                if ok and os.path.isdir(extracted_src):
                    _extract_nested_archives_recursively(extracted_src)
                    target_dir = (
                        os.path.join(work_dir, *parent_folder.split("/"), base_name)
                        if parent_folder
                        else os.path.join(work_dir, base_name)
                    )
                    os.makedirs(os.path.dirname(target_dir), exist_ok=True)
                    _merge_move_dir(extracted_src, target_dir)
                    shutil.rmtree(job_dir, ignore_errors=True)
                    with dashboard._lock:
                        dashboard.extract_done += 1
                        dashboard.live_extract_bytes = 0
                    label = (
                        f"[extract] retry {base_name}: selesai ({len(moved_paths)} part)"
                        if is_retry
                        else f"[extract] {idx}/{total_units}: selesai"
                    )
                    dashboard.refresh(force=is_retry, text_line=label)
                    _enqueue_convert("dir", target_dir, source_names=source_names)
                    return True

            fallback_root = (
                os.path.join(work_dir, *parent_folder.split("/"))
                if parent_folder
                else work_dir
            )
            if allow_defer and is_multipart and moved_paths:
                os.makedirs(fallback_root, exist_ok=True)
                deferred_paths = []
                for mp in moved_paths:
                    if os.path.exists(mp):
                        dst = os.path.join(fallback_root, os.path.basename(mp))
                        shutil.move(mp, dst)
                        deferred_paths.append(dst)
                shutil.rmtree(job_dir, ignore_errors=True)
                deferred_key = (parent_folder, archive_key)
                existing = deferred_archives.get(deferred_key)
                if existing:
                    merged_paths = sorted(set(existing["paths"]) | set(deferred_paths))
                    merged_sources = tuple(sorted(set(existing["source_names"]) | set(source_names)))
                    existing["paths"] = merged_paths
                    existing["source_names"] = merged_sources
                else:
                    deferred_archives[deferred_key] = {
                        "idx": idx,
                        "paths": sorted(deferred_paths),
                        "source_names": tuple(source_names),
                        "fallback_root": fallback_root,
                    }
                dashboard.refresh(
                    force=True,
                    text_line=f"[extract] {idx}/{total_units}: ditunda, menunggu part lengkap ({archive_key})",
                )
                return False

            # Final fallback: bersihkan salinan kerja sementara (sumber di Drive tetap aman)
            shutil.rmtree(job_dir, ignore_errors=True)
            ancestor = parent_folder
            while ancestor:
                ancestor_path = os.path.join(work_dir, *ancestor.split("/"))
                if os.path.isdir(ancestor_path):
                    try:
                        if not os.listdir(ancestor_path):
                            os.rmdir(ancestor_path)
                        else:
                            break
                    except OSError:
                        break
                ancestor = _source_parent_folder(ancestor)
            with dashboard._lock:
                dashboard.extract_done += 1
                dashboard.live_extract_bytes = 0
            label = (
                f"[extract] retry {archive_key}: gagal / part belum lengkap (dilewati)"
                if is_retry
                else f"[extract] {idx}/{total_units}: dilewati"
            )
            dashboard.refresh(force=is_retry, text_line=label)
            return False

        try:
            while True:
                item = extract_queue.get()
                if item is None:
                    break
                idx, kind, ready_paths, source_names = item
                parent_folder = (
                    _source_parent_folder(source_names[0]) if source_names else None
                )
                try:
                    if kind == "archive":
                        _, archive_key = _archive_group_key(
                            os.path.basename(ready_paths[0])
                            if ready_paths
                            else os.path.basename(source_names[0])
                        )
                        deferred_key = (parent_folder, archive_key)
                        combined_paths = list(ready_paths)
                        combined_sources = tuple(source_names)
                        if deferred_key in deferred_archives:
                            prev = deferred_archives.pop(deferred_key)
                            combined_paths = sorted(set(prev["paths"]) | set(combined_paths))
                            combined_sources = tuple(
                                sorted(set(prev["source_names"]) | set(combined_sources))
                            )
                            source_fingerprints[_source_unit_key(combined_sources)] = (
                                _source_fingerprint(source_dir, combined_sources)
                            )
                        _attempt_archive_extract(
                            idx,
                            combined_paths,
                            combined_sources,
                            parent_folder,
                            archive_key,
                            allow_defer=True,
                            is_retry=False,
                        )
                    elif kind == "dir":
                        dir_path = ready_paths[0]
                        _extract_nested_archives_recursively(dir_path)
                        with dashboard._lock:
                            dashboard.extract_done += 1
                            dashboard.live_extract_bytes = 0
                        dashboard.refresh()
                        _mark_ready_local_unit(
                            _source_unit_key(source_names),
                            source_fingerprints.get(_source_unit_key(source_names)),
                            "dir",
                            dir_path,
                        )
                        _enqueue_convert("dir", dir_path, source_names=source_names)
                    else:
                        with dashboard._lock:
                            dashboard.extract_done += 1
                            dashboard.live_extract_bytes = 0
                        dashboard.refresh()
                        for p in ready_paths:
                            file_source_names = (
                                source_names
                                if len(ready_paths) == 1 and source_names
                                else (os.path.basename(p),)
                            )
                            _enqueue_convert("file", p, source_names=file_source_names)
                except Exception as error:
                    extract_errors.append(error)

            # Retry arsip berpart yang tertunda setelah semua proses copy selesai
            for (parent_folder, archive_key), info in list(deferred_archives.items()):
                try:
                    fallback_root = info["fallback_root"]
                    os.makedirs(fallback_root, exist_ok=True)
                    src_scan_dir = (
                        os.path.join(source_dir, *parent_folder.split("/"))
                        if parent_folder
                        else source_dir
                    )
                    combined_sources = set(info["source_names"])
                    combined_paths = {p for p in info["paths"] if os.path.isfile(p)}
                    for sibling in _find_sibling_archive_parts(src_scan_dir, archive_key):
                        rel_name = f"{parent_folder}/{sibling}" if parent_folder else sibling
                        local_dst = os.path.join(fallback_root, sibling)
                        if not os.path.isfile(local_dst):
                            src_file = os.path.join(src_scan_dir, sibling)
                            if os.path.isfile(src_file):
                                shutil.copy2(src_file, local_dst)
                                copied_extra = _entry_size_bytes(local_dst)
                                with dashboard._lock:
                                    dashboard.copy_bytes += copied_extra
                        if os.path.isfile(local_dst):
                            combined_paths.add(local_dst)
                            combined_sources.add(rel_name)

                    sorted_sources = tuple(sorted(combined_sources))
                    source_fingerprints[_source_unit_key(sorted_sources)] = _source_fingerprint(
                        source_dir, sorted_sources
                    )
                    _attempt_archive_extract(
                        info["idx"],
                        sorted(combined_paths),
                        sorted_sources,
                        parent_folder,
                        archive_key,
                        allow_defer=False,
                        is_retry=True,
                    )
                except Exception as error:
                    extract_errors.append(error)
        finally:
            shutil.rmtree(extracting_dir, ignore_errors=True)
            convert_queue.put(None)

    def _backup_worker():
        while True:
            item = backup_queue.get()
            if item is None:
                break
            upload_path = item.upload_path
            job_dir = item.job_dir
            folder_name = item.folder_name
            src_names = tuple(item.source_unit.names)
            source_fingerprint = item.source_unit.fingerprint
            unit_key = item.source_unit.key
            destination = item.destination
            upload_bytes = _folder_total_bytes(upload_path)
            with dashboard._lock:
                dashboard.upload_active += 1
            dashboard.refresh(
                force=True,
                text_line=(
                    f"[upload] {destination}: mulai grouping, 7z & upload "
                    f"({_format_size(upload_bytes)})"
                ),
            )
            try:
                group_names = group_items_by_size(upload_path, max_bytes=max_bytes)
                dest_dir = os.path.join(backup_root, *destination.split("/"))
                before_parts = _archive_inventory(dest_dir, backup_root)
                if group_names:
                    compressed = compress_groups_with_7z(
                        upload_path,
                        group_names=group_names,
                        quiet=quiet,
                        password=password,
                    )
                    archive_parts = (
                        _move_archive_batch_to_drive(
                            upload_path, backup_root, destination, before_parts
                        )
                        if compressed
                        else []
                    )
                    folder_ok = compressed and bool(archive_parts)
                else:
                    archive_parts = []
                    folder_ok = bool(
                        item.complete_children
                        or item.completed_source_units
                        or item.unit_complete
                    )
                if item.unit_complete and backup_failed[0]:
                    folder_ok = False

                if folder_ok and item.completed_source_units:
                    with handoff_lock:
                        for child_unit in item.completed_source_units.values():
                            c_key = child_unit.key
                            c_names = tuple(child_unit.names)
                            c_fp = source_fingerprints.get(c_key, child_unit.fingerprint)
                            c_record = handoff_state["sources"].setdefault(
                                c_key,
                                {
                                    "source_names": list(c_names),
                                    "fingerprint": c_fp,
                                    "status": "uploaded",
                                    "destination": destination,
                                    "archive_parts": [],
                                    "files": {},
                                },
                            )
                            c_record["source_names"] = list(c_names)
                            c_record["fingerprint"] = c_fp
                            c_record["status"] = "uploaded"
                            c_record["destination"] = destination
                            known_parts = {
                                part.get("path")
                                for part in c_record.get("archive_parts", [])
                                if isinstance(part, dict)
                            }
                            for part in archive_parts:
                                if part["path"] not in known_parts:
                                    c_record["archive_parts"].append(part)
                                    known_parts.add(part["path"])
                            if c_record["archive_parts"] and not _verified_archive_parts(
                                c_record["archive_parts"], backup_root
                            ):
                                folder_ok = False
                        if folder_ok:
                            try:
                                save_handoff(handoff_path, password, handoff_state)
                                if cleanup_source and not copy_errors:
                                    for child_unit in item.completed_source_units.values():
                                        c_fp = source_fingerprints.get(
                                            child_unit.key, child_unit.fingerprint
                                        )
                                        if c_fp:
                                            _cleanup_source_names(child_unit.names, c_fp)
                            except HandoffError as error:
                                backup_errors.append(error)
                                folder_ok = False
                elif folder_ok and src_names and (
                    archive_parts
                    or item.complete_children
                    or item.unit_complete
                ):
                    target_unit = item.partial_source_unit or item.source_unit
                    t_key = target_unit.key
                    t_names = tuple(target_unit.names)
                    t_fp = target_unit.fingerprint
                    with handoff_lock:
                        record = handoff_state["sources"].setdefault(
                            t_key,
                            {
                                "source_names": list(t_names),
                                "fingerprint": t_fp,
                                "status": "partial",
                                "destination": destination,
                                "archive_parts": [],
                                "files": {},
                            },
                        )
                        record["source_names"] = list(t_names)
                        record["status"] = (
                            "uploaded" if item.unit_complete else "partial"
                        )
                        record["destination"] = destination
                        child_destinations = set(
                            record.get(
                                "child_destinations",
                                record.get("large_children", []),
                            )
                        )
                        destination_parts = destination.split("/")
                        if (
                            len(destination_parts) == 2
                            and destination_parts[0] == folder_name
                            and item.files
                        ):
                            child_destinations.add(destination_parts[1])
                        record["child_destinations"] = sorted(
                            child_destinations, key=str.casefold
                        )
                        record["fingerprint"] = source_fingerprints.get(
                            t_key, t_fp
                        )
                        if not isinstance(record.get("files"), dict):
                            record["files"] = {}
                        known_parts = {
                            part.get("path")
                            for part in record.get("archive_parts", [])
                            if isinstance(part, dict)
                        }
                        for part in archive_parts:
                            if part["path"] not in known_parts:
                                record["archive_parts"].append(part)
                                known_parts.add(part["path"])
                        for file_record in item.files:
                            record["files"][file_record.source_path] = {
                                "status": file_record.status,
                                "resume_skip": file_record.resume_skip,
                                "archive_parts": archive_parts,
                            }
                        try:
                            save_handoff(handoff_path, password, handoff_state)
                        except HandoffError as error:
                            backup_errors.append(error)
                            folder_ok = False

                        if folder_ok and cleanup_source and len(t_names) == 1:
                            source_unit_path = os.path.join(source_dir, *t_names[0].split("/"))
                            if os.path.isdir(source_unit_path):
                                for child in item.complete_children:
                                    child_paths = item.completed_child_paths.get(child, [])
                                    if not child_paths or any(
                                        child_path not in record["files"]
                                        or not _verified_archive_parts(
                                            record["files"][child_path].get("archive_parts"),
                                            backup_root,
                                        )
                                        for child_path in child_paths
                                    ):
                                        continue
                                    child_path = os.path.join(source_unit_path, child)
                                    if os.path.isdir(child_path):
                                        shutil.rmtree(child_path)
                                current_fingerprint = _source_fingerprint(
                                    source_dir, t_names
                                )
                                if current_fingerprint:
                                    record["fingerprint"] = current_fingerprint
                                    source_fingerprints[t_key] = current_fingerprint
                                    try:
                                        save_handoff(handoff_path, password, handoff_state)
                                    except HandoffError as error:
                                        backup_errors.append(error)
                                        folder_ok = False

                        if folder_ok and item.unit_complete:
                            current_fingerprint = source_fingerprints.get(
                                t_key, t_fp
                            )
                            record["fingerprint"] = current_fingerprint
                            record["status"] = "uploaded"
                            if record["archive_parts"] and not _verified_archive_parts(
                                record["archive_parts"], backup_root
                            ):
                                folder_ok = False
                            try:
                                if folder_ok:
                                    save_handoff(handoff_path, password, handoff_state)
                                    if cleanup_source and not copy_errors and current_fingerprint:
                                        _cleanup_source_names(t_names, current_fingerprint)
                            except HandoffError as error:
                                backup_errors.append(error)
                                folder_ok = False

                if folder_ok:
                    with dashboard._lock:
                        if group_names:
                            dashboard.groups_created += len(group_names)
                            dashboard.upload_done += len(group_names)
                            dashboard.upload_parts += len(archive_parts)
                    dashboard.refresh(
                        force=True,
                        text_line=(
                            f"[upload] {destination}: selesai "
                            f"({len(group_names)} grup, {len(archive_parts)} arsip)"
                            if group_names
                            else f"[upload] {destination}: selesai"
                        ),
                    )
                else:
                    backup_failed[0] = True
                    dashboard.refresh(
                        force=True,
                        text_line=f"[upload] {destination}: gagal",
                    )
            except Exception as error:
                backup_failed[0] = True
                backup_errors.append(error)
            finally:
                shutil.rmtree(job_dir, ignore_errors=True)
                with dashboard._lock:
                    dashboard.upload_active = max(0, dashboard.upload_active - 1)
                dashboard.refresh(force=True)

    copy_thread = threading.Thread(target=_copy_worker, daemon=True)
    extract_thread = threading.Thread(target=_extract_worker, daemon=True)
    backup_thread = threading.Thread(target=_backup_worker, daemon=True) if backup else None
    copy_thread.start()
    extract_thread.start()
    if backup_thread is not None:
        backup_thread.start()

    grand_before = 0
    grand_after = 0
    active_sub_state = None
    single_image_extensions = None

    def _format_active_detail(state):
        if not state:
            return ""
        total_dirs = state["total_dirs"]
        cur_key = state["current_dir_key"]
        cur_idx = state["dir_index"].get(cur_key, 0) if cur_key else 0
        sub_before = state["sub_before_bytes"]
        cp = active_checkpoint[0]
        moved_total = (
            max(0, cp.moved_total_bytes - state.get("sub_moved_before", 0))
            if (cp is not None and not cp.single_file)
            else 0
        )
        sub_after = _folder_total_bytes(state["target_path"]) + moved_total
        sub_pct = ((sub_before - sub_after) / sub_before * 100) if sub_before > 0 else 0.0
        lines = [
            state["folder_name"],
            f"folder: {cur_idx}/{total_dirs}",
            f"files_total: {state['sub_done']}/{state['sub_total_files']}",
            f"size_total: {_format_size(sub_before)} -> {_format_size(sub_after)} (hemat {sub_pct:.1f}%)",
        ]
        if cur_key and cur_key in state["dir_totals"]:
            dir_done = state["dir_done"].get(cur_key, 0)
            dir_total = state["dir_totals"][cur_key]
            dir_before = state["dir_before_bytes"].get(cur_key, 0)
            moved_dir = cp.moved_dir_bytes.get(cur_key, 0) if (cp is not None and not cp.single_file) else 0
            dir_after = _dir_direct_bytes(state["dir_paths"][cur_key]) + moved_dir
            dir_pct = ((dir_before - dir_after) / dir_before * 100) if dir_before > 0 else 0.0
            lines.extend([
                f"folder {cur_idx}/{total_dirs}",
                f"files: {dir_done}/{dir_total}",
                f"size: {_format_size(dir_before)} -> {_format_size(dir_after)} (hemat {dir_pct:.1f}%)",
            ])
        return "\n".join(lines)

    logged_file_ops = {}

    def _on_progress(event):
        if event.stage not in ("video", "image"):
            return
        event_dir_key = os.path.normcase(os.path.dirname(os.path.abspath(event.path)))
        default_op = "Gambar" if event.stage == "image" else "Convert"
        if event.status == "started":
            detail = ""
            if active_sub_state is not None and event_dir_key in active_sub_state["dir_totals"]:
                active_sub_state["current_dir_key"] = event_dir_key
                detail = _format_active_detail(active_sub_state)
            with dashboard._lock:
                dashboard.active_files[event.path] = 0.0
                dashboard.active_operations[event.path] = event.operation or default_op
                if detail:
                    dashboard.active_folder_detail = detail
            dashboard.refresh()
            return
        if event.status == "progress":
            log_line = None
            with dashboard._lock:
                if event.percent is not None:
                    dashboard.active_files[event.path] = float(event.percent)
                elif event.path not in dashboard.active_files:
                    dashboard.active_files[event.path] = 0.0
                if event.operation:
                    dashboard.active_operations[event.path] = event.operation
                    op_key = event.operation.split(" ", 1)[0] if event.operation.startswith("Convert ") else event.operation
                    if logged_file_ops.get(event.path) != op_key:
                        logged_file_ops[event.path] = op_key
                        log_line = f"[{op_key}] {os.path.basename(event.path)}"
            dashboard.refresh(force=bool(log_line), text_line=log_line)
            return
        if event.status not in TERMINAL_STATUSES:
            return

        with dashboard._lock:
            prev_op = dashboard.active_operations.get(event.path)
        final_op_preview = event.operation or prev_op or ""
        is_upscale_completed = (
            event.status == "completed"
            and final_op_preview.lower().startswith("upscale")
        )

        checkpoint = active_checkpoint[0]
        if backup and checkpoint is not None:
            try:
                event_path = os.path.abspath(event.path)
                target_root = os.path.abspath(checkpoint.target_path)
                if os.path.commonpath((target_root, event_path)) != target_root:
                    raise ValueError("Hasil konversi berada di luar folder sumber.")
                relative_source = os.path.relpath(
                    event_path, checkpoint.target_path
                ).replace(os.sep, "/")
                payload_path = event_path
                prefer_recode = event.status == "completed" or (
                    event.status == "skipped" and checkpoint.single_file
                )
                if prefer_recode:
                    stem, extension = os.path.splitext(event_path)
                    if event.stage == "video":
                        candidate = f"{stem}_recode.mp4"
                    else:
                        candidate = f"{stem}_recode{extension}"
                    if os.path.isfile(candidate):
                        payload_path = candidate
                if not os.path.isfile(payload_path) and event.status == "failed":
                    payload_path = ""

                first_dir = relative_source.split("/", 1)[0]
                child = first_dir if "/" in relative_source else None
                defer_folder_image = event.stage == "image" and not checkpoint.single_file
                defer_upscale_grouping = is_upscale_completed and not checkpoint.single_file
                with checkpoint.lock:
                    if checkpoint.single_file:
                        checkpoint.terminal_paths.add(relative_source)
                    if defer_folder_image:
                        checkpoint.all_source_paths.add(relative_source)
                    elif payload_path:
                        _store_checkpoint_payload(
                            checkpoint,
                            payload_path,
                            event.status,
                            resume_skip=True,
                            source_rel=relative_source,
                            defer_grouping=defer_upscale_grouping,
                        )
                    if child:
                        checkpoint.child_done[child] = (
                            checkpoint.child_done.get(child, 0) + 1
                        )
                        expected = checkpoint.child_expected.get(child, 0)
                        if (
                            not defer_folder_image
                            and expected
                            and checkpoint.child_done[child] >= expected
                        ):
                            _finalize_checkpoint_child(checkpoint, child)
            except Exception as error:
                backup_failed[0] = True
                backup_errors.append(error)

        detail = ""
        if active_sub_state is not None:
            active_sub_state["sub_done"] += 1
            if event_dir_key in active_sub_state["dir_totals"]:
                active_sub_state["current_dir_key"] = event_dir_key
                active_sub_state["dir_done"][event_dir_key] = (
                    active_sub_state["dir_done"].get(event_dir_key, 0) + 1
                )
            detail = _format_active_detail(active_sub_state)
        with dashboard._lock:
            dashboard.active_files.pop(event.path, None)
            prev_op = dashboard.active_operations.pop(event.path, None)
            logged_file_ops.pop(event.path, None)
            final_op = event.operation or prev_op or ""
            if event.status == "completed" and final_op.lower().startswith("upscale"):
                dashboard.upscaled += 1
            counter_name = TERMINAL_STATUS_COUNTERS.get(event.status)
            if counter_name:
                setattr(
                    dashboard,
                    counter_name,
                    getattr(dashboard, counter_name) + 1,
                )
            if detail:
                dashboard.active_folder_detail = detail
            processed = dashboard.done + dashboard.skipped + dashboard.failed
            total_files = dashboard.files_discovered
            skipped = dashboard.skipped
            done = dashboard.done
        dashboard.refresh(
            force=bool(detail),
            text_line=detail or f"proses {processed}/{total_files} skipped:{skipped} done:{done}",
        )

    parent_checkpoints = {}
    parent_unit_counts = {}
    for _, names in units:
        parent_name = _source_parent_folder(names[0]) if names else None
        if parent_name and _source_unit_key(names) not in saved_units:
            parent_unit_counts[parent_name] = parent_unit_counts.get(parent_name, 0) + 1

    def _get_or_create_parent_checkpoint(parent_name, unit):
        cp = parent_checkpoints.get(parent_name)
        if cp is None:
            cp = ConversionCheckpoint(
                source_unit=unit,
                target_path=os.path.join(work_dir, *parent_name.split("/")),
                folder_name=parent_name,
            )
            parent_checkpoints[parent_name] = cp
        return cp

    def _remove_empty_parent_work_dir(parent_name):
        parent_work_path = os.path.join(work_dir, *parent_name.split("/"))
        if os.path.isdir(parent_work_path):
            for current_root, _, _ in os.walk(parent_work_path, topdown=False):
                try:
                    if not os.listdir(current_root):
                        os.rmdir(current_root)
                except OSError:
                    pass
        ancestor = _source_parent_folder(parent_name)
        while ancestor:
            ancestor_path = os.path.join(work_dir, *ancestor.split("/"))
            if os.path.isdir(ancestor_path):
                try:
                    if not os.listdir(ancestor_path):
                        os.rmdir(ancestor_path)
                    else:
                        break
                except OSError:
                    break
            ancestor = _source_parent_folder(ancestor)

    def _flush_remaining_parent_checkpoints():
        for parent_name in list(parent_checkpoints):
            cp = parent_checkpoints.pop(parent_name)
            with cp.lock:
                _flush_parent_checkpoint(cp, unit_complete=False, include_deferred=True)
            _remove_empty_parent_work_dir(parent_name)

    try:
        while True:
            task = convert_queue.get()
            if task is None:
                break
            kind, target_path, source_names, source_fingerprint = task
            source_unit = SourceUnit(
                key=_source_unit_key(source_names),
                names=source_names,
                fingerprint=source_fingerprint,
            )
            parent_folder = (
                _source_parent_folder(source_names[0]) if source_names else None
            )
            if kind == "dir":
                folder_name = os.path.basename(target_path)
                _, _, directory_files = discover_media(target_path)
                media_dirs = [
                    d for d, files in directory_files.items()
                    if files["videos"] or files["images"]
                ] or list(directory_files.keys())
                dir_index = {}
                dir_totals = {}
                dir_before_bytes = {}
                dir_paths = {}
                for idx, d in enumerate(media_dirs, start=1):
                    key = os.path.normcase(os.path.abspath(d))
                    files = directory_files[d]
                    dir_index[key] = idx
                    dir_totals[key] = len(files["videos"]) + len(files["images"])
                    dir_before_bytes[key] = _dir_direct_bytes(d)
                    dir_paths[key] = d

                if parent_folder:
                    checkpoint = _get_or_create_parent_checkpoint(parent_folder, source_unit)
                    with checkpoint.lock:
                        child_state = checkpoint.children.setdefault(
                            folder_name, _new_checkpoint_child_state()
                        )
                        checkpoint.child_expected[folder_name] = sum(dir_totals.values())
                        checkpoint.child_source_units[folder_name] = source_unit
                        prior_record = saved_records.get(source_unit.key, {})
                        if folder_name in prior_record.get(
                            "child_destinations", prior_record.get("large_children", [])
                        ):
                            child_state["uses_child_destination"] = True
                else:
                    child_expected = {}
                    for directory_key, total in dir_totals.items():
                        directory_path = dir_paths[directory_key]
                        relative_dir = os.path.relpath(directory_path, target_path)
                        if relative_dir != ".":
                            child = relative_dir.split(os.sep, 1)[0]
                            child_expected[child] = child_expected.get(child, 0) + total
                    checkpoint = ConversionCheckpoint(
                        source_unit=source_unit,
                        target_path=target_path,
                        folder_name=folder_name,
                        children={
                            name: _new_checkpoint_child_state()
                            for name in os.listdir(target_path)
                            if os.path.isdir(os.path.join(target_path, name))
                            and not name.startswith(".")
                        },
                        child_expected=child_expected,
                    )
                    prior_record = saved_records.get(checkpoint.source_unit.key, {})
                    for child in prior_record.get(
                        "child_destinations", prior_record.get("large_children", [])
                    ):
                        if child in checkpoint.children:
                            checkpoint.children[child][
                                "uses_child_destination"
                            ] = True
                active_checkpoint[0] = checkpoint
                moved_before = checkpoint.moved_total_bytes if backup else 0

                sub_folders = max(0, len(directory_files) - 1)
                total_files = sum(dir_totals.values())
                item_before = _folder_total_bytes(target_path)
                grand_before += item_before
                active_convert_dir[0] = target_path
                display_name = f"{parent_folder}/{folder_name}" if parent_folder else folder_name
                active_sub_state = {
                    "folder_name": display_name,
                    "target_path": target_path,
                    "total_dirs": len(media_dirs),
                    "dir_index": dir_index,
                    "dir_totals": dir_totals,
                    "dir_before_bytes": dir_before_bytes,
                    "dir_paths": dir_paths,
                    "dir_done": {},
                    "sub_total_files": total_files,
                    "sub_done": 0,
                    "sub_before_bytes": item_before,
                    "sub_moved_before": moved_before,
                    "current_dir_key": (
                        os.path.normcase(os.path.abspath(media_dirs[0]))
                        if media_dirs
                        else None
                    ),
                }
                folder_info = (
                    f"{display_name} ({sub_folders} folder, {total_files} file, {_format_size(item_before)})"
                )
                detail = _format_active_detail(active_sub_state)
                with dashboard._lock:
                    dashboard.before_bytes = grand_before
                    dashboard.live_convert_bytes = item_before
                    dashboard.active_folder_info = folder_info
                    dashboard.active_folder_detail = detail
                dashboard.refresh(
                    force=True,
                    text_line=f"[convert] {folder_info}: mulai",
                )
                unit_conversion_incomplete = [False]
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
                        except KeyboardInterrupt:
                            _mark_interrupted()
                        except Exception as error:
                            unit_conversion_incomplete[0] = True
                            conversion_incomplete[0] = True
                            print(f"Error video: {error}", file=sys.__stdout__, flush=True)
                        if not interrupted[0]:
                            try:
                                image_compressor(target_path, progress_callback=_on_progress)
                            except KeyboardInterrupt:
                                _mark_interrupted()
                            except Exception as error:
                                unit_conversion_incomplete[0] = True
                                conversion_incomplete[0] = True
                                print(f"Error gambar: {error}", file=sys.__stdout__, flush=True)
                if backup:
                    child_ok = not interrupted[0] and not unit_conversion_incomplete[0]
                    if parent_folder:
                        with checkpoint.lock:
                            _finalize_checkpoint_child(
                                checkpoint,
                                folder_name,
                                mark_complete=child_ok,
                                resume_skip=child_ok,
                            )
                            if os.path.isdir(target_path):
                                for current_root, directories, files in os.walk(
                                    target_path, topdown=False
                                ):
                                    if not files and not directories:
                                        try:
                                            os.rmdir(current_root)
                                        except OSError:
                                            pass
                        parent_unit_counts[parent_folder] = (
                            parent_unit_counts.get(parent_folder, 1) - 1
                        )
                        if parent_unit_counts[parent_folder] <= 0:
                            with checkpoint.lock:
                                _flush_parent_checkpoint(
                                    checkpoint, unit_complete=False, include_deferred=True
                                )
                            parent_checkpoints.pop(parent_folder, None)
                            _remove_empty_parent_work_dir(parent_folder)
                    else:
                        with checkpoint.lock:
                            _flush_checkpoint(checkpoint, unit_complete=child_ok)
                moved_after = (checkpoint.moved_total_bytes - moved_before) if backup else 0
                active_checkpoint[0] = None
                active_convert_dir[0] = None
                active_sub_state = None
                item_after = _folder_total_bytes(target_path) + moved_after
                grand_after += item_after
                with dashboard._lock:
                    dashboard.folders_done += 1
                    dashboard.live_convert_bytes = 0
                    dashboard.after_bytes = grand_after
                    dashboard.active_folder_info = ""
                    dashboard.active_folder_detail = ""
                dashboard.refresh(
                    force=True,
                    text_line=f"[convert] {display_name}: selesai ({_format_size(item_before)} -> {_format_size(item_after)})",
                )
            else:
                item_before = _entry_size_bytes(target_path)
                grand_before += item_before
                with dashboard._lock:
                    dashboard.before_bytes = grand_before
                dashboard.refresh(force=True)
                lower = target_path.lower()
                relative_source = os.path.basename(target_path)
                single_checkpoint = None
                unit_conversion_incomplete = False
                if backup:
                    if parent_folder:
                        single_checkpoint = _get_or_create_parent_checkpoint(
                            parent_folder, source_unit
                        )
                    else:
                        single_checkpoint = ConversionCheckpoint(
                            source_unit=source_unit,
                            target_path=work_dir,
                            folder_name="",
                            single_file=True,
                        )
                    active_checkpoint[0] = single_checkpoint
                moved_before = (
                    single_checkpoint.moved_total_bytes
                    if (backup and single_checkpoint is not None)
                    else 0
                )

                try:
                    if lower.endswith(convert.VIDEO_EXT):
                        if "recode" in os.path.basename(lower):
                            if single_checkpoint:
                                with single_checkpoint.lock:
                                    single_checkpoint.terminal_paths.add(relative_source)
                                    _store_checkpoint_payload(
                                        single_checkpoint,
                                        target_path,
                                        "preserved",
                                        resume_skip=True,
                                        source_rel=relative_source,
                                    )
                        else:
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
                    else:
                        if single_image_extensions is None:
                            mogrify_command = img_compress.find_mogrify_command()
                            single_image_extensions = (
                                img_compress.get_supported_image_extensions(mogrify_command)
                                if mogrify_command
                                else set()
                            )
                        else:
                            mogrify_command = img_compress.find_mogrify_command()
                        extension = os.path.splitext(lower)[1]
                        if extension in single_image_extensions:
                            identify_command = img_compress.find_identify_command()
                            with open(os.devnull, "w", encoding="utf-8") as devnull:
                                ctx_out = redirect_stdout(devnull) if quiet else redirect_stdout(sys.stdout)
                                ctx_err = redirect_stderr(devnull) if quiet else redirect_stderr(sys.stderr)
                                with ctx_out, ctx_err:
                                    img_compress.process_image(
                                        target_path,
                                        mogrify_command,
                                        identify_command,
                                        progress_callback=_on_progress,
                                    )
                        elif single_checkpoint:
                            with single_checkpoint.lock:
                                single_checkpoint.terminal_paths.add(relative_source)
                                _store_checkpoint_payload(
                                    single_checkpoint,
                                    target_path,
                                    "preserved",
                                    resume_skip=True,
                                    source_rel=relative_source,
                                )
                except KeyboardInterrupt:
                    _mark_interrupted()
                except Exception as error:
                    unit_conversion_incomplete = True
                    conversion_incomplete[0] = True
                    print(f"Error file: {error}", file=sys.__stdout__, flush=True)

                if backup:
                    with single_checkpoint.lock:
                        terminal = relative_source in single_checkpoint.terminal_paths
                        if not terminal and os.path.isfile(target_path):
                            _store_checkpoint_payload(
                                single_checkpoint,
                                target_path,
                                "preserved",
                                resume_skip=False,
                                source_rel=relative_source,
                            )
                        if not terminal and not unit_conversion_incomplete:
                            conversion_incomplete[0] = True
                        file_ok = (
                            terminal
                            and not interrupted[0]
                            and not unit_conversion_incomplete
                        )
                        if parent_folder:
                            if file_ok:
                                is_deferred = any(
                                    entry["source_path"] == relative_source
                                    for entry in single_checkpoint.parent_deferred_upscale
                                )
                                if is_deferred:
                                    single_checkpoint.parent_deferred_source_units[
                                        relative_source
                                    ] = source_unit
                                else:
                                    single_checkpoint.parent_source_units[
                                        relative_source
                                    ] = source_unit
                            parent_unit_counts[parent_folder] = (
                                parent_unit_counts.get(parent_folder, 1) - 1
                            )
                            is_last_parent_unit = parent_unit_counts[parent_folder] <= 0
                            if (
                                single_checkpoint.parent_bytes >= max_bytes
                                or is_last_parent_unit
                            ):
                                _flush_parent_checkpoint(
                                    single_checkpoint,
                                    unit_complete=False,
                                    include_deferred=is_last_parent_unit,
                                )
                                if is_last_parent_unit:
                                    parent_checkpoints.pop(parent_folder, None)
                                    _remove_empty_parent_work_dir(parent_folder)
                        else:
                            _flush_checkpoint(single_checkpoint, unit_complete=file_ok)
                    active_checkpoint[0] = None

                grand_after += _entry_size_bytes(target_path) + (
                    (single_checkpoint.moved_total_bytes - moved_before)
                    if (backup and single_checkpoint is not None)
                    else 0
                )
                with dashboard._lock:
                    dashboard.after_bytes = grand_after
                dashboard.refresh(force=True)

        if backup:
            _flush_remaining_parent_checkpoints()
        copy_thread.join()
        extract_thread.join()
        if backup_thread is not None:
            with dashboard._lock:
                dashboard.phase = "Grouping, 7z & Backup Drive"
            dashboard.refresh(force=True)
            backup_queue.put(None)
            backup_thread.join()
    except KeyboardInterrupt:
        _mark_interrupted()
        checkpoint = active_checkpoint[0]
        if backup and checkpoint is not None:
            with checkpoint.lock:
                _flush_checkpoint(checkpoint, unit_complete=False)
            active_checkpoint[0] = None
        if backup:
            _flush_remaining_parent_checkpoints()
        copy_thread.join()
        extract_thread.join()
        if backup_thread is not None:
            backup_queue.put(None)
            backup_thread.join()
    finally:
        stop_ticker.set()
        if ticker_thread.is_alive():
            ticker_thread.join(timeout=2.0)

    if copy_errors:
        print(f"Peringatan error copy: {copy_errors[0]}", flush=True)
    if extract_errors:
        print(f"Peringatan error extract: {extract_errors[0]}", flush=True)
    if backup_errors:
        print(f"Peringatan error upload: {backup_errors[0]}", flush=True)

    ok = (
        not backup_failed[0]
        and not interrupted[0]
        and not conversion_incomplete[0]
    )
    if backup:
        shutil.rmtree(uploading_dir, ignore_errors=True)
        loose_targets = []
        if ok:
            ok, loose_targets = _backup_loose_files(
                work_dir,
                backup_root=backup_root,
                max_bytes=max_bytes,
                quiet=quiet,
                password=password,
            )
            if ok and loose_targets:
                loose_archives = [
                    target
                    for target in loose_targets
                    if os.path.isfile(target) and _is_7z_archive(os.path.basename(target))
                ]
                if loose_archives:
                    with dashboard._lock:
                        dashboard.groups_created += 1
                        dashboard.upload_done += 1
                        dashboard.upload_parts += len(loose_archives)

        if ok and cleanup_source and not copy_errors:
            has_loose_archives = any(
                os.path.isfile(target) and ".7z" in os.path.basename(target).lower()
                for target in loose_targets
            )
            if has_loose_archives:
                remaining_files = [
                    item
                    for item in os.listdir(source_dir)
                    if not os.path.isdir(os.path.join(source_dir, item))
                ]
                _cleanup_source_names(remaining_files)
            if cleaned_source_names:
                print("Isi folder sumber telah dibersihkan setelah backup terverifikasi.", flush=True)

    if grand_before > 0:
        saved_pct = (grand_before - grand_after) / grand_before * 100
        dashboard.refresh(
            force=True,
            text_line=(
                f"Total penghematan: {_format_size(grand_before)} -> "
                f"{_format_size(grand_after)} (hemat {saved_pct:.1f}%)"
            ),
        )

    final_summary = dashboard.render_final_summary(grand_before, grand_after)
    with dashboard._lock:
        dashboard.phase = "Selesai" if ok else "Selesai dengan catatan"
    dashboard.refresh(force=True, text_line=final_summary)
    if dashboard.is_html:
        print(final_summary, flush=True)

    if shutdown and not interrupted[0] and not conversion_incomplete[0]:
        shutdown_colab_runtime()
    return ok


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
    if "--upscale" in sys.argv:
        os.environ["HASILCONVERT_UPSCALE"] = "1"
    elif "--no-upscale" in sys.argv:
        os.environ["HASILCONVERT_UPSCALE"] = "0"
    for arg_idx, arg in enumerate(sys.argv[1:], start=1):
        if arg == "--upscale-model" and arg_idx + 1 < len(sys.argv):
            os.environ["HASILCONVERT_UPSCALE_MODEL"] = sys.argv[arg_idx + 1].strip()
        elif arg.startswith("--upscale-model="):
            os.environ["HASILCONVERT_UPSCALE_MODEL"] = arg.split("=", 1)[1].strip()

    if "--backup" in sys.argv:
        backup = True
    elif "--no-backup" in sys.argv:
        backup = False
    else:
        backup = is_colab()
    shutdown = "--shutdown" in sys.argv

    if "--pipeline" in sys.argv:
        idx = sys.argv.index("--pipeline")
        positional = []
        skip_next = False
        for arg in sys.argv[idx + 1:]:
            if skip_next:
                skip_next = False
                continue
            if arg == "--upscale-model":
                skip_next = True
                continue
            if not arg.startswith("-"):
                positional.append(arg)
        source_dir = positional[0] if len(positional) >= 1 else "/content/drive/MyDrive/backup/colab_belum"
        work_dir = positional[1] if len(positional) >= 2 else "/content/colab_belum"
        password = _read_path_password(work_dir, extra_dirs=(source_dir,))
        if backup and not password:
            password = getpass("Masukkan password untuk arsip dan catatan handoff: ").strip()
        run_colab_pipeline(
            source_dir,
            work_dir,
            backup=backup,
            cleanup_source=("--keep-source" not in sys.argv),
            shutdown=shutdown,
            password=password,
        )
        return

    plain = is_colab() or "--plain" in sys.argv
    password = _read_path_password(_SCRIPT_DIR)
    if backup and not password:
        password = getpass("Masukkan password untuk arsip: ").strip()
    if plain:
        try:
            process_file("list.txt", plain=True, backup=backup, password=password)
        except Exception as error:
            print(f"Error: {error}")
        if shutdown:
            shutdown_colab_runtime()
        return

    console = Console()
    try:
        process_file("list.txt", console=console, plain=False, backup=backup, password=password)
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
