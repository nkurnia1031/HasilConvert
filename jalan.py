import os
from collections import deque

from rich.console import Console, Group
from rich.live import Live
from rich.markup import escape
from rich.panel import Panel
from rich.progress import BarColumn, Column, Progress, SpinnerColumn, TextColumn

import convert
import img_compress


class FolderProgress:
    def __init__(self, console, folder, folder_index, folder_total, media_files):
        self.console = console
        self.folder = folder
        self.folder_index = folder_index
        self.folder_total = folder_total
        self.media_files = media_files
        self.file_indexes = {
            self._path_key(path): index
            for index, path in enumerate(media_files, start=1)
        }
        self.completed_files = set()
        self.completed_count = 0
        self.recent_events = deque(maxlen=5)

        self.file_progress = Progress(
            TextColumn(
                "{task.description}",
                table_column=Column(ratio=1, max_width=64, overflow="ellipsis"),
            ),
            BarColumn(),
            TextColumn("{task.fields[completed_count]}/{task.fields[count_total]}"),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            console=console,
            auto_refresh=False,
            expand=True,
        )
        self.file_task = self.file_progress.add_task(
            "Media files",
            total=max(1, len(media_files)),
            completed=0,
            completed_count=0,
            count_total=len(media_files),
        )

        self.active_progress = Progress(
            SpinnerColumn(),
            TextColumn(
                "{task.description}",
                table_column=Column(ratio=1, max_width=64, overflow="ellipsis"),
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
                table_column=Column(ratio=1, max_width=64, overflow="ellipsis"),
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
        )

    def __enter__(self):
        self.live.start()
        return self

    def __exit__(self, exception_type, exception, traceback):
        self.live.stop()

    def render(self):
        folder_title = escape(
            f"Folder {self.folder_index}/{self.folder_total}: {self.folder}"
        )
        return Group(
            Panel(self.file_progress, title="Folder progress", border_style="blue"),
            Panel(self.active_progress, title="Current file", border_style="purple"),
            Panel(self.zip_progress, title="Image ZIP progress", border_style="cyan"),
            Panel(
                "\n".join(self.recent_events) or "No files processed yet",
                title="Recent activity",
                border_style="green",
            ),
            Panel(folder_title, title="Running folder", border_style="bright_blue"),
        )

    def update(self, event):
        if event.stage == "zip":
            self._update_zip(event)
        else:
            self._update_media_file(event)

        if event.status in {"started", "completed", "skipped", "failed"}:
            self.recent_events.append(
                escape(
                    f"{event.status.capitalize()} {event.stage}: "
                    f"{os.path.basename(event.path)}"
                )
            )
        if event.status in {"started", "completed", "skipped", "failed"}:
            self.live.update(self.render(), refresh=True)

    def _update_media_file(self, event):
        file_index = self.file_indexes.get(self._path_key(event.path))
        if file_index is None:
            return

        filename = os.path.basename(event.path)
        label = f"{event.stage.capitalize()} {file_index}/{len(self.media_files)} · {filename}"
        if event.operation:
            label = f"{event.operation} · {label}"
        if event.status in {"skipped", "failed", "completed"}:
            label = f"{event.status.capitalize()} · {label}"

        percent = event.percent
        if percent is None and event.status == "started":
            percent = 0
        if event.status in {"completed", "skipped", "failed"}:
            percent = 100
        update = {"description": escape(label)}
        if percent is None and event.status == "progress":
            update.update(total=None, completed=0, progress_label="working")
        else:
            update.update(total=100, progress_label=f"{percent or 0:.0f}%")
            if event.status in {"completed", "skipped", "failed"}:
                update["completed"] = 100
            elif percent is not None:
                update["completed"] = min(100, max(0, percent))
            else:
                update["completed"] = 0
        self.active_progress.update(self.active_task, **update)

        if event.status in {"completed", "skipped", "failed"}:
            key = self._path_key(event.path)
            if key not in self.completed_files:
                self.completed_files.add(key)
                self.completed_count += 1
                self.file_progress.update(
                    self.file_task,
                    completed=self.completed_count,
                    completed_count=self.completed_count,
                )

    def _update_zip(self, event):
        total = event.total or 0
        completed = event.completed or 0
        label = f"ZIP {completed}/{total} · {os.path.basename(event.path)}"
        if event.status in {"completed", "failed"}:
            label = f"{event.status.capitalize()} · {label}"
        self.zip_progress.update(
            self.zip_task,
            description=escape(label),
            total=max(1, total),
            completed=min(max(0, completed), max(1, total)),
            completed_count=completed,
            count_total=total,
        )

    @staticmethod
    def _path_key(path):
        return os.path.normcase(os.path.abspath(path))


def find_media_files(source_folder):
    video_files = convert.find_video_files(source_folder)
    image_files = []
    mogrify_command = img_compress.find_mogrify_command()
    if mogrify_command:
        try:
            supported_extensions = img_compress.get_supported_image_extensions(
                mogrify_command
            )
            image_files = img_compress.find_supported_image_files(
                source_folder, supported_extensions
            )
        except (OSError, RuntimeError):
            pass
    return video_files + image_files


def process_file(file_path, console=None, video_converter=None, image_compressor=None):
    console = console or Console()
    video_converter = video_converter or convert.convert_all_ts_files
    image_compressor = image_compressor or img_compress.compress_images

    with open(file_path, "r", encoding="utf-8") as file:
        paths = [path.strip() for path in file if path.strip()]

    for folder_index, path in enumerate(paths, start=1):
        media_files = find_media_files(path)
        with FolderProgress(
            console, path, folder_index, len(paths), media_files
        ) as progress:
            video_converter(
                path,
                threads=convert.default_threads(),
                cpu_quota=convert.DEFAULT_CPU_QUOTA,
                progress_callback=progress.update,
            )
            image_compressor(path, progress_callback=progress.update)
        console.print(f"Processed: {path}")


def main():
    try:
        process_file("list.txt")
    except Exception as error:
        print(f"Error: {error}")


if __name__ == "__main__":
    main()
