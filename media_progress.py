import sys
from dataclasses import dataclass
from typing import Callable, Optional


@dataclass(frozen=True)
class ProgressEvent:
    path: str
    stage: str
    status: str
    percent: Optional[float] = None
    operation: Optional[str] = None
    completed: Optional[int] = None
    total: Optional[int] = None


ProgressCallback = Callable[[ProgressEvent], None]


def emit_progress(
    progress_callback: Optional[ProgressCallback],
    path: str,
    stage: str,
    status: str,
    percent: Optional[float] = None,
    operation: Optional[str] = None,
    completed: Optional[int] = None,
    total: Optional[int] = None,
) -> None:
    if progress_callback is None:
        return
    event = ProgressEvent(
        path=path,
        stage=stage,
        status=status,
        percent=percent,
        operation=operation,
        completed=completed,
        total=total,
    )
    try:
        progress_callback(event)
    except Exception as error:
        print(f"Peringatan: pembaruan progres gagal: {error}", file=sys.stderr)
