"""Run 7-Zip commands while entering passwords through a hidden terminal prompt."""

import os
import signal
import subprocess
import sys


def run_7z(command, cwd=None, password=None, quiet=False):
    if os.name == "nt":
        raise RuntimeError("Input password tersembunyi untuk 7-Zip memerlukan terminal POSIX.")

    try:
        import pexpect
    except ImportError as error:
        raise RuntimeError(
            "Dependensi pexpect diperlukan untuk password 7-Zip tersembunyi."
        ) from error

    child = pexpect.spawn(
        command[0],
        command[1:],
        cwd=cwd,
        encoding="utf-8",
        echo=False,
        timeout=None,
    )
    if not quiet:
        child.logfile_read = sys.stdout

    try:
        while True:
            matched = child.expect(
                [r"(?i)(?:enter|verify) password[^\r\n]*:", pexpect.EOF]
            )
            if matched == 1:
                break
            child.sendline(password or "")
        child.close()
    except Exception:
        child.close(force=True)
        raise

    return_code = child.exitstatus
    if return_code is None:
        return_code = 128 + (child.signalstatus or signal.SIGTERM)
    return subprocess.CompletedProcess(command, return_code)
