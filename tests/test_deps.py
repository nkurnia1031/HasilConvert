import subprocess
import unittest
from unittest.mock import patch

import convert
import extract
import img_compress
import jalan


class IndependentDepsTests(unittest.TestCase):
    def test_convert_returns_true_when_ffmpeg_and_ffprobe_exist(self):
        with patch.object(convert.shutil, "which", return_value="/usr/bin/tool"), patch.object(
            convert.subprocess, "run"
        ) as run_mock:
            self.assertTrue(convert._ensure_dependencies())
        run_mock.assert_not_called()

    def test_extract_installs_missing_tools_via_apt(self):
        def fake_which(name):
            if name in ("apt-get", "sudo"):
                return f"/usr/bin/{name}"
            return None

        commands = []

        def fake_run(cmd, **kwargs):
            commands.append(cmd)
            return subprocess.CompletedProcess(cmd, 0)

        with patch.object(extract.shutil, "which", side_effect=fake_which), patch.object(
            extract, "_with_sudo", side_effect=lambda c: ["sudo"] + c
        ), patch.object(extract.subprocess, "run", side_effect=fake_run):
            self.assertTrue(extract._ensure_dependencies())

        self.assertEqual(
            commands,
            [
                ["sudo", "apt-get", "update"],
                ["sudo", "apt-get", "install", "-y", "p7zip-full", "unar"],
            ],
        )

    def test_img_compress_installs_imagemagick_via_apt(self):
        def fake_which(name):
            if name in ("apt-get", "sudo"):
                return f"/usr/bin/{name}"
            return None

        commands = []

        def fake_run(cmd, **kwargs):
            commands.append(cmd)
            return subprocess.CompletedProcess(cmd, 0)

        with patch.object(img_compress.shutil, "which", side_effect=fake_which), patch.object(
            img_compress, "_with_sudo", side_effect=lambda c: ["sudo"] + c
        ), patch.object(img_compress.subprocess, "run", side_effect=fake_run):
            self.assertTrue(img_compress._ensure_dependencies())

        self.assertEqual(
            commands,
            [
                ["sudo", "apt-get", "update"],
                ["sudo", "apt-get", "install", "-y", "imagemagick"],
            ],
        )

    def test_jalan_ensure_python_dependencies_retries_with_break_system_packages(self):
        calls = []

        def fake_run(cmd, **kwargs):
            calls.append(cmd)
            if len(calls) == 1:
                return subprocess.CompletedProcess(
                    cmd, 1, stderr="error: externally-managed-environment"
                )
            return subprocess.CompletedProcess(cmd, 0, stderr="")

        with patch.object(jalan.subprocess, "run", side_effect=fake_run):
            self.assertTrue(jalan._ensure_python_dependencies())

        self.assertEqual(len(calls), 2)
        self.assertIn("--break-system-packages", calls[1])


if __name__ == "__main__":
    unittest.main()
