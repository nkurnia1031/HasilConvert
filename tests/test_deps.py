import subprocess
import unittest
from unittest.mock import patch

import deps


class DepsTests(unittest.TestCase):
    def test_returns_true_immediately_when_all_tools_available(self):
        with patch.object(deps, "is_tool_available", return_value=True), patch.object(
            deps.subprocess, "run"
        ) as run_mock:
            result = deps.ensure_dependencies(["ffmpeg", "ffprobe", "imagemagick"])

        self.assertTrue(result)
        run_mock.assert_not_called()

    def test_installs_missing_system_tools_via_apt_with_deduplication(self):
        availability = {
            "ffmpeg": False,
            "ffprobe": False,
            "imagemagick": True,
        }

        def fake_available(tool):
            return availability[tool]

        commands = []

        def fake_run(cmd, **kwargs):
            commands.append(cmd)
            if "install" in cmd:
                availability["ffmpeg"] = True
                availability["ffprobe"] = True
            return subprocess.CompletedProcess(cmd, 0)

        with patch.object(deps, "is_tool_available", side_effect=fake_available), patch.object(
            deps, "detect_package_manager", return_value="apt"
        ), patch.object(deps, "_with_sudo", side_effect=lambda c: ["sudo"] + c), patch.object(
            deps.subprocess, "run", side_effect=fake_run
        ):
            result = deps.ensure_dependencies(["ffmpeg", "ffprobe", "imagemagick"])

        self.assertTrue(result)
        self.assertEqual(
            commands,
            [
                ["sudo", "apt-get", "update"],
                ["sudo", "apt-get", "install", "-y", "ffmpeg"],
            ],
        )

    def test_returns_false_when_no_package_manager_found(self):
        with patch.object(deps, "is_tool_available", return_value=False), patch.object(
            deps, "detect_package_manager", return_value=None
        ):
            result = deps.ensure_dependencies(["ffmpeg"])

        self.assertFalse(result)

    def test_ensure_python_dependencies_retries_with_break_system_packages(self):
        calls = []

        def fake_run(cmd, **kwargs):
            calls.append(cmd)
            if len(calls) == 1:
                return subprocess.CompletedProcess(
                    cmd, 1, stderr="error: externally-managed-environment"
                )
            return subprocess.CompletedProcess(cmd, 0, stderr="")

        with patch.object(deps.subprocess, "run", side_effect=fake_run):
            result = deps.ensure_python_dependencies("/tmp/requirements.txt")

        self.assertTrue(result)
        self.assertEqual(len(calls), 2)
        self.assertIn("--break-system-packages", calls[1])


if __name__ == "__main__":
    unittest.main()
