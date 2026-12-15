import importlib.util
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import extract
import jalan


@unittest.skipUnless(shutil.which("7z"), "7z is not installed")
class SevenZipPasswordTests(unittest.TestCase):
    def test_password_is_hidden_from_arguments_and_archive_round_trips(self):
        if importlib.util.find_spec("pexpect") is None:
            self.skipTest("pexpect is not installed")
        import pexpect

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            archive_root = root / "archives"
            group_dir = archive_root / "group 1"
            group_dir.mkdir(parents=True)
            (group_dir / "payload.txt").write_text("saved", encoding="utf-8")
            commands = []
            original_spawn = pexpect.spawn

            def record_spawn(command, args, **kwargs):
                commands.append([command, *args])
                return original_spawn(command, args, **kwargs)

            with patch.object(pexpect, "spawn", side_effect=record_spawn):
                self.assertTrue(
                    jalan.compress_groups_with_7z(
                        str(archive_root),
                        ["group 1"],
                        quiet=True,
                        password="shared secret",
                    )
                )
                archive_path = archive_root / "group 1.7z.001"
                self.assertTrue(
                    extract.extract_archive(
                        str(archive_path),
                        password="shared secret",
                        interactive=False,
                        quiet=True,
                    )
                )

            self.assertTrue(
                (archive_root / "group 1" / "group 1" / "payload.txt").is_file()
            )
            self.assertTrue(commands)
            self.assertTrue(
                all("shared secret" not in " ".join(command) for command in commands)
            )


if __name__ == "__main__":
    unittest.main()
