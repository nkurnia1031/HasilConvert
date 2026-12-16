import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import extract


class ExtractPasswordTests(unittest.TestCase):
    def test_archive_password_uses_hidden_7z_prompt_for_7z_and_rar(self):
        for extension in ("zip", "rar"):
            with self.subTest(extension=extension), tempfile.TemporaryDirectory() as directory:
                archive_path = Path(directory) / f"backup.{extension}"
                archive_path.write_bytes(b"archive")
                calls = []

                def fake_run(command, cwd=None, **kwargs):
                    calls.append((command, kwargs))
                    return subprocess.CompletedProcess(command, 0)

                with patch.object(extract, "run_7z", side_effect=fake_run):
                    result = extract.extract_archive(
                        str(archive_path),
                        password="shared secret",
                        interactive=False,
                        quiet=True,
                    )

                self.assertTrue(result)
                command, kwargs = calls[0]
                self.assertEqual(command[0], "7z")
                self.assertNotIn("-p", command)
                self.assertNotIn("shared secret", " ".join(command))
                self.assertEqual(kwargs["password"], "shared secret")
                self.assertTrue(kwargs["quiet"])
                self.assertFalse(archive_path.exists())

    def test_zip_numbered_multipart_helpers_and_cleanup(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            part1 = root / "album.zip.001"
            part2 = root / "album.zip.002"
            part1.write_bytes(b"p1")
            part2.write_bytes(b"p2")

            self.assertTrue(extract.is_main_part("album.zip.001"))
            self.assertFalse(extract.is_main_part("album.zip.002"))
            self.assertEqual(extract.get_extract_folder_name("album.zip.001"), "album")
            self.assertEqual(
                sorted(extract.get_multipart_group(str(part1))),
                sorted([str(part1), str(part2)]),
            )

            def fake_run(command, cwd=None, **kwargs):
                return subprocess.CompletedProcess(command, 0)

            with patch.object(extract, "run_7z", side_effect=fake_run):
                ok = extract.extract_archive(
                    str(part1),
                    password="secret",
                    interactive=False,
                    quiet=True,
                )

            self.assertTrue(ok)
            self.assertFalse(part1.exists())
            self.assertFalse(part2.exists())


if __name__ == "__main__":
    unittest.main()
