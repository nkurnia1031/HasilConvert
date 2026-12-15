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


if __name__ == "__main__":
    unittest.main()
