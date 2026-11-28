import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class JalanTests(unittest.TestCase):
    def test_runs_image_compressor_after_video_converter_for_each_path(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            script_directory = Path(temporary_directory)
            shutil.copy(PROJECT_ROOT / "jalan.py", script_directory / "jalan.py")
            event_log = script_directory / "events.log"

            (script_directory / "convert.py").write_text(
                "import os, sys\n"
                "with open(os.environ['EVENT_LOG'], 'a', encoding='utf-8') as log:\n"
                "    log.write('video:' + sys.argv[1] + '\\n')\n",
                encoding="utf-8",
            )
            (script_directory / "img_compress.py").write_text(
                "import os, sys\n"
                "with open(os.environ['EVENT_LOG'], 'a', encoding='utf-8') as log:\n"
                "    log.write('image:' + sys.argv[1] + '\\n')\n",
                encoding="utf-8",
            )

            paths = ["/tmp/first folder", "/tmp/second-folder"]
            (script_directory / "list.txt").write_text(
                "\n".join(paths) + "\n", encoding="utf-8"
            )
            environment = os.environ.copy()
            environment["EVENT_LOG"] = str(event_log)

            result = subprocess.run(
                [sys.executable, str(script_directory / "jalan.py")],
                cwd=script_directory,
                env=environment,
                capture_output=True,
                text=True,
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(
                event_log.read_text(encoding="utf-8").splitlines(),
                [
                    "video:/tmp/first folder",
                    "image:/tmp/first folder",
                    "video:/tmp/second-folder",
                    "image:/tmp/second-folder",
                ],
            )


if __name__ == "__main__":
    unittest.main()
