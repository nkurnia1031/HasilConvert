import json
import tempfile
import unittest
from pathlib import Path

from handoff import (
    HandoffAuthenticationError,
    HandoffFormatError,
    load_handoff,
    save_handoff,
)


class EncryptedHandoffTests(unittest.TestCase):
    def test_catatan_handoff_can_be_read_with_its_password(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            record_path = Path(temporary_directory) / ".handoff" / "state.enc"
            state = {
                "version": 1,
                "sources": {
                    "item-key": {
                        "source_names": ["private-folder-name"],
                        "status": "uploaded",
                    }
                },
            }

            save_handoff(record_path, "session secret", state)

            self.assertEqual(load_handoff(record_path, "session secret"), state)
            self.assertNotIn(b"private-folder-name", record_path.read_bytes())

    def test_wrong_password_does_not_rewrite_catatan_handoff(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            record_path = Path(temporary_directory) / "state.enc"
            save_handoff(record_path, "right password", {"version": 1, "sources": {}})
            original = record_path.read_bytes()

            with self.assertRaises(HandoffAuthenticationError):
                load_handoff(record_path, "wrong password")

            self.assertEqual(record_path.read_bytes(), original)

    def test_modified_ciphertext_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            record_path = Path(temporary_directory) / "state.enc"
            save_handoff(record_path, "session secret", {"version": 1, "sources": {}})
            envelope = json.loads(record_path.read_text(encoding="utf-8"))
            ciphertext = bytearray.fromhex(envelope["ciphertext"])
            ciphertext[-1] ^= 1
            envelope["ciphertext"] = ciphertext.hex()
            record_path.write_text(json.dumps(envelope), encoding="utf-8")

            with self.assertRaises(HandoffAuthenticationError):
                load_handoff(record_path, "session secret")

    def test_malformed_catatan_handoff_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            record_path = Path(temporary_directory) / "state.enc"
            record_path.write_text("not encrypted json", encoding="utf-8")

            with self.assertRaises(HandoffFormatError):
                load_handoff(record_path, "session secret")


if __name__ == "__main__":
    unittest.main()
