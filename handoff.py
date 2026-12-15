"""Password-encrypted persistence for Colab pipeline handoff state."""

import json
import os
import tempfile
from pathlib import Path

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt


FORMAT_NAME = "hasilconvert-handoff"
FORMAT_VERSION = 1
SCRYPT_N = 2**14
SCRYPT_R = 8
SCRYPT_P = 1
KEY_LENGTH = 32
SALT_LENGTH = 16
NONCE_LENGTH = 12


class HandoffError(Exception):
    """Base error for handoff records that cannot be safely used."""


class HandoffFormatError(HandoffError):
    """The encrypted handoff record is malformed or unsupported."""


class HandoffAuthenticationError(HandoffError):
    """The password is wrong or the handoff record has been modified."""


def _derive_key(password, salt):
    if not isinstance(password, str) or not password:
        raise HandoffAuthenticationError("Password handoff harus diisi.")
    return Scrypt(
        salt=salt,
        length=KEY_LENGTH,
        n=SCRYPT_N,
        r=SCRYPT_R,
        p=SCRYPT_P,
    ).derive(password.encode("utf-8"))


def _header(salt, nonce):
    return {
        "format": FORMAT_NAME,
        "version": FORMAT_VERSION,
        "kdf": "scrypt",
        "scrypt_n": SCRYPT_N,
        "scrypt_r": SCRYPT_R,
        "scrypt_p": SCRYPT_P,
        "salt": salt.hex(),
        "nonce": nonce.hex(),
    }


def _associated_data(header):
    return json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _decode_hex_field(envelope, name, expected_length):
    value = envelope.get(name)
    if not isinstance(value, str):
        raise HandoffFormatError(f"Field {name} tidak valid.")
    try:
        decoded = bytes.fromhex(value)
    except ValueError as error:
        raise HandoffFormatError(f"Field {name} tidak valid.") from error
    if len(decoded) != expected_length:
        raise HandoffFormatError(f"Field {name} tidak valid.")
    return decoded


def load_handoff(path, password):
    """Load an encrypted handoff record, returning an empty record if absent."""
    record_path = Path(path)
    if not record_path.exists():
        return {"version": FORMAT_VERSION, "sources": {}}

    try:
        envelope = json.loads(record_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise HandoffFormatError("Catatan handoff tidak dapat dibaca.") from error

    if not isinstance(envelope, dict):
        raise HandoffFormatError("Format catatan handoff tidak didukung.")

    expected = {
        "format": FORMAT_NAME,
        "version": FORMAT_VERSION,
        "kdf": "scrypt",
        "scrypt_n": SCRYPT_N,
        "scrypt_r": SCRYPT_R,
        "scrypt_p": SCRYPT_P,
    }
    if any(envelope.get(key) != value for key, value in expected.items()):
        raise HandoffFormatError("Format catatan handoff tidak didukung.")

    salt = _decode_hex_field(envelope, "salt", SALT_LENGTH)
    nonce = _decode_hex_field(envelope, "nonce", NONCE_LENGTH)
    ciphertext = envelope.get("ciphertext")
    if not isinstance(ciphertext, str):
        raise HandoffFormatError("Field ciphertext tidak valid.")
    try:
        ciphertext_bytes = bytes.fromhex(ciphertext)
    except ValueError as error:
        raise HandoffFormatError("Field ciphertext tidak valid.") from error
    if len(ciphertext_bytes) < 16:
        raise HandoffFormatError("Field ciphertext tidak valid.")

    header = _header(salt, nonce)
    key = _derive_key(password, salt)
    try:
        plaintext = AESGCM(key).decrypt(nonce, ciphertext_bytes, _associated_data(header))
    except InvalidTag as error:
        raise HandoffAuthenticationError(
            "Password salah atau catatan handoff telah berubah."
        ) from error

    try:
        state = json.loads(plaintext.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError) as error:
        raise HandoffFormatError("Isi catatan handoff tidak valid.") from error
    if (
        not isinstance(state, dict)
        or state.get("version") != FORMAT_VERSION
        or not isinstance(state.get("sources"), dict)
    ):
        raise HandoffFormatError("Isi catatan handoff tidak didukung.")
    return state


def save_handoff(path, password, state):
    """Encrypt and atomically replace the handoff record at ``path``."""
    if (
        not isinstance(state, dict)
        or state.get("version") != FORMAT_VERSION
        or not isinstance(state.get("sources"), dict)
    ):
        raise HandoffFormatError("Isi catatan handoff tidak didukung.")

    plaintext = json.dumps(state, sort_keys=True, separators=(",", ":")).encode("utf-8")
    salt = os.urandom(SALT_LENGTH)
    nonce = os.urandom(NONCE_LENGTH)
    header = _header(salt, nonce)
    key = _derive_key(password, salt)
    ciphertext = AESGCM(key).encrypt(nonce, plaintext, _associated_data(header))
    envelope = {**header, "ciphertext": ciphertext.hex()}
    encoded = json.dumps(envelope, sort_keys=True, separators=(",", ":"))

    record_path = Path(path)
    record_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=record_path.parent,
            prefix=f".{record_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            if hasattr(os, "fchmod"):
                os.fchmod(temporary_file.fileno(), 0o600)
            temporary_file.write(encoded)
            temporary_file.flush()
            os.fsync(temporary_file.fileno())
        os.replace(temporary_path, record_path)
    finally:
        if temporary_path is not None:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                pass
