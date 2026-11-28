#!/usr/bin/env python3
"""Ratakan folder satu level di bawah root.

Aturan untuk tiap folder langsung di bawah root:
  - isi 0       -> folder dihapus
  - isi 1       -> item dikeluarkan ke root, folder dihapus
  - isi > 1     -> dilewati
Jika nama item bentrok dengan yang sudah ada di root, item diberi prefix
"dup_<namafolder>_" (ditambah angka bila masih bentrok). Tidak ada yang ditimpa.
Proses diulang sampai tidak ada lagi folder yang bisa diratakan.

Pemakaian:
    python3 flatten.py /path/ke/folder          # dry-run, hanya menampilkan rencana
    python3 flatten.py /path/ke/folder --apply  # benar-benar memindahkan & menghapus
"""
import argparse
import shutil
import sys
import uuid
from pathlib import Path


def free_name(root: Path, name: str, folder_name: str) -> Path:
    """Cari nama tujuan yang belum dipakai di root, pakai prefix penanda bila bentrok."""
    dest = root / name
    if not dest.exists():
        return dest
    base = f"dup_{folder_name}_{name}"
    dest = root / base
    n = 2
    while dest.exists():
        dest = root / f"{base}_{n}"
        n += 1
    return dest


def flatten_once(root: Path, apply: bool) -> int:
    count = 0
    for folder in sorted(root.iterdir()):
        if not folder.is_dir() or folder.is_symlink():
            continue
        items = list(folder.iterdir())

        if len(items) == 0:
            print(f"{'HAPUS' if apply else 'AKAN HAPUS'} (kosong): {folder}")
            if apply:
                folder.rmdir()
            count += 1
            continue

        if len(items) != 1:
            continue

        item = items[0]
        if item.name == folder.name:
            # kasus foo/foo: nama tujuan akan bebas setelah folder luar dihapus
            dest = root / item.name
        else:
            dest = free_name(root, item.name, folder.name)

        tag = "  [BENTROK, diberi prefix]" if dest.name != item.name else ""
        print(f"{'PINDAH' if apply else 'AKAN PINDAH'}: {item} -> {dest}  (hapus {folder.name}/){tag}")
        if apply:
            tmp = root / f".tmp-{uuid.uuid4().hex}"
            shutil.move(str(item), str(tmp))
            folder.rmdir()
            tmp.rename(dest)
        count += 1
    return count


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--apply", action="store_true", help="eksekusi sungguhan (default: dry-run)")
    args = ap.parse_args()

    root = args.root.resolve()
    if not root.is_dir():
        print(f"Bukan folder: {root}", file=sys.stderr)
        return 1

    if not args.apply:
        n = flatten_once(root, apply=False)
        print(f"\nDry-run (putaran pertama saja): {n} folder akan diproses. Jalankan lagi dengan --apply.")
        return 0

    total = 0
    while True:  # ulangi sampai tidak ada lagi yang bisa diratakan (menangani folder bersarang)
        n = flatten_once(root, apply=True)
        if n == 0:
            break
        total += n
    print(f"\nSelesai: {total} folder diproses.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
