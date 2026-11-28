import subprocess
import os
import sys


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

def process_file(file_path):
    with open(file_path, 'r') as file:
        paths = file.readlines()

        for path in paths:
            path = path.strip()  # Menghapus karakter newline dan spasi ekstra
            if path:
                subprocess.run(
                    [sys.executable, os.path.join(SCRIPT_DIR, "convert.py"), path]
                )
                subprocess.run(
                    [sys.executable, os.path.join(SCRIPT_DIR, "img_compress.py"), path]
                )
                print(f"Processed: {path}")

def main():
   # file_path = input("Masukkan path file teks: ")

    try:
        process_file('list.txt')
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()
