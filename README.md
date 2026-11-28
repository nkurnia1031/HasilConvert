# HasilConvert

Kumpulan skrip Python untuk mengonversi video, mengecilkan dan mengarsipkan gambar, mengekstrak arsip, serta meratakan struktur folder.

## Kebutuhan

- Python 3.9 atau lebih baru
- Rich untuk dashboard progres (`python3 -m pip install -r requirements.txt`)
- `ffmpeg` dan `ffprobe` untuk konversi video
- ImageMagick (`mogrify` atau `magick`) untuk gambar
- `7z` untuk arsip ZIP dan 7z
- `unar` untuk arsip RAR

Format gambar yang dapat diproses mengikuti dukungan ImageMagick yang terpasang.

## Skrip

### Konversi video

```sh
python3 convert.py /path/ke/folder
```

Memindai folder secara rekursif, membuat file berakhiran `_recode.mp4`, memeriksa stream video dan decode penuh, lalu menghapus sumber hanya setelah hasil valid. Jika dijalankan ulang, sumber yang tertinggal akan dibersihkan ketika recode yang cocok sudah valid.

`convert3.py` menyediakan varian konversi alternatif dan dijalankan secara terpisah.

### Kompresi dan ZIP gambar

```sh
python3 img_compress.py /path/ke/folder
```

Memproses gambar secara rekursif. Setelah kompresi, gambar langsung di setiap folder dimasukkan ke `images.zip` folder itu; subfolder diproses menjadi arsip sendiri. Gambar dihapus dari folder setelah arsip lolos pemeriksaan. Video tidak dimasukkan ke ZIP. Jika nama arsip sudah dipakai, skrip membuat `images_2.zip`, lalu nomor berikutnya.

### Menjalankan konversi dan kompresi dari daftar folder

```sh
cp list.example.txt list.txt
python3 jalan.py
```

Edit `list.txt` dan isi satu path folder per baris. File `list.txt` diabaikan Git karena berisi path lokal.

`jalan.py` menampilkan dashboard progres live per folder, hitungan seluruh video dan gambar, progres file aktif dari FFmpeg/ImageMagick, serta progres pembuatan ZIP gambar.

### Ekstraksi arsip

```sh
python3 extract.py /path/ke/folder
python3 extract.py /path/ke/folder --password kata-sandi
```

Skrip menangani arsip ZIP, 7z, dan RAR, termasuk arsip multipart. Setelah ekstraksi berhasil, file arsip sumber dihapus. File `.pass` di dalam folder dapat dipakai sebagai sumber kata sandi tambahan dan diabaikan Git.

### Meratakan folder

```sh
python3 flatten.py /path/ke/folder          # lihat rencana
python3 flatten.py /path/ke/folder --apply  # jalankan perubahan
```

Tanpa `--apply`, skrip hanya menampilkan rencana. Dengan `--apply`, item dipindahkan dan folder kosong dihapus.

## Test

```sh
python3 -m unittest discover -v
```

Test memakai fixture sementara dan tidak membutuhkan koleksi media pengguna.
