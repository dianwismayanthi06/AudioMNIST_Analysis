# AudioAtlas — Hear the Pattern

Proyek Analisis Data Statistik · Kelompok 5

Pengenalan angka ucapan bahasa Inggris dengan **MFCC + exact DTW + 1-Nearest Neighbor**, pembanding Euclidean, dan evaluasi pada penutur baru. Rancangan mengikuti dokumen ADS KLP 5.

## Mulai dari sini

**Untuk membaca tugas:** buka `AudioAtlas_Analisis_AudioMNIST.ipynb`. Notebook sudah berisi output eksekusi nyata, grafik, penjelasan, dan executive summary. Anda tidak harus menjalankannya ulang untuk membaca hasil.

**Untuk dashboard:** ekstrak seluruh ZIP terlebih dahulu. Buka terminal di dalam folder `AudioAtlas`, lalu jalankan:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Browser biasanya membuka dashboard otomatis. Jika belum, buka alamat lokal yang tertulis di terminal. Jalankan dari folder proyek agar tema `.streamlit/config.toml` terbaca. Python 3.11 atau 3.12 disarankan. Windows: jika `python` tidak dikenal, coba `py`.

Dashboard langsung membaca hasil yang disertakan; tidak menghitung ulang seluruh DTW saat dibuka. Pemanggilan prediksi pertama dapat memerlukan waktu tambahan untuk kompilasi Numba. Perubahan kontrol dan pemutar audio tidak memerlukan GPU.

## Isi proyek

| Berkas/folder | Fungsi |
| --- | --- |
| `AudioAtlas_Analisis_AudioMNIST.ipynb` | Notebook lengkap dan output eksekusi |
| `app.py` | Dashboard Streamlit dengan enam bagian |
| `analysis_core.py` | Preprocessing, MFCC, DTW, alignment, dan inferensi |
| `download_data.py` | Unduh/resume dan verifikasi subset deterministik |
| `run_analysis.py` | Jalankan analisis lengkap dari terminal |
| `requirements.txt` | Dependensi proyek |
| `.streamlit/config.toml` | Tema navy, merah, dan kuning |
| `data/` | 3.000 WAV asli yang dipakai pada analisis |
| `results/metadata.csv` | Metadata 3.000 rekaman, split, durasi, dan fitur deskriptif |
| `results/download_manifest.csv` | Identitas berkas dan SHA-256 |
| `results/summary.json` | Metrik, konfigurasi, versi lingkungan, dan provenance |
| `results/executive_summary.md` | Ringkasan hasil dan batas interpretasi |
| `results/reference_model.npz` | Referensi MFCC dan parameter train untuk inferensi |
| `results/test_predictions.csv` | Prediksi test, referensi terdekat, dan jarak |
| `results/confusion_*.csv`, `report_*.csv` | Evaluasi DTW dan pembanding |
| `results/features.npz` | Cache MFCC 3.000 rekaman |
| `results/tempo_*.csv` | Eksperimen tempo pada 60 rekaman uji |
| `results/source_LICENSE` | Lisensi MIT dari sumber AudioMNIST |

## Isi dashboard

1. **Overview:** distribusi durasi, pertanyaan penelitian, dan peta PCA.
2. **Listening room:** pilih angka/penutur/rekaman, play audio, waveform, log-Mel spectrogram, MFCC, dan unggah WAV untuk prediksi.
3. **Inside DTW:** bandingkan dua ucapan dan lihat matriks biaya/jalur alignment.
4. **Model report:** metrik, bootstrap klaster penutur, confusion matrix, precision/recall/F1 per angka, dan dengarkan salah prediksi.
5. **Tempo lab:** hasil eksperimen 0,8×/1,0×/1,2× dan pemutar audio setiap kondisi.
6. **Study notes:** metode, split data, executive summary, sumber, batas, serta unduh tabel.

Tampilan mengambil inspirasi palet warna dan komposisi poster Petrolida. Nama, isi, grafik, dan identitas proyek disesuaikan untuk analisis audio; tidak memakai logo atau ilustrasi Petrolida.

## Menjalankan ulang analisis

```bash
python run_analysis.py
```

Atau jalankan seluruh sel notebook secara berurutan. Notebook dapat digunakan **sendiri di Colab**: saat tidak menemukan data, ia mengunduh subset dari repositori asli tanpa memerlukan token Kaggle. Eksekusi ulang memerlukan internet bila data belum tersedia dan waktu CPU untuk ratusan ribu perbandingan DTW. Jika unduhan terputus, jalankan ulang; berkas yang sudah ada diverifikasi dan dipakai kembali.

Notebook tidak memerlukan `app.py` untuk analisis. Dashboard memerlukan `analysis_core.py`, `download_data.py`, dan isi folder `results/`; jangan mengunggah hanya `app.py`.

Cache `features.npz` berlaku untuk konfigurasi MFCC dan preprocessing yang disertakan. Jika mengubah konfigurasi tersebut, hapus cache `results/features.npz` **dan** `results/metadata.csv`, lalu hitung ulang seluruh studi agar fitur dan model konsisten. Gunakan folder proyek baru jika ingin membandingkan konfigurasi tanpa menimpa hasil lama.

## Deploy ke Streamlit Community Cloud

1. Buat repository GitHub dan unggah **isi folder** proyek.
2. Berkas minimal aplikasi: `app.py`, `analysis_core.py`, `download_data.py`, `requirements.txt`, `.streamlit/config.toml`, dan folder `results/`.
3. Untuk versi ringan, `data/` dan `results/features.npz` boleh tidak diunggah; inferensi memakai `reference_model.npz`. Dashboard akan mengambil rekaman terpilih dari sumber asli saat tombol audio diperlukan, sehingga koneksi internet dibutuhkan. Jika mengunggah `data/`, audio dapat diputar tanpa unduhan tersebut.
4. Pilih repository di Streamlit Community Cloud dan set main file path ke `app.py` (atau `AudioAtlas/app.py` jika folder proyek ikut berada di repository).
5. Pilih Python 3.11/3.12. Dashboard tidak membutuhkan secrets maupun API key.

Tidak perlu mengunggah ZIP ini sebagai satu file ke GitHub; ekstrak dan unggah struktur proyeknya. Dependensi diinstal oleh Streamlit dari `requirements.txt`.

## Desain analisis

- **Subset:** 60 penutur × 10 angka × 5 pengulangan = 3.000 rekaman, seed 42.
- **Split penutur:** train 36, validation 12, test 12; tidak ada tumpang tindih penutur.
- **Preprocessing:** mono, 16 kHz, trim hening 30 dB, normalisasi puncak.
- **MFCC:** 13 koefisien, 40 Mel bands, frame 25 ms, hop 10 ms; standardisasi memakai frame train saja.
- **DTW:** biaya lokal Euclidean; jalur biaya kumulatif minimum dibagi panjang jalur itu.
- **Tuning:** 180/360 referensi, pilih macro-F1 validation tertinggi, tie memilih pool lebih kecil.
- **Pembanding:** MFCC interpolasi 64 frame + Euclidean 1-NN; memakai referensi terpilih dan split yang sama.
- **Ketidakpastian:** bootstrap berpasangan pada klaster penutur, 2.000 resampling.
- **Statistik durasi:** Friedman pada rerata per penutur dan angka, Kendall W; bersifat eksploratif.
- **Tempo:** 60 rekaman test yang sama di tiga kondisi; hasil tidak disamakan dengan semua 600 test.

## Sumber, lisensi, dan interpretasi

- Dataset yang diberikan: https://www.kaggle.com/datasets/sripaadsrinivasan/audio-mnist
- WAV asli yang dianalisis: https://github.com/soerenab/AudioMNIST
- Commit sumber: `630d7dab4c040882834de6fa21baf9a60372accd`
- Paper: https://arxiv.org/abs/1807.03418
- MFCC: https://librosa.org/doc/0.11.0/generated/librosa.feature.mfcc.html
- DTW: https://librosa.org/doc/0.11.0/generated/librosa.sequence.dtw.html

Sumber asli mendeskripsikan 30.000 rekaman dari 60 penutur. Analisis ini memeriksa subset 3.000 WAV, bukan seluruh arsip Kaggle. Lisensi MIT dan README sumber disertakan. SHA-256 dicatat untuk setiap berkas subset.

Model mengenali satu angka bahasa Inggris. Model belum diuji untuk kalimat, bahasa Indonesia, noise nyata, perangkat baru, atau deteksi ucapan di luar kelas. Ia akan selalu memilih angka yang paling dekat; **jarak bukan confidence persentase**. Notebook dan draf interpretasi disusun dengan bantuan AI dan diperiksa melalui eksekusi serta validasi teknis; kelompok perlu memahami dan meninjau narasi sebelum mengumpulkan tugas.
