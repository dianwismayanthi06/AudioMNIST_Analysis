# Executive Summary — AudioAtlas

**Tujuan dan cakupan.** Mengenali satu angka bahasa Inggris (0–9) dari suara penutur baru memakai MFCC + DTW + 1-NN. Analisis menggunakan 3.000 WAV asli AudioMNIST dari 60 penutur, yaitu lima pengulangan acak setiap angka per penutur. Hasil ini tidak mewakili evaluasi seluruh 30.000 rekaman.

**Rancangan evaluasi.** Penutur dibagi menjadi 36 train, 12 validation, dan 12 test (1.800/600/600 rekaman). Tidak ada penutur yang melintasi partisi. Standardisasi MFCC dilatih hanya pada train. Dari kandidat 180 dan 360 referensi, validasi memilih 360 referensi berdasarkan macro-F1; konfigurasi dibekukan sebelum evaluasi test.

**Temuan utama.** DTW memperoleh akurasi **92.50%** dan macro-F1 **0.9247**, dibandingkan Euclidean **92.83%** dan **0.9284**. Selisih DTW − Euclidean **-0.33 poin persentase**, dengan interval bootstrap klaster penutur 95% **[-2.67, +2.00]**. Interval selisih memuat nol; hasil ini belum memberi bukti jelas bahwa satu metode lebih baik pada penutur baru.

**Ketidakpastian.** Interval akurasi DTW adalah **[89.33%, 95.67%]**, berdasarkan 2.000 resampling penutur. Karena hanya terdapat 12 penutur test, evaluasi tambahan pada pembagian penutur lain diperlukan sebelum menetapkan performa umum.

**Karakter suara.** Rata-rata durasi setelah trim paling panjang adalah angka 6 (0.690 detik), paling pendek angka 2 (0.512 detik). Uji Friedman pada rata-rata durasi per penutur menghasilkan statistik 352.98, p = 1.44e-70, dan Kendall W = 0.654. Ini uji omnibus eksploratif, bukan bukti perbedaan setiap pasangan angka.

**Pola kesalahan.** Arah kesalahan paling sering adalah angka 1 diprediksi 9 (7 rekaman). Penyebabnya perlu diperiksa melalui audio dan jalur alignment; kita tidak menyimpulkan penyebab fonetik hanya dari jumlah kesalahan.

**Tempo.** Pada subset eksploratif 60 rekaman test yang sama, akurasinya: 0.8× = 95.0%; 1.0× = 95.0%; 1.2× = 93.3%. Eksperimen sintetis ini tidak boleh disamakan dengan evaluasi semua 600 rekaman atau perubahan tempo alami pada semua penutur.

**Implikasi.** Metode dengan akurasi titik lebih tinggi adalah Euclidean, namun pemilihan praktis juga perlu mempertimbangkan interval selisih dan biaya komputasi. DTW memberi jalur penyelarasan yang dapat diperiksa; Euclidean memiliki perhitungan lebih sederhana. Sistem layak sebagai demonstrasi pengenalan angka terisolasi dan pembelajaran statistik audio.

**Batas dan tindak lanjut.** Data berasal dari korpus yang relatif terkendali; belum menguji noise nyata, mikrofon berbeda, bahasa Indonesia, kalimat, atau penolakan suara di luar kelas. Lakukan validasi beberapa split penutur dan pengujian pada perangkat baru. Jarak DTW bukan probabilitas dan tidak boleh dilaporkan sebagai confidence persentase.
