# RIMBA web

Web statis untuk mencoba model tim langsung di browser. Pilih **Mulai**, lalu gunakan **Buka kamera** atau **Upload gambar**. Foto tampil di bingkai dan tiga kandidat muncul di bawahnya.

Model berjalan di perangkat pengguna dengan ONNX Runtime Web (WebAssembly), jadi tidak ada server inferensi dan foto tidak dikirim ke mana pun. Vercel cukup menyajikan berkas statis.

## Isi folder

| Berkas | Fungsi |
| --- | --- |
| `index.html`, `styles.css`, `app.js` | Tampilan dan logika (kamera, unggah, prapemrosesan, TTA orient) |
| `species.js` | Nama 30 kelas, urutannya sama dengan `class_mapping.csv` |
| `model/rimba-l1000-f0.onnx` … `f5.onnx` | 6 model L1000 (fold 0–5), masing-masing 14 MB, bobot int8 |
| `vendor/ort/` | ONNX Runtime Web 1.31.1 (hanya backend WASM) |
| `assets/` | Ilustrasi kanopi beranda dalam format WebP |
| `fonts/` | Fredoka, Inter, Castoro, dan Poppins (subset Latin) |
| `vercel.json` | Header COOP/COEP agar WASM bisa multi-thread, serta cache |
| `tools/serve.py` | Server lokal dengan header yang sama |
| `tools/export_onnx.py` | Ekspor checkpoint `.pt` ke ONNX |

## Deploy ke Vercel

Pilih salah satu cara.

**Lewat CLI**

```bash
npm i -g vercel
cd share/rimba-web
vercel          # jawab prompt; framework: Other; build command: kosong; output: ./
vercel --prod
```

**Lewat GitHub**

1. Buat repo baru berisi isi folder `rimba-web/`, dengan `index.html` di root repo.
2. Di Vercel: Add New, Project, lalu Import repo tersebut.
3. Isi Framework Preset dengan **Other**. Kosongkan Build Command, dan isi Output Directory dengan `./`.
4. Klik Deploy.

Kamera hanya bisa dibuka lewat HTTPS. Domain `*.vercel.app` sudah HTTPS.

## Uji lokal

```bash
cd share/rimba-web
python3 tools/serve.py        # http://localhost:8000
```

Kamera juga berjalan di `localhost`.

## Model yang dipakai

Web memakai **ensemble 6 model L1000**: PlantSEResNet dengan *spatial attention*, 1.000 *epoch*, seed 5051, fold 0–5, checkpoint akhir (`final.pt`). Checkpoint diambil dari dataset Kaggle tim `zizadhrmaa/dateraquest-v11-l1000-colab-b` dan `-c`. Setiap model membaca foto asli dan cermin horizontalnya (TTA flip), lalu probabilitas ke-12 prediksi dirata-rata dengan bobot sama.

Prapemrosesannya sama dengan pelatihan:
1. Foto utuh diperkecil ke 352 × 352.
2. Lalu ke 320 × 320 dengan bilinear antialias.
3. Distandarkan per citra.

Skor Kaggle (late submission setelah kompetisi, tidak memengaruhi peringkat):

| Konfigurasi | Public | Private |
| --- | ---: | ---: |
| **6 × L1000, TTA flip (dipakai web)** | 0,90876 | **0,80130** |
| 6 × L1000, TTA orient 8 tampilan | 0,90439 | 0,80741 |
| 1 × L1000 fold 0, TTA orient | 0,88070 | 0,76352 |
| Submisi resmi: ensemble 26 model | 0,90242 | 0,79238 |

TTA flip dipilih karena 4 kali lebih cepat daripada TTA orient, dengan skor validasi OOF yang setara (robust 0,8527 vs 0,8509).

Hasil verifikasi:
- **Ekspor ONNX vs output asli Colab:** prediksi 2 tampilan sama pada 359 dari 360 foto validasi (60 per fold).
- **Browser (Chrome) vs Python:** 20/20 foto sama. Waktu per foto sekitar 1,9 detik di laptop; di ponsel lebih lama. Unduhan pertama sekitar 84 MB, setelah itu dari cache browser.

## Mengganti model

```bash
python3 tools/export_onnx.py /path/ke/L1000/fold_0/final.pt model/rimba-l1000-f0.onnx   # ulangi untuk fold 1-5
```

Skrip memerlukan `torch`, `onnx`, dan `onnxscript`, serta kode `team_v4_components.py` dan `train_v4_spatial_kaggle.py` dari `kaggle_jobs/campaign_v8/` (path diatur di awal skrip). Setelah mengganti model, perbarui juga angka di footer `index.html`.

## Lisensi pihak ketiga

- ONNX Runtime Web: MIT.
- Ikon Lucide: ISC.
- Fredoka, Inter, Castoro, dan Poppins: SIL Open Font License.

Nama spesies mengikuti label resmi kompetisi. Nama umum hanya dicantumkan bila cukup pasti.
