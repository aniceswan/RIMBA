# RIMBA web

Web statis untuk mencoba model tim langsung di browser. Pilih **Mulai**, lalu gunakan **Buka kamera** atau **Upload gambar**. Foto tampil di bingkai dan tiga kandidat muncul di bawahnya.

Model berjalan di perangkat pengguna dengan ONNX Runtime Web (WebAssembly), jadi tidak ada server inferensi dan foto tidak dikirim ke mana pun. Vercel cukup menyajikan berkas statis.

## Isi folder

| Berkas | Fungsi |
| --- | --- |
| `index.html`, `styles.css`, `app.js` | Tampilan dan logika (kamera, unggah, prapemrosesan, TTA orient) |
| `species.js` | Nama 30 kelas, urutannya sama dengan `class_mapping.csv` |
| `model/rimba-v8-fold0.onnx` | Model web, 14 MB, bobot int8 |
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

Model web adalah **satu** model tim: PlantSEResNet dengan *spatial attention*, resep LONG3 360 *epoch*, dari kampanye V8 fold 0. Ukurannya 13,98 juta parameter dan dilatih dari nol. Checkpoint ini dipilih karena tersedia di laptop. Checkpoint resep final (L480 sampai L1000) tersimpan di Kaggle/Colab.

Prapemrosesannya sama dengan pelatihan:
1. Foto utuh diperkecil ke 352 × 352.
2. Lalu ke 320 × 320 dengan bilinear antialias.
3. Distandarkan per citra.

Inferensi memakai TTA orient: 8 tampilan dihedral, dibobot dengan posterior kepala rotasi, sama seperti `dq_final.tta`.

Hasil verifikasi:
- **Ekspor ONNX vs prediksi validasi tersimpan dari Kaggle (fold 0, 120 foto):** argmax 100% sama; selisih probabilitas maksimum 0,0018 (fp32) dan 0,012 (bobot int8).
- **503 foto validasi fold 0 (tidak dipakai melatih model ini):** Macro F1 0,8735 dengan TTA orient, akurasi 87,3%.
- **Browser (Chrome) vs Python pada 40 foto:** prediksi teratas 40/40 sama. Satu analisis 8 tampilan memakan sekitar 0,9 detik di laptop; di ponsel lebih lama.

Ensemble 26 model yang menghasilkan skor kompetisi terlalu berat untuk browser (sekitar 1,4 GB).

## Mengganti model (misalnya dengan checkpoint L1000)

```bash
python3 tools/export_onnx.py /path/ke/L1000/fold_0/last.pt model/rimba-v8-fold0.onnx
```

Skrip memerlukan `torch`, `onnx`, dan `onnxscript`, serta kode `team_v4_components.py` dan `train_v4_spatial_kaggle.py` dari `kaggle_jobs/campaign_v8/` (path diatur di awal skrip). Setelah mengganti model, perbarui juga angka di footer `index.html`.

## Lisensi pihak ketiga

- ONNX Runtime Web: MIT.
- Ikon Lucide: ISC.
- Fredoka, Inter, Castoro, dan Poppins: SIL Open Font License.

Nama spesies mengikuti label resmi kompetisi. Nama umum hanya dicantumkan bila cukup pasti.
