# Membangun Sistem Machine Learning

Proyek Dicoding oleh Yusuf Saputrah. Alurnya mencakup eksperimen dan pembersihan data, tracking model, CI untuk retraining, serta serving dan monitoring. Model Random Forest menerima dua fitur dalam urutan `age` dan `income`, lalu mengembalikan kelas 0 atau 1.

## Audit submission

Pemeriksaan berikut menggunakan rubrik Dicoding yang diberikan pengguna, template Colab, dan catatan revisi di repositori. Ambang lulusnya dua poin per kriteria. Level Skilled dan Advance memerlukan bukti tambahan sesuai rubrik.

| Bagian | Implementasi | Bukti submission |
| --- | --- | --- |
| 1. Eksperimen | Notebook dengan lima bagian template, EDA, skrip pembersihan, dan workflow yang mengunggah CSV | Repositori publik [Eksperimen_SML](https://github.com/yusufsaputrah/Eksperimen_SML) perlu menerima perubahan lokal dan menghasilkan run baru. Asal dan definisi label dataset masih perlu dicatat. |
| 2. Model | Baseline dengan autolog, sembilan konfigurasi tuning dengan validasi silang, evaluasi holdout, dan tiga artefak MLflow | Jalankan tuning dengan tracking DagsHub, lalu perbarui tangkapan layar dashboard dan artefak dari run baru. |
| 3. CI | MLflow Project, upload artefak ke GitHub Actions dan GitHub Releases, build dan smoke test image, serta publish dari branch default dengan secrets Docker Hub | Repositori publik [Workflow-CI](https://github.com/yusufsaputrah/Workflow-CI) perlu menerima perubahan lokal dan menghasilkan run, GitHub Release, serta tag Docker Hub baru. |
| 4. Monitoring | Proxy ke MLflow, scrape Prometheus, dashboard Grafana 10 panel, dan tiga aturan alert | Ambil tangkapan layar baru saat stack berjalan. Bukti pengiriman alert memerlukan contact point Grafana yang berfungsi. |

Dataset lokal berisi delapan observasi. Holdout berisi dua observasi, sehingga angka akurasi mudah berubah dan hanya dipakai untuk mengecek alur. Versi ini menggunakan fitur `age` dan `income` pada skala asli. Bangun ulang image lama sebelum memakainya dengan exporter baru.

## Reproduksi lokal

Jalankan dari root proyek dengan Python 3.12.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r Membangun_model/requirements.txt -r Monitoring_dan_Logging/requirements.txt

python Eksperimen_SML_Yusuf-Saputrah/preprocessing/automate_Yusuf-Saputrah.py
dataset=Eksperimen_SML_Yusuf-Saputrah/preprocessing/dataset_preprocessing/dataset_preprocessing.csv
cp "$dataset" Membangun_model/dataset_preprocessing.csv
cp "$dataset" Workflow-CI/MLProject/dataset_preprocessing/dataset_preprocessing.csv

export MLFLOW_TRACKING_URI="sqlite:///$PWD/.mlflow-local.db"
python Membangun_model/modelling.py
python Membangun_model/modelling_tuning.py
```

Untuk tracking DagsHub, atur `MLFLOW_TRACKING_URI` ke `https://dagshub.com/yusufsaputrah/Machine-Learning-Sistem.mlflow` dan isi `MLFLOW_TRACKING_USERNAME` serta `MLFLOW_TRACKING_PASSWORD` dari kredensial DagsHub. Gunakan tracking lokal untuk perintah selanjutnya.

```bash
export MLFLOW_TRACKING_URI="file://$PWD/.mlflow-local"
export MODEL_RUN_ID_FILE="$PWD/.mlflow-local/run_id.txt"
mlflow run Workflow-CI/MLProject --env-manager=local
mlflow models build-docker -m "runs:/$(cat "$MODEL_RUN_ID_FILE")/model" -n sistem-ml-model:latest --env-manager=local
docker compose -f Monitoring_dan_Logging/docker-compose.yml up --build -d
curl --fail --retry 20 --retry-connrefused --retry-delay 2 http://127.0.0.1:8080/ping
python Monitoring_dan_Logging/7.Inference.py
```

Gunakan `MODEL_IMAGE=nama-akun/sistem-ml-model:tag` untuk menguji image yang diterbitkan oleh CI. Pada export submission, nama direktori monitoring adalah `Monitoring dan Logging`. Compose dapat dijalankan dari sana dengan perintah yang sama setelah menyesuaikan path.

- MLflow serving menggunakan port 8080 dan menerima `POST /invocations`.
- Exporter menggunakan port 8000. Kirim `{"features":[25,50000]}` ke `POST /predict`. Buka `/metrics/` untuk data mentah Prometheus.
- Prometheus menggunakan port 9090. Cek target `ml_model` dan metrik seperti `inference_requests_total` serta `inference_upstream_errors_total`.
- Grafana menggunakan port 3000. Buka dashboard **yusuf1610**. Untuk membuktikan notifikasi, konfigurasi contact point dan ulangi permintaan inference selama layanan `model` dihentikan. Respons 502 menambah penghitung kegagalan scoring. Jalankan kembali model setelah uji alert.

## Workflow dan berkas submission

Root `.github/workflows/` berjalan dalam monorepo pada branch `main`. Salinan workflow di dalam folder eksperimen dan CI memakai path relatif untuk repositori publik masing-masing, yang saat ini menggunakan `master`. Folder `.workflow` merekam definisi workflow sesuai struktur rubrik. Simpan `DOCKERHUB_USERNAME` dan `DOCKERHUB_TOKEN` sebagai Actions secrets pada repositori yang akan memublikasikan image.

`_submission/SMSML_Yusuf-Saputrah/` berisi tautan dan salinan yang disiapkan untuk reviewer. Tangkapan layar lama di folder bukti mendokumentasikan versi sebelumnya. Gunakan bukti dari run baru untuk submission revisi.

Arsip `_submission/SMSML_Yusuf-Saputrah.zip` mengikuti struktur pada tab Lainnya dan memuat berkas langsung di akar ZIP. Statusnya adalah draft karena masih berisi tangkapan layar historis. Bukti yang diperbarui harus mencakup baseline MLflow lokal, dashboard dan artefak tracking remote untuk Advance, serving lokal, metrik Prometheus dan Grafana yang cocok, serta aturan dan notifikasi alert.

Nama repo eksperimen publik yang dirujuk saat ini adalah `Eksperimen_SML`. Rubrik Advance meminta `Eksperimen_SML_Yusuf-Saputrah`. Setelah nama dan tautan final tersedia, perbarui file tautan di dalam submission lalu buat ulang ZIP.

## Verifikasi lokal

Notebook menghasilkan CSV yang identik dengan skrip otomatis. Baseline, sembilan konfigurasi tuning, penyimpanan tiga artefak evaluasi, dan retraining MLflow Project berhasil dijalankan. Empat permintaan inference ke model MLflow berhasil. Prometheus lolos pemeriksaan konfigurasi. Grafana memuat 10 panel dan tiga aturan, dengan alert exporter masuk status `firing` ketika target scrape tidak tersedia.

Pengujian lokal tersebut belum memverifikasi publikasi GitHub Releases, build dan push image di GitHub Actions, tracking remote DagsHub, maupun pengiriman notifikasi Grafana.
