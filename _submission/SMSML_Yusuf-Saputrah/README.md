# Membangun Sistem Machine Learning

Yusuf Saputrah · Dicoding `yusuf1610`

Kode yang diuji berasal dari commit `a637602`. Model untuk uji serving diambil dari GitHub Release untuk commit `4b420b6`. Commit `a637602` hanya mengubah README utama setelah run CI tersebut.

## Bukti versi terbaru

| Bagian | Bukti |
| --- | --- |
| Eksperimen | Tautan notebook, preprocessing, dan run Actions di `Eksperimen_SML_Yusuf-Saputrah.txt`. |
| Pelatihan | Screenshot dashboard dan artefak MLflow lokal serta hasil evaluasi di `Membangun_model/`. |
| CI | Tautan run retraining, GitHub Release, dan tag Docker Hub di `Workflow-CI.txt`. |
| Monitoring | Respons prediksi, sepuluh grafik Prometheus, dashboard Grafana, grafik tiga aturan alert, dan tampilan Active notifications di `Monitoring dan Logging/`. |

Folder `Bukti versi terbaru/` memuat keluaran API yang direkam pada 18 Desember 2026 WIB. `mlflow-local.json` mencatat run baseline dan tuning. `prometheus.json` memuat hasil kueri untuk sepuluh panel Grafana. `notifications.jsonl` memuat notifikasi yang diterima webhook lokal saat uji gangguan. Screenshot Active notifications memperlihatkan alert aktif di Grafana. Detail aturan menampilkan evaluasi saat itu, sedangkan grafik menunjukkan perubahan metrik sepanjang waktu.

## Menjalankan inference

Jalankan dari folder yang berisi README ini. Gunakan Python 3.12 dan Docker Compose.

```bash
cd "Monitoring dan Logging"
python -m pip install -r requirements.txt

model_tag=4b420b67995586093e43ae48b8fc9afc38b5f3fe
export MODEL_IMAGE="yusuf1610/sistem-ml-model:$model_tag"
docker compose up -d --build
curl -f --retry 20 --retry-all-errors http://127.0.0.1:8080/ping
python 7.Inference.py --count 10
```

Lihat target `ml_model` di Prometheus pada port 9090 dan dashboard `yusuf1610` di Grafana pada port 3000.

## Status bukti dan rubrik

Tautan kode mengarah ke monorepo publik yang menjalankan CI. Rubrik meminta repositori mandiri untuk eksperimen dan Workflow CI. Bukti MLflow di paket berasal dari tracking lokal. Bukti tracking DagsHub pada versi ini belum tersedia. Paket memuat perubahan kode dari audit berbantuan AI, sehingga kelayakan pengumpulan mengikuti ketentuan Dicoding.
