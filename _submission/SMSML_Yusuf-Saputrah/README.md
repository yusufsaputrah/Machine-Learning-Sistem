# Submission Membangun Sistem Machine Learning

Yusuf Saputrah · Dicoding `yusuf1610`

- `Eksperimen_SML_Yusuf-Saputrah.txt` memuat repositori eksperimen dan Actions preprocessing.
- `Membangun_model/` memuat pelatihan baseline, tuning dengan validasi silang pada data latih, dataset hasil preprocessing, dan tautan DagsHub.
- `Workflow-CI.txt` memuat tautan repositori MLflow Project, Actions retraining, serta Docker Hub.
- `Monitoring dan Logging/` memuat model serving, Prometheus, Grafana, dan skrip inference.

Dataset contoh memiliki delapan observasi dengan holdout dua observasi. Sumber dan arti kelas masih perlu dikonfirmasi. Folder bukti dan screenshot yang sudah ada berasal dari versi sebelumnya. Arsip ini adalah draft sampai bukti versi revisi tersedia.

## Menjalankan model dan monitoring

Gunakan Python 3.12 dan jalankan perintah dari folder submission.

```bash
python -m pip install -r Membangun_model/requirements.txt -r "Monitoring dan Logging/requirements.txt"
python Membangun_model/modelling.py
python Membangun_model/modelling_tuning.py

MODEL_IMAGE=yusuf1610/sistem-ml-model:TAG_HASIL_CI docker compose -f "Monitoring dan Logging/docker-compose.yml" up --build -d
python "Monitoring dan Logging/7.Inference.py"
```

Gunakan tag dari run CI revisi. Exporter menerima `{"features":[25,50000]}` pada `POST http://127.0.0.1:8000/predict`. Dashboard **yusuf1610** ada di Grafana pada port 3000. Prometheus pada port 9090 menampilkan target `ml_model`.

Untuk meninjau run dari DagsHub, gunakan tautan pada `Membangun_model/tracking_server.txt`. Tracking dari komputer lokal memakai `MLFLOW_TRACKING_URI` serta kredensial DagsHub dalam environment. Siapkan bukti dashboard, alert, dan notifikasi dari versi yang dijalankan.
