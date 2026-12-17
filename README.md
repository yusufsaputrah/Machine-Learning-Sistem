# Membangun Sistem Machine Learning

Proyek akhir Dicoding oleh Yusuf Saputrah (`yusuf1610`). Random Forest memprediksi kelas `0` atau `1` dari `age` dan `income`. MLflow mencatat pelatihan, FastAPI meneruskan permintaan prediksi, dan Prometheus serta Grafana memantau layanan.

## Coba prediksi

Jalankan dari root repositori dengan Docker Compose. Perintah ini memakai image dari CI.

```bash
export MODEL_IMAGE=yusuf1610/sistem-ml-model:latest
compose=Monitoring_dan_Logging/docker-compose.yml

docker compose -f "$compose" up -d --build
curl -f --retry 20 --retry-all-errors \
  http://127.0.0.1:8080/ping

curl -f -H 'Content-Type: application/json' \
  -d '{"features":[25,50000]}' \
  http://127.0.0.1:8000/predict
```

| Layanan | Alamat | Pemeriksaan |
| --- | --- | --- |
| API prediksi | [Port 8000](http://127.0.0.1:8000/docs) | `POST /predict` menerima umur dan pendapatan dalam urutan tersebut. |
| MLflow serving | [Port 8080](http://127.0.0.1:8080/ping) | `/ping` memeriksa kesiapan model. |
| Prometheus | [Port 9090](http://127.0.0.1:9090/targets) | Periksa target `ml_model`. |
| Grafana | [Port 3000](http://127.0.0.1:3000) | Buka dashboard `yusuf1610`. |

Hentikan layanan dengan `docker compose -f "$compose" down`.

## Isi proyek

- [Eksperimen dataset](Eksperimen_SML_Yusuf-Saputrah/) memuat notebook EDA, data mentah, dan skrip preprocessing.
- [Pelatihan model](Membangun_model/) memuat baseline, tuning, dan artefak evaluasi MLflow.
- [Workflow CI](Workflow-CI/) memuat MLflow Project untuk retraining.
- [Serving dan monitoring](Monitoring_dan_Logging/) memuat proxy FastAPI, konfigurasi Prometheus, dan dashboard Grafana.

## Pelatihan dan build lokal

<details>
<summary>Siapkan data dan latih model</summary>

Gunakan Python 3.12 dari root repositori.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r Membangun_model/requirements.txt
python -m pip install -r Monitoring_dan_Logging/requirements.txt

experiment=Eksperimen_SML_Yusuf-Saputrah/preprocessing
python "$experiment/automate_Yusuf-Saputrah.py"

dataset_dir="$experiment/dataset_preprocessing"
dataset="$dataset_dir/dataset_preprocessing.csv"
cp "$dataset" Membangun_model/
cp "$dataset" Workflow-CI/MLProject/dataset_preprocessing/

mkdir -p .mlflow-local
export MLFLOW_TRACKING_URI="file://$PWD/.mlflow-local"
python Membangun_model/modelling.py
python Membangun_model/modelling_tuning.py
```

Baseline menggunakan MLflow autologging. Tuning menguji sembilan kombinasi parameter lewat validasi silang, lalu mengevaluasi konfigurasi terpilih pada set uji. Dataset contoh berisi delapan observasi dan hanya dua di antaranya ada di set uji, sehingga hasilnya dipakai untuk memeriksa alur.

Untuk tracking remote, gunakan URI dan variabel lingkungan yang tercantum di [tracking_server.txt](Membangun_model/tracking_server.txt).

</details>

<details>
<summary>Bangun image dari model lokal</summary>

Aktifkan environment Python dan siapkan data dengan langkah sebelumnya.

```bash
export MLFLOW_TRACKING_URI="file://$PWD/.mlflow-local"
export MODEL_RUN_ID_FILE="$PWD/.mlflow-local/run_id.txt"

mlflow run Workflow-CI/MLProject --env-manager=local
run_id="$(cat "$MODEL_RUN_ID_FILE")"
mlflow models build-docker \
  -m "runs:/$run_id/model" \
  -n sistem-ml-model:latest --env-manager=local
```

Di bagian **Coba prediksi**, gunakan `MODEL_IMAGE=sistem-ml-model:latest` untuk menjalankan image lokal.

</details>

## Hasil CI

- [Preprocessing](https://github.com/yusufsaputrah/Machine-Learning-Sistem/actions/runs/50104803329) berhasil meregenerasi CSV dan memeriksa tiga salinan dataset.
- [Retraining dan build Docker](https://github.com/yusufsaputrah/Machine-Learning-Sistem/actions/runs/50105614843) lulus smoke test prediksi dan memublikasikan image ke Docker Hub.
- [GitHub Release](https://github.com/yusufsaputrah/Machine-Learning-Sistem/releases/tag/model-4b420b67995586093e43ae48b8fc9afc38b5f3fe) menyediakan arsip model dan konfigurasi dependensinya.

Folder [submission](_submission/SMSML_Yusuf-Saputrah/) masih berupa draft. Tangkapan layar berasal dari versi sebelumnya, dan tautan repo eksperimen serta CI masih perlu disamakan dengan versi yang akan dikirim.
