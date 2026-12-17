import logging
import os
from time import perf_counter

import requests
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from prometheus_client import Counter, Gauge, Histogram, make_asgi_app

app = FastAPI(title="ML Model API")
app.mount("/metrics", make_asgi_app())
logger = logging.getLogger("uvicorn.error")
MODEL_URL = os.environ.get("MLFLOW_MODEL_URL", "http://127.0.0.1:8080").rstrip("/")

REQUESTS = Counter("inference_requests", "Prediction requests", ["status"])
FAILURES = Counter("inference_upstream_errors", "MLflow scoring failures")
ACTIVE = Gauge("inference_active_requests", "Prediction requests in progress")
LATENCY = Histogram("inference_duration_seconds", "End-to-end prediction duration")
UPSTREAM_LATENCY = Histogram("inference_upstream_duration_seconds", "MLflow round-trip duration")
PREDICTIONS = Counter("inference_predictions", "Successful predictions by class", ["class"])
AGE = Histogram("inference_input_age", "Age of accepted predictions", buckets=(20, 30, 40, 50, 65, 100))
INCOME = Histogram(
    "inference_input_income", "Income of accepted predictions",
    buckets=(20000, 40000, 60000, 80000, 100000, 150000, 200000),
)


class PredictRequest(BaseModel):
    features: list[float]


@app.middleware("http")
async def observe_predictions(request, call_next):
    if request.method != "POST" or request.url.path != "/predict":
        return await call_next(request)
    status = "500"
    with ACTIVE.track_inprogress(), LATENCY.time():
        try:
            response = await call_next(request)
            status = str(response.status_code)
            return response
        finally:
            REQUESTS.labels(status=status).inc()


@app.post("/predict")
def predict(request: PredictRequest):
    if len(request.features) != 2:
        raise HTTPException(status_code=422, detail="Masukkan tepat dua fitur dalam urutan umur dan pendapatan.")
    age, income = request.features
    if not (1 <= age <= 120 and 0 <= income < float("inf")):
        raise HTTPException(status_code=422, detail="Masukkan umur 1–120 dan pendapatan nonnegatif yang berhingga.")

    payload = {"dataframe_split": {"columns": ["age", "income"], "data": [[age, income]]}}
    started = perf_counter()
    try:
        with UPSTREAM_LATENCY.time():
            response = requests.post(f"{MODEL_URL}/invocations", json=payload, timeout=5)
            response.raise_for_status()
            prediction, = response.json()["predictions"]
            if prediction not in (0, 1):
                raise ValueError("MLflow returned an unknown class")
    except (requests.RequestException, KeyError, TypeError, ValueError) as error:
        FAILURES.inc()
        logger.warning("MLflow scoring failed (%s)", type(error).__name__)
        raise HTTPException(status_code=502, detail="MLflow gagal menjalankan prediksi.") from error

    PREDICTIONS.labels(str(prediction)).inc()
    AGE.observe(age)
    INCOME.observe(income)
    return {"prediction": int(prediction), "latency": perf_counter() - started}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
