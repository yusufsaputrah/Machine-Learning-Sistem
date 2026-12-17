import argparse
from itertools import cycle
from time import sleep

import requests

SAMPLES = [(25.0, 50000.0), (45.0, 120000.0), (28.0, 55000.0), (40.0, 95000.0)]


def simulate_traffic(url, count, interval):
    samples = cycle(SAMPLES)
    with requests.Session() as client:
        for index in range(count):
            age, income = next(samples)
            response = client.post(url, json={"features": [age, income]}, timeout=10)
            response.raise_for_status()
            result = response.json()
            print(f"{index + 1}/{count}: prediksi={result['prediction']} latency={result['latency']:.4f}s")
            if index + 1 < count:
                sleep(interval)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Kirim sampel data ke endpoint prediksi.")
    parser.add_argument("--url", default="http://127.0.0.1:8000/predict")
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--interval", type=float, default=0.5)
    args = parser.parse_args()
    if args.count < 1 or args.interval < 0:
        parser.error("--count harus positif dan --interval harus nonnegatif.")
    try:
        simulate_traffic(args.url, args.count, args.interval)
    except requests.RequestException as error:
        parser.exit(1, f"Inference gagal: {error}\n")
