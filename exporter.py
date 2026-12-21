"""Отдаёт метрики из metrics.json на :8000/metrics (перечитывает каждые 5 с)."""
import json, time
from prometheus_client import Gauge, start_http_server

f1 = Gauge("credit_model_f1", "F1 класса bad на текущих данных")
base = Gauge("credit_model_f1_baseline", "F1 класса bad на reference")
drift = Gauge("credit_model_drifted_columns", "Число колонок с дрифтом")
fair = Gauge("credit_model_fairness", "Fairness по sex", ["metric"])

start_http_server(8000)
while True:
    try:
        with open("metrics.json") as fh:
            m = json.load(fh)
        f1.set(m["f1"]); base.set(m["f1_baseline"]); drift.set(m["drifted_columns"])
        for k, v in m["fairness"].items():
            fair.labels(metric=k).set(v)
    except (OSError, ValueError) as e:
        print("metrics.json не прочитан:", e)
    time.sleep(5)
