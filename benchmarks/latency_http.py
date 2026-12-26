"""Mede a latência do POST /predict, uma requisição por vez.

Uso: python benchmarks/latency_http.py --label docker-sklearn
"""

import argparse
import json
import platform
import time
from http.client import HTTPConnection
from urllib.parse import urlsplit

import numpy as np

from triage.config import REPORTS_DIR
from triage.data import load_splits

HEADERS = {"Content-Type": "application/json"}


def send(connection: HTTPConnection, body: bytes) -> float:
    """Envia uma requisição e devolve o tempo até o fim da resposta, em ms.

    Raises:
        RuntimeError: Se a API não responder 200, para não medir erros como sucesso.
    """
    start = time.perf_counter()
    connection.request("POST", "/predict", body=body, headers=HEADERS)
    response = connection.getresponse()
    content = response.read()
    elapsed = (time.perf_counter() - start) * 1000
    if response.status != 200:
        raise RuntimeError(f"HTTP {response.status}: {content[:200]!r}")
    return elapsed


def main() -> None:
    """Aquece a API, mede as requisições e salva o resumo em ``reports/``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--requests", type=int, default=1000)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--label", required=True, help="identifica o cenário no relatório")
    args = parser.parse_args()

    _, test = load_splits()
    bodies = [json.dumps({"text": text}).encode() for text in test["text"]]
    connection = HTTPConnection(urlsplit(args.url).netloc, timeout=30)
    for i in range(args.warmup):
        send(connection, bodies[i % len(bodies)])
    times = [send(connection, bodies[i % len(bodies)]) for i in range(args.requests)]
    connection.close()

    p50, p95, p99 = np.percentile(times, [50, 95, 99])
    result = {
        "label": args.label,
        "requests": args.requests,
        "warmup": args.warmup,
        "mean_ms": round(float(np.mean(times)), 3),
        "p50_ms": round(float(p50), 3),
        "p95_ms": round(float(p95), 3),
        "p99_ms": round(float(p99), 3),
        "client_platform": platform.platform(),
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    path = REPORTS_DIR / f"latency_{args.label}.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(result, indent=2))
    print(f"Salvo em {path}")


if __name__ == "__main__":
    main()
