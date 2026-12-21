"""
Check the running Docker stack from the outside: page -> PHP -> Flask -> model.

Usage: docker compose up --build -d --wait, then python tests/e2e/check_stack.py [address]
"""

import json
import sys
import urllib.error
import urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"
failures = 0


def call(path, body=None):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(BASE + path, data, {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.status, response.read().decode()
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode()


def check(name, passed, got):
    global failures
    failures += not passed
    print("ok  " if passed else "FAIL", name, "" if passed else f"-> got {got}")


status, page = call("/")
check("the page opens", status == 200 and "<app-root" in page, status)

status, body = call("/api/health")
health = json.loads(body)
check("PHP and Flask both answer", "PHP" in health.get("gateway", "") and health.get("server") == "Flask", body)

examples = {e["id"]: {**e["data"], "discharge_disposition_id": "1"} for e in json.loads(call("/api/presets")[1])}
for name in ("low", "uncertain", "high"):
    status, body = call("/api/triage", {"patient": examples[name]})
    check(f"example patient '{name}' gets result '{name}'", json.loads(body).get("result") == name, body)

status, body = call("/api/triage", {"patient": {**examples["low"], "time_in_hospital": 99}})
check("99 days in hospital is rejected", status == 422, status)

sys.exit(1 if failures else 0)
