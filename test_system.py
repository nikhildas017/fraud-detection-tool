# test_system.py - functional, API and performance tests for the fraud detection API
import sys, time, csv, statistics
import requests

BASE = "http://127.0.0.1:8000"
FLAGGED = int(sys.argv[1]) if len(sys.argv) > 1 else 3572125      # a transaction the model flags
NOT_FLAGGED = int(sys.argv[2]) if len(sys.argv) > 2 else None     # optional: a transaction it does not flag
rows = []


def record(area, name, expected, actual, ok, ms=""):
    rows.append({"area": area, "test": name, "expected": expected, "actual": actual,
                 "result": "PASS" if ok else "FAIL", "ms": ms})
    print(("PASS  " if ok else "FAIL  ") + area + " | " + name + " | " + str(actual))


def call(method, path, body=None, raw=None):
    t = time.perf_counter()
    if method == "GET":
        r = requests.get(BASE + path, timeout=300)
    elif raw is not None:
        r = requests.post(BASE + path, data=raw, headers={"Content-Type": "application/json"}, timeout=300)
    else:
        r = requests.post(BASE + path, json=body, timeout=300)
    return r, round((time.perf_counter() - t) * 1000)


# ---------- 0. Is the API up? ----------
try:
    r, ms = call("GET", "/health")
except requests.exceptions.ConnectionError:
    sys.exit("The API is not reachable at " + BASE + ". Start it with: docker compose up")
record("API", "GET /health", "200", r.status_code, r.status_code == 200, ms)

# ---------- 1. Find a not-flagged transaction if none was given ----------
if NOT_FLAGGED is None:
    r, _ = call("GET", "/alerts?min_score=0&limit=200000")
    if r.status_code == 200:
        alerts = r.json().get("alerts", [])
        if alerts and not alerts[-1].get("flagged", True):
            NOT_FLAGGED = alerts[-1]["transaction_id"]

# ---------- 2. Functional tests ----------
r, ms = call("POST", "/predict", {"transaction_id": FLAGGED})
d = r.json() if r.status_code == 200 else {}
record("Functional", "predict a flagged transaction " + str(FLAGGED), "200, flagged=True, score 0 to 1",
       str(r.status_code) + ", flagged=" + str(d.get("flagged")) + ", score=" + str(d.get("fraud_score")),
       r.status_code == 200 and d.get("flagged") is True and 0 <= d.get("fraud_score", -1) <= 1, ms)

if NOT_FLAGGED is not None:
    r, ms = call("POST", "/predict", {"transaction_id": NOT_FLAGGED})
    d = r.json() if r.status_code == 200 else {}
    record("Functional", "predict a not-flagged transaction " + str(NOT_FLAGGED), "200, flagged=False",
           str(r.status_code) + ", flagged=" + str(d.get("flagged")) + ", score=" + str(d.get("fraud_score")),
           r.status_code == 200 and d.get("flagged") is False, ms)
else:
    print("SKIP  not-flagged test: run again as  python test_system.py " + str(FLAGGED) + " <a not-flagged id>")

r, ms = call("POST", "/explain", {"transaction_id": FLAGGED})
d = r.json() if r.status_code == 200 else {}
need = ["raising", "lowering", "anonymous"]
record("Functional", "explain returns reasons", "200 with raising, lowering, anonymous",
       str(r.status_code) + ", keys=" + ",".join(sorted(d.keys())),
       r.status_code == 200 and all(k in d for k in need), ms)

r, ms = call("POST", "/report", {"transaction_id": FLAGGED})
d = r.json() if r.status_code == 200 else {}
g = d.get("grounding", {})
record("Functional", "report has the right format", "Summary / Why / Suggested action / Anonymous signals",
       str(r.status_code),
       r.status_code == 200 and all(x in d.get("report", "") for x in ["Summary:", "Why:", "Suggested action:", "Anonymous signals:"]), ms)
record("Functional", "report passes the grounding check", "passed=True",
       "passed=" + str(g.get("passed")) + " " + str(g.get("problems")), g.get("passed") is True, ms)

r, ms = call("GET", "/alerts?min_score=0.9&limit=5")
a = r.json().get("alerts", []) if r.status_code == 200 else []
scores = [x["fraud_score"] for x in a]
record("Functional", "alerts are sorted, highest first, and respect the limit", "5 rows, descending",
       str(len(a)) + " rows", r.status_code == 200 and len(a) == 5 and scores == sorted(scores, reverse=True), ms)

r, ms = call("GET", "/metrics")
record("Functional", "metrics lists the models", "200 with models", str(r.status_code),
       r.status_code == 200 and "models" in r.json(), ms)

# ---------- 3. API error handling (a good API refuses bad input with a 4xx code) ----------
r, ms = call("POST", "/predict", {"transaction_id": 1})
record("API", "unknown transaction id", "4xx", r.status_code, 400 <= r.status_code < 500, ms)
r, ms = call("POST", "/predict", {})
record("API", "empty body", "4xx", r.status_code, 400 <= r.status_code < 500, ms)
r, ms = call("POST", "/predict", {"transaction_id": "abc"})
record("API", "id is text, not a number", "4xx", r.status_code, 400 <= r.status_code < 500, ms)
r, ms = call("POST", "/predict", raw="this is not json")
record("API", "body is not valid JSON", "4xx", r.status_code, 400 <= r.status_code < 500, ms)
r, ms = call("POST", "/health", {})
record("API", "wrong method on /health", "405", r.status_code, r.status_code == 405, ms)

# ---------- 4. Performance ----------
r, _ = call("GET", "/alerts?min_score=0&limit=30")
ids = [x["transaction_id"] for x in r.json()["alerts"]]


def timing(label, path, id_list):
    times = []
    for tid in id_list:
        resp, ms = call("POST", path, {"transaction_id": tid})
        if resp.status_code == 200:
            times.append(ms)
    if not times:
        record("Performance", label, "timings", "no successful calls", False)
        return
    times.sort()
    p95 = times[min(len(times) - 1, int(0.95 * len(times)))]
    text = "n=" + str(len(times)) + ", median=" + str(round(statistics.median(times))) + " ms, p95=" + str(p95) + " ms, max=" + str(times[-1]) + " ms"
    record("Performance", label, "timings", text, True, round(statistics.median(times)))


timing("POST /predict", "/predict", ids[:20])
timing("POST /explain", "/explain", ids[:20])
timing("POST /report (new reports, includes Ollama)", "/report", ids[20:25])

# ---------- 5. Save and summarise ----------
with open("test_results.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["area", "test", "expected", "actual", "result", "ms"])
    w.writeheader()
    w.writerows(rows)
passed = sum(1 for x in rows if x["result"] == "PASS")
print("\n" + str(passed) + " of " + str(len(rows)) + " tests passed. Saved test_results.csv")

print("""
UI TESTING (do these by hand in the app at http://localhost:8501, note PASS or FAIL for each):
 1. Alerts screen loads and shows the three metric tiles and a table
 2. Changing the minimum-score slider and the 'How many to list' box changes the table
 3. Transaction detail opens for a transaction from the table and shows facts, score and the reasons chart
 4. 'Generate report' shows a report with a green grounding box
 5. Case report screen works for a not-flagged transaction ('No action needed')
 6. Typing a wrong transaction id shows an error message, not a crash
""")