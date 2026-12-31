import os
import json
import re
import numpy as np
import pandas as pd
import requests
import lightgbm as lgb
from fastapi import FastAPI, HTTPException

app = FastAPI(title="Explainable Fraud Detection API")

MODEL = "llama3.2"
OLLAMA = os.environ.get("OLLAMA_URL", "http://localhost:11434")
THRESHOLD = 0.1684          # the flag threshold from your validation set

# loaded once when the server starts (takes about a minute)
booster = lgb.Booster(model_file="models/lightgbm.txt")
features = json.load(open("models/features.json"))
NAMES = json.load(open("models/readable_names.json"))
scores = pd.read_pickle("models/test_scores.pkl.gz").set_index("TransactionID")["lgbm_score"]
results = pd.read_csv("models/results_all_models.csv", index_col="model")
_df = pd.read_pickle("data/clean/features.pkl.gz")
data = _df[_df["split"] == "test"].set_index("TransactionID")
del _df

report_cache = {}


# ---------- helpers ----------
def risk_level(score):
    return "high" if score >= 0.5 else "medium" if score >= THRESHOLD else "low"


def get_tid(payload):
    tid = payload.get("transaction_id")
    if tid not in data.index:
        raise HTTPException(status_code=404, detail="Unknown transaction_id")
    return tid


def build_evidence(tid, k=10):
    """Score, facts and the top SHAP reasons for one transaction."""
    row = data.loc[tid]
    X = data.loc[[tid], features]
    score = float(booster.predict(X)[0])
    contrib = pd.Series(booster.predict(X, pred_contrib=True)[0][:-1], index=features)
    top = contrib.reindex(contrib.abs().sort_values(ascending=False).index)[:k]

    raising, lowering, anon_up, anon_down = [], [], 0, 0
    for f, c in top.items():
        info = NAMES[f]
        if info["kind"] == "anonymous":
            if c > 0:
                anon_up += 1
            else:
                anon_down += 1
            continue
        v = row[f]
        if pd.isna(v):
            v = "missing"
        elif isinstance(v, (int, float, np.number)):
            v = round(float(v), 2)
        else:
            v = str(v)
        item = {"name": info["name"], "value": v, "impact": round(float(abs(c)), 2)}
        (raising if c > 0 else lowering).append(item)

    return {
        "transaction_id": int(tid),
        "score": round(score, 2),
        "flagged": bool(score >= THRESHOLD),
        "facts": {
            "Amount": round(float(row["TransactionAmt"]), 2),
            "Product type": str(row["ProductCD"]),
            "Card network": str(row["card4"]),
            "Card type": str(row["card6"]),
            "Purchaser email domain": str(row["P_emaildomain"]),
            "Hour of day": int(row["hour"]),
        },
        "raising": raising, "lowering": lowering,
        "anon_up": anon_up, "anon_down": anon_down,
    }


# ---------- the language model prompt ----------
def strength(impact):
    return "strongly" if impact >= 1.0 else "moderately" if impact >= 0.4 else "slightly"


def evidence_text(ev):
    lines = ["Transaction ID: " + str(ev["transaction_id"]),
             "Fraud score: " + str(ev["score"]) + " (scale 0 to 1)",
             "Flagged for review: " + ("yes" if ev["flagged"] else "no"),
             "Background facts (NOT reasons):"]
    lines += ["- " + k + ": " + str(v) for k, v in ev["facts"].items()]
    lines.append("Signals that RAISE the risk:")
    lines += ["- " + r["name"] + ": " + str(r["value"]) + " (" + strength(r["impact"]) + ")" for r in ev["raising"]] or ["- none"]
    lines.append("Signals that LOWER the risk:")
    lines += ["- " + r["name"] + ": " + str(r["value"]) + " (" + strength(r["impact"]) + ")" for r in ev["lowering"]] or ["- none"]
    return "\n".join(lines)


def build_prompt(ev):
    action = "Review this transaction manually." if ev["flagged"] else "No action needed."
    status = "was flagged for review" if ev["flagged"] else "was not flagged for review"
    return (
        "You are writing a short fraud case note for a bank fraud analyst.\n"
        "Use ONLY the evidence below. Do not add facts, numbers, causes or guesses. "
        "Do not count signals. Do not mention anonymous signals. "
        "Do not claim the transaction is definitely fraud. "
        "The background facts are context only: never list them as reasons.\n\n"
        "EVIDENCE\n" + evidence_text(ev) + "\n\n"
        "Write the note in exactly this format, 4 to 6 sentences in total:\n"
        "Summary: This transaction has a fraud score of " + str(ev["score"]) + " and " + status + ".\n"
        "Why: <name each signal that raises the risk, then each signal that lowers it, using the strength word given. "
        "Do not describe the score as high, low or moderate.>\n"
        "Suggested action: " + action + "\n"
    )


def anon_sentence(ev):
    return ("Anonymous signals: " + str(ev["anon_up"]) + " raised the risk and " +
            str(ev["anon_down"]) + " lowered it (their meaning is not known).")

# ---------- version 3 report: code writes the Why line, the model writes one short note ----------
def side_text(items):
    if not items:
        return "none"
    return "; ".join(r["name"] + " (" + str(r["value"]) + ", " + strength(r["impact"]) + ")" for r in items)


def why_line(ev):
    return ("Raising the risk: " + side_text(ev["raising"]) + ". " +
            "Lowering the risk: " + side_text(ev["lowering"]) + ".")


def build_note_prompt(ev):
    return (
        "You are helping a bank fraud analyst.\n"
        "Below is a list of signals for one transaction. Write ONE plain-English sentence, "
        "at most 25 words, that sums them up.\n"
        "Rules: use only the signal names and strength words given. Do not add facts, numbers, "
        "causes or guesses. Do not say the transaction is fraud. Do not describe the score.\n\n"
        + why_line(ev) + "\n\nSentence:"
    )


def make_report(ev):
    action = "Review this transaction manually." if ev["flagged"] else "No action needed."
    status = "was flagged for review" if ev["flagged"] else "was not flagged for review"
    note = ask_ollama(build_note_prompt(ev), max_tokens=80).split("\n")[0].strip()
    return ("Summary: This transaction has a fraud score of " + str(ev["score"]) + " and " + status + ".\n"
            "Why: " + why_line(ev) + " " + note + "\n"
            "Suggested action: " + action + "\n" + anon_sentence(ev))

def ask_ollama(prompt, max_tokens=350):
    try:
        r = requests.post(
            OLLAMA + "/api/generate",
            json={"model": MODEL, "prompt": prompt, "stream": False,
                  "options": {"temperature": 0.2, "num_predict": max_tokens}},
            timeout=600,
        )
        r.raise_for_status()
    except requests.exceptions.ConnectionError:
        raise HTTPException(status_code=503, detail="Ollama is not running. Start the Ollama app and try again.")
    return r.json()["response"].strip()


# ---------- grounding check (simple version) ----------
FORBID = re.compile(r"\b(?:[CDVM]\d{1,3}|card[1-6]|addr[12]|id_\d+)\b")


def check_numbers(report, evidence):
    ev_nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", evidence)]
    allowed = ev_nums + [e * 100 for e in ev_nums]
    body = re.sub(r"(?m)^\s*\d+[.)]\s*", "", report)
    bad = []
    for s in re.findall(r"\d+(?:\.\d+)?", body):
        x = float(s)
        if not any(abs(x - a) <= max(0.006, 0.005 * abs(a)) for a in allowed):
            bad.append(s)
    return bad


def model_part(report):
    return report.split("\nAnonymous signals:")[0]


def check_flag(report, flagged):
    t = model_part(report).lower()
    if flagged:
        return "flagged" in t and "not flagged" not in t and "not requiring" not in t
    return "not flagged" in t

RAISE_W = re.compile(r"\b(?:rais\w*|higher|increas\w*|elevat\w*|heighten\w*)\b", re.I)
LOWER_W = re.compile(r"\b(?:lower\w*|reduc\w*|mitigat\w*|decreas\w*|offset\w*)\b", re.I)
READABLE = {v["name"].lower() for v in NAMES.values() if v["kind"] != "anonymous"}


def check_note(note, ev):
    raising = {r["name"].lower() for r in ev["raising"]}
    lowering = {r["name"].lower() for r in ev["lowering"]}
    for s in re.split(r"(?<=[.!?])\s+|;|,?\s+\b(?:but|while|whereas|although|however)\b", note, flags=re.I):
        if not s:
            continue
        low = s.lower()
        found = [n for n in READABLE if n in low]
        found = [n for n in found if not any(n != m and n in m for m in found)]
        up, down = bool(RAISE_W.search(s)), bool(LOWER_W.search(s))
        for n in found:
            if n not in raising and n not in lowering:
                return True
            if up and not down and n not in raising:
                return True
            if down and not up and n not in lowering:
                return True
    return False

def grounding(report, ev):
    problems = []
    if check_numbers(report, evidence_text(ev) + "\n" + anon_sentence(ev)):
        problems.append("a number is not in the evidence")
    if FORBID.findall(report) or re.search(r"(?i)anonymous signal \d+", report):
        problems.append("an anonymous column was named")
    if re.search(r"(?i)anonymous", model_part(report)):
        problems.append("the model discussed anonymous signals")
    if not check_flag(report, ev["flagged"]):
        problems.append("the flag wording is wrong")
    why = report.split("Why:", 1)[1].split("\nSuggested action:")[0]
    note = why.replace(why_line(ev), "").strip()
    if check_note(note, ev):
        problems.append("the note puts a signal on the wrong side")
    return {"passed": not problems, "problems": problems}

def check_signals(report, ev):
    """Every readable signal named in the report must be in the evidence, on the right side."""
    text = model_part(report)
    why = text.split("Why:", 1)[-1].split("Suggested action:")[0]
    m = re.search(r"(?i)\blow(?:er|ers|ering)\b", why)
    raise_part = why[:m.start()] if m else why
    lower_part = why[m.start():] if m else ""

    raising = {r["name"].lower() for r in ev["raising"]}
    lowering = {r["name"].lower() for r in ev["lowering"]}
    all_names = {v["name"].lower() for v in NAMES.values() if v["kind"] == "readable"}

    problems = []
    for name in all_names:
        if name in raise_part.lower() and name not in raising:
            problems.append("'" + name + "' is listed as raising the risk, but it is not in the evidence")
        if name in lower_part.lower() and name not in lowering:
            problems.append("'" + name + "' is listed as lowering the risk, but it is not in the evidence")
    return problems


# ---------- endpoints ----------
@app.get("/health")
def health():
    return {"status": "ok", "transactions_loaded": len(data)}


@app.post("/predict")
def predict(payload: dict):
    tid = get_tid(payload)
    score = float(booster.predict(data.loc[[tid], features])[0])
    return {
        "transaction_id": tid,
        "fraud_score": round(score, 4),
        "flagged": score >= THRESHOLD,
        "risk_level": risk_level(score),
    }


@app.post("/explain")
def explain(payload: dict):
    tid = get_tid(payload)
    ev = build_evidence(tid)
    return {
        "transaction_id": ev["transaction_id"],
        "fraud_score": ev["score"],
        "flagged": ev["flagged"],
        "facts": ev["facts"],
        "raising": ev["raising"],
        "lowering": ev["lowering"],
        "anonymous": {"raised": ev["anon_up"], "lowered": ev["anon_down"]},
    }

@app.post("/report")
def report(payload: dict):
    tid = get_tid(payload)
    if tid in report_cache:
        return report_cache[tid]
    ev = build_evidence(tid)
    text = make_report(ev)
    result = {
        "transaction_id": ev["transaction_id"],
        "report": text,
        "grounding": grounding(text, ev),
        "model": MODEL,
    }
    report_cache[tid] = result
    return result

@app.get("/alerts")
def alerts(min_score: float = THRESHOLD, limit: int = 20):
    selected = scores[scores >= min_score]
    top = selected.sort_values(ascending=False).head(limit)
    rows = []
    for tid, s in top.items():
        rows.append({
            "transaction_id": int(tid),
            "fraud_score": round(float(s), 4),
            "flagged": bool(s >= THRESHOLD),
            "risk_level": risk_level(float(s)),
            "amount": round(float(data.loc[tid, "TransactionAmt"]), 2),
            "product_type": str(data.loc[tid, "ProductCD"]),
        })
    return {"count": int(len(selected)), "alerts": rows}


@app.get("/metrics")
def metrics():
    return {
        "test_period": "last 20% of time",
        "models": results.round(4).reset_index().to_dict(orient="records"),
    }