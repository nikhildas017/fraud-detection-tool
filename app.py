import os
import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="Fraud Case Review", layout="wide")
API = os.environ.get("API_URL", "http://127.0.0.1:8000")


# ---------- data access: calls to the real API ----------
def call(method, path, **kwargs):
    timeout = kwargs.pop("timeout", 30)
    try:
        r = requests.request(method, API + path, timeout=timeout, **kwargs)
    except requests.exceptions.ConnectionError:
        st.error("Cannot reach the API at " + API + ". Start it with uvicorn, then refresh this page.")
        st.stop()
    if r.status_code != 200:
        st.error("API error " + str(r.status_code) + ": " + r.text)
        st.stop()
    return r.json()


def get_alerts(min_score, limit):                  # GET /alerts
    res = call("GET", "/alerts", params={"min_score": min_score, "limit": limit})
    rows = [{
        "Transaction ID": a["transaction_id"],
        "Fraud score": a["fraud_score"],
        "Risk": a["risk_level"],
        "Flagged": "yes" if a["flagged"] else "no",
        "Amount": a["amount"],
        "Product": a["product_type"],
    } for a in res["alerts"]]
    return res["count"], rows


def get_explanation(tid):                          # POST /predict and /explain
    pred = call("POST", "/predict", json={"transaction_id": tid})
    exp = call("POST", "/explain", json={"transaction_id": tid})
    return {
        "score": pred["fraud_score"], "risk": pred["risk_level"], "flagged": pred["flagged"],
        "facts": exp["facts"], "raising": exp["raising"], "lowering": exp["lowering"],
        "anon_up": exp["anonymous"]["raised"], "anon_down": exp["anonymous"]["lowered"],
        "raw": exp,
    }


def get_report(tid):                               # POST /report
    with st.spinner("Writing the report with the local model (this can take up to a minute)..."):
        res = call("POST", "/report", json={"transaction_id": tid}, timeout=600)
    return {"report": res["report"], "passed": res["grounding"]["passed"],
            "problems": res["grounding"]["problems"], "model": res["model"]}


def get_metrics():                                 # GET /metrics
    res = call("GET", "/metrics")
    row = next(m for m in res["models"] if m["model"] == "LightGBM")
    return {"PR-AUC": format(row["PR-AUC"], ".3f"),
            "Recall@1%FPR": format(row["Recall@1%FPR"], ".3f"),
            "period": res["test_period"]}


# ---------- navigation ----------
PAGES = ["Alerts", "Transaction detail", "Case report"]


def go(page, tid=None):
    st.session_state["page"] = page
    if tid is not None:
        st.session_state["tid"] = tid


def open_by_id():                                  # runs when the sidebar form is submitted
    text = st.session_state.get("id_text", "").strip()
    st.session_state["id_error"] = ""
    if not text:
        st.session_state["id_error"] = "Type a transaction ID first."
        return
    if not text.isdigit():
        st.session_state["id_error"] = "A transaction ID is a whole number, for example 3518831."
        return
    tid = int(text)
    try:
        r = requests.post(API + "/predict", json={"transaction_id": tid}, timeout=30)
    except requests.exceptions.ConnectionError:
        st.session_state["id_error"] = "Cannot reach the API at " + API + "."
        return
    if r.status_code == 404:
        st.session_state["id_error"] = "Transaction " + str(tid) + " was not found in the test-period data."
        return
    if r.status_code != 200:
        st.session_state["id_error"] = "API error " + str(r.status_code) + ": " + r.text
        return
    go("Transaction detail", tid)


# ---------- screen 1: alerts ----------
def page_alerts():
    st.title("Alerts")
    m = get_metrics()
    c1, c2, c3 = st.columns(3)
    c1.metric("PR-AUC (test)", m["PR-AUC"])
    c2.metric("Recall at 1% false alarms", m["Recall@1%FPR"])
    c3.metric("Test period", m["period"])

    s1, s2 = st.columns([3, 1])
    min_score = s1.slider("Show transactions with a fraud score of at least", 0.0, 1.0, 0.17, 0.01)
    limit = s2.number_input("How many to list", min_value=5, max_value=100, value=20, step=5)

    count, rows = get_alerts(min_score, int(limit))
    st.caption(str(count) + " transactions in the test period are at or above this score. Showing the top " + str(len(rows)) + ".")
    if not rows:
        st.info("No transactions at or above this score.")
        return
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    tid = st.selectbox("Choose a transaction", [r["Transaction ID"] for r in rows])
    st.button("Open details", on_click=go, args=("Transaction detail", tid))


# ---------- screen 2: transaction detail ----------
def page_detail():
    tid = st.session_state.get("tid")
    if tid is None:
        st.info("Choose a transaction on the Alerts screen first.")
        return
    ex = get_explanation(tid)
    st.title("Transaction " + str(tid))

    left, mid, right = st.columns([1, 1, 2])
    with left:
        st.subheader("Facts")
        facts = pd.DataFrame({"Value": [str(v) for v in ex["facts"].values()]}, index=list(ex["facts"].keys()))
        st.table(facts)
    with mid:
        st.subheader("Score")
        st.metric("Fraud score", ex["score"])
        st.markdown("**Risk level:** " + ex["risk"].upper())
        st.markdown("**Flagged for review:** " + ("yes" if ex["flagged"] else "no"))
    with right:
        st.subheader("Why this score")
        rows = []
        for r in ex["raising"]:
            rows.append({"Signal": r["name"] + ": " + str(r["value"]), "Raises risk": r["impact"], "Lowers risk": 0.0})
        for r in ex["lowering"]:
            rows.append({"Signal": r["name"] + ": " + str(r["value"]), "Raises risk": 0.0, "Lowers risk": r["impact"]})
        if rows:
            st.bar_chart(pd.DataFrame(rows).set_index("Signal"), color=["#C0392B", "#2E6DA4"])
        else:
            st.caption("No readable signals among the top reasons.")
        st.caption(str(ex["anon_up"]) + " anonymous signals raised the risk and " +
                   str(ex["anon_down"]) + " lowered it (their meaning is not known).")

    with st.expander("Technical details: API response from /explain"):
        st.json(ex["raw"])

    st.button("Generate report", on_click=go, args=("Case report",))


# ---------- screen 3: case report ----------
def page_report():
    tid = st.session_state.get("tid")
    if tid is None:
        st.info("Choose a transaction on the Alerts screen first.")
        return
    rep = get_report(tid)
    st.title("Case report: transaction " + str(tid))
    st.caption("Written by the local model " + rep["model"])

    if rep["passed"]:
        st.success("Grounding check: passed")
        st.markdown(rep["report"].replace("\n", "  \n"))
    else:
        st.error("Grounding check: failed (" + "; ".join(rep["problems"]) + ")")
        st.warning("The draft report is hidden because it did not pass the check. See the reasons on the detail screen.")
        with st.expander("Show the draft report anyway"):
            st.markdown(rep["report"].replace("\n", "  \n"))

    decisions = st.session_state.setdefault("decisions", {})
    b1, b2 = st.columns(2)
    if b1.button("Confirm fraud"):
        decisions[tid] = "confirmed as fraud"
    if b2.button("Dismiss"):
        decisions[tid] = "dismissed"
    if tid in decisions:
        st.info("Decision recorded: " + decisions[tid])


# ---------- main ----------
st.session_state.setdefault("page", PAGES[0])
st.sidebar.title("Fraud Case Review")
st.sidebar.radio("Screen", PAGES, key="page")
with st.sidebar.form("open_by_id_form"):
    st.text_input("Open a transaction by ID", key="id_text", placeholder="for example 3518831")
    st.form_submit_button("Open", on_click=open_by_id)
if st.session_state.get("id_error"):
    st.sidebar.warning(st.session_state["id_error"])
st.sidebar.caption("Connected to the API at " + API)

{"Alerts": page_alerts, "Transaction detail": page_detail, "Case report": page_report}[st.session_state["page"]]()