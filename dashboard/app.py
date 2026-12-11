"""NetSentinel monitoring dashboard (Streamlit).  Run:  streamlit run dashboard/app.py"""
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import altair as alt
import pandas as pd
import requests
import streamlit as st

from netsentinel.config import API_URL
from netsentinel.data import FLOW_FEATURES, sample_flow, sample_log_window

st.set_page_config(page_title="NetSentinel", page_icon="🛡️", layout="wide")

SEV_COLORS = {"high": "#ef4444", "medium": "#f59e0b", "low": "#3b82f6", "normal": "#22c55e"}
SEV_SCALE = alt.Scale(domain=list(SEV_COLORS), range=list(SEV_COLORS.values()))
st.markdown("""<style>
.block-container{padding-top:1.6rem;max-width:1250px}
.ns-card{background:#111a2b;border:1px solid #1f2d46;border-radius:14px;padding:16px 20px}
.ns-kpi{font-size:2.1rem;font-weight:700;line-height:1.1}.ns-label{color:#8ea3c2;font-size:.82rem;text-transform:uppercase;letter-spacing:.06em}
.ns-verdict{border-radius:14px;padding:16px 22px;font-size:1.15rem;font-weight:600;margin:.4rem 0 1rem}
.ns-ok{background:#0f2a1d;border:1px solid #1f6f43;color:#7ee2a8}.ns-bad{background:#34131a;border:1px solid #9b2c3a;color:#ff9aa6}
.ns-pill{display:inline-block;padding:2px 10px;border-radius:999px;font-size:.78rem;font-weight:700;color:#fff}
.ns-banner{background:#2a2410;border:1px solid #6b5a14;color:#f3d77a;border-radius:10px;padding:8px 12px;font-size:.82rem}
</style>""", unsafe_allow_html=True)


# ----------------------------------------------------------------------------- API helpers
def call(method, path, **kw):
    try:
        r = requests.request(method, f"{API_URL}{path}", timeout=30, **kw)
    except requests.RequestException:
        st.error(f"Cannot reach the NetSentinel API at **{API_URL}**.")
        st.code("python run.py          # starts API + dashboard together\n"
                "uvicorn netsentinel.api:app --port 8000   # or just the API", language="bash")
        st.stop()
    if r.status_code >= 400:
        st.error(f"API error {r.status_code}: {r.json().get('detail', r.text)}")
        return None
    return r.json()


def pill(sev):
    return f"<span class='ns-pill' style='background:{SEV_COLORS.get(sev, '#64748b')}'>{sev.upper()}</span>"


def kpi(col, label, value, color="#e5edf8"):
    col.markdown(f"<div class='ns-card'><div class='ns-label'>{label}</div>"
                 f"<div class='ns-kpi' style='color:{color}'>{value}</div></div>", unsafe_allow_html=True)


def verdict(is_anom, severity, text):
    cls, icon = ("ns-bad", "🚨") if is_anom else ("ns-ok", "✅")
    st.markdown(f"<div class='ns-verdict {cls}'>{icon} {text} &nbsp; {pill(severity) if is_anom else ''}</div>", unsafe_allow_html=True)


health = call("GET", "/health")

# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("## 🛡️ NetSentinel")
    st.caption("Intelligent Threat Detection. Smarter Network Security.")
    page = st.radio("Navigate", ["Overview", "Live analyzer", "Traffic simulator", "Alerts", "Model performance", "About"],
                    label_visibility="collapsed")
    st.divider()
    st.markdown(f"<span style='color:#22c55e'>●</span> API online · v{health['version']}", unsafe_allow_html=True)
    if health["data_source"] == "synthetic":
        st.markdown("<div class='ns-banner'>⚠️ Models are trained on <b>synthetic demo data</b>. "
                    "Metrics show the pipeline works, not real-world accuracy.</div>", unsafe_allow_html=True)

# ----------------------------------------------------------------------------- Overview
if page == "Overview":
    st.title("Security overview")
    stats, alerts = call("GET", "/stats"), call("GET", "/alerts", params={"limit": 1000})
    c = st.columns(4)
    kpi(c[0], "Total alerts", stats["total"])
    kpi(c[1], "Last 24 hours", stats["last_24h"])
    kpi(c[2], "Unacknowledged", stats["unacknowledged"], "#f59e0b" if stats["unacknowledged"] else "#e5edf8")
    kpi(c[3], "High severity", stats["by_severity"].get("high", 0), "#ef4444" if stats["by_severity"].get("high") else "#e5edf8")
    st.write("")
    if not alerts:
        st.info("No alerts yet. Open **Traffic simulator** to generate activity, or **Live analyzer** to test a log window or flow.")
    else:
        df = pd.DataFrame(alerts); df["ts"] = pd.to_datetime(df["ts"])
        l, r = st.columns([2, 1])
        with l:
            st.subheader("Alerts over time (UTC)")
            span = df.ts.max() - df.ts.min()
            unit = "yearmonthdatehoursminutes" if span < pd.Timedelta(hours=6) else "yearmonthdatehours"
            st.altair_chart(alt.Chart(df).mark_bar().encode(
                x=alt.X(f"{unit}(ts):T", title=None), y=alt.Y("count():Q", title="alerts"),
                color=alt.Color("severity:N", scale=SEV_SCALE, legend=alt.Legend(title=None, orient="top")),
                tooltip=["severity", "count()"]).properties(height=280), width="stretch")
        with r:
            st.subheader("By severity")
            sev = df.groupby("severity").size().reset_index(name="n")
            st.altair_chart(alt.Chart(sev).mark_arc(innerRadius=60).encode(
                theta="n:Q", color=alt.Color("severity:N", scale=SEV_SCALE, legend=alt.Legend(title=None, orient="bottom")),
                tooltip=["severity", "n"]).properties(height=280), width="stretch")
        st.subheader("Most recent alerts")
        st.dataframe(df.head(8)[["id", "ts", "kind", "severity", "summary", "acknowledged"]], hide_index=True, width="stretch")

# ----------------------------------------------------------------------------- Live analyzer
elif page == "Live analyzer":
    st.title("Live analyzer")
    st.caption("Paste your own data or load an example, then run detection.")
    tab_log, tab_flow = st.tabs(["📜 Log window", "🌐 Network flow"])

    LOG_EXAMPLES = {"Normal activity": "normal", "SSH brute force": "brute_force",
                    "Privilege escalation": "priv_esc", "Malware persistence": "malware"}

    def load_log():
        kind = LOG_EXAMPLES[st.session_state.log_example]
        st.session_state.log_text = "\n".join(sample_log_window(kind, seed=random.randrange(10**6), n=12))

    def load_flow():
        kind = st.session_state.flow_example
        for k, v in sample_flow(kind, seed=random.randrange(10**6)).items():
            st.session_state[f"flow_{k}"] = float(v)

    if "log_text" not in st.session_state:
        st.session_state.log_text = "\n".join(sample_log_window("normal", seed=1, n=12))
    if "flow_duration" not in st.session_state:
        for k, v in sample_flow("benign", seed=1).items(): st.session_state[f"flow_{k}"] = float(v)

    with tab_log:
        a, b = st.columns([3, 1])
        a.selectbox("Example", list(LOG_EXAMPLES), key="log_example")
        b.write(""); b.write(""); b.button("Load example", on_click=load_log, key="load_log", width="stretch")
        st.text_area("Log lines (one per line, oldest first, message text only)", key="log_text", height=250)
        save = st.checkbox("Save an alert if anomalous", value=True, key="save_log")
        if st.button("Analyze log window", type="primary"):
            lines = [x for x in st.session_state.log_text.splitlines() if x.strip()]
            res = call("POST", "/detect/log", json={"messages": lines, "store_alert": save, "source": "dashboard"}) if lines else None
            if res:
                why = {"model": "unusual event sequence", "burst": "repeated-event burst", "model+burst": "unusual sequence and repeated burst"}
                verdict(res["is_anomaly"], res["severity"], f"Anomalous activity detected — {why[res['reason']]}" if res["is_anomaly"]
                        else "Normal activity — nothing suspicious")
                m = st.columns(3)
                kpi(m[0], "Sequence anomaly score", f"{res['score']:.2f} <span style='font-size:1rem;color:#8ea3c2'>/ {res['threshold']:.2f}</span>")
                kpi(m[1], "Max repeats of one event", f"{res['burst']} <span style='font-size:1rem;color:#8ea3c2'>/ {res['burst_threshold']}</span>")
                kpi(m[2], "Unseen templates", res["n_unseen_templates"])
                st.write("")
                ldf = pd.DataFrame(res["lines"])
                ldf["flag"] = ldf["flagged"].map({True: "🚩", False: ""})
                st.dataframe(ldf[["flag", "message", "surprise", "template"]], hide_index=True, width="stretch",
                             column_config={"flag": st.column_config.TextColumn("", width="small"),
                                            "surprise": st.column_config.ProgressColumn("Surprise", min_value=0, max_value=max(5.0, float(ldf.surprise.max())), format="%.2f"),
                                            "template": "Parsed template (Drain3)"})
                st.caption("Surprise = how unexpected an event is given the lines around it. 🚩 marks the events driving the alert.")

    with tab_flow:
        a, b = st.columns([3, 1])
        a.selectbox("Example", ["benign", "dos", "portscan", "bruteforce"], key="flow_example")
        b.write(""); b.write(""); b.button("Load example", on_click=load_flow, key="load_flow", width="stretch")
        cols = st.columns(3)
        for i, f in enumerate(FLOW_FEATURES):
            cols[i % 3].number_input(f, min_value=0.0, key=f"flow_{f}", format="%.4f", step=None)
        savef = st.checkbox("Save an alert if anomalous", value=True, key="save_flow")
        if st.button("Analyze flow", type="primary"):
            res = call("POST", "/detect/flow", json={"features": {f: st.session_state[f"flow_{f}"] for f in FLOW_FEATURES},
                                                      "store_alert": savef, "source": "dashboard"})
            if res:
                verdict(res["is_anomaly"], res["severity"], "Suspicious flow — likely attack traffic" if res["is_anomaly"] else "Benign-looking flow")
                st.progress(min(res["probability"], 1.0), text=f"Attack probability {res['probability']:.1%}  (alert threshold {res['threshold']:.1%})")
                st.markdown("**Most unusual features** (standardised vs. training data)")
                st.dataframe(pd.DataFrame(res["top_features"]), hide_index=True, width="stretch")

# ----------------------------------------------------------------------------- Traffic simulator
elif page == "Traffic simulator":
    st.title("Traffic simulator")
    st.caption("Streams generated flows and log windows through the live API, so you can watch alerts appear and see how detection holds up.")
    c = st.columns(3)
    n_flow = c[0].slider("Network flows", 10, 300, 100, 10)
    n_log = c[1].slider("Log windows", 5, 80, 25, 5)
    share = c[2].slider("Attack share", 0, 60, 25, 5, format="%d%%") / 100
    save = st.checkbox("Save alerts to the database", value=True)
    if st.button("▶ Run simulation", type="primary"):
        rng, base = random.Random(time.time_ns()), random.randrange(10**8)
        jobs = [("flow", rng.choice(["dos", "portscan", "bruteforce"]) if rng.random() < share else "benign") for _ in range(n_flow)] + \
               [("log", rng.choice(["brute_force", "priv_esc", "malware"]) if rng.random() < share else "normal") for _ in range(n_log)]
        rng.shuffle(jobs)
        prog, rows, sess = st.progress(0.0, text="Starting…"), [], requests.Session()
        for i, (typ, kind) in enumerate(jobs):
            attack = kind not in ("benign", "normal")
            if typ == "flow":
                body = {"features": sample_flow(kind, seed=base + i, hard=attack and rng.random() < 0.45), "store_alert": save, "source": "simulator"}
                r = sess.post(f"{API_URL}/detect/flow", json=body, timeout=30).json()
            else:
                r = sess.post(f"{API_URL}/detect/log", json={"messages": sample_log_window(kind, seed=base + i), "store_alert": save, "source": "simulator"}, timeout=30).json()
            rows.append({"type": typ, "truth": kind, "attack": attack, "flagged": r["is_anomaly"]})
            if i % 5 == 0 or i == len(jobs) - 1: prog.progress((i + 1) / len(jobs), text=f"Processed {i + 1}/{len(jobs)} events")
        df = pd.DataFrame(rows)
        tp, fn = int((df.attack & df.flagged).sum()), int((df.attack & ~df.flagged).sum())
        fp, tn = int((~df.attack & df.flagged).sum()), int((~df.attack & ~df.flagged).sum())
        m = st.columns(4)
        kpi(m[0], "Attacks caught", f"{tp}/{tp + fn}", "#22c55e"); kpi(m[1], "Attacks missed", fn, "#f59e0b" if fn else "#e5edf8")
        kpi(m[2], "False alarms", fp, "#ef4444" if fp else "#e5edf8"); kpi(m[3], "Alerts created", int(df.flagged.sum()) if save else 0)
        st.write("")
        by = df.groupby(["type", "truth"]).agg(events=("flagged", "size"), flagged=("flagged", "sum")).reset_index()
        by["flag rate"] = (by.flagged / by.events).map("{:.0%}".format)
        st.dataframe(by.rename(columns={"truth": "ground truth"}), hide_index=True, width="stretch")
        st.caption("Samples come from the same synthetic generator used for training, so this demonstrates the pipeline — it is not a real-world accuracy figure.")

# ----------------------------------------------------------------------------- Alerts
elif page == "Alerts":
    st.title("Alerts")
    f = st.columns([2, 2, 2, 1])
    sev = f[0].multiselect("Severity", ["high", "medium", "low"], default=["high", "medium", "low"])
    kind = f[1].multiselect("Source", ["log", "flow"], default=["log", "flow"])
    only_new = f[2].toggle("Unacknowledged only", value=False)
    alerts = [a for a in call("GET", "/alerts", params={"limit": 1000}) if a["severity"] in sev and a["kind"] in kind and not (only_new and a["acknowledged"])]
    if not alerts:
        st.info("No alerts match the current filters.")
    else:
        df = pd.DataFrame(alerts)
        view = df[["id", "ts", "kind", "severity", "score", "threshold", "summary", "acknowledged"]]
        ev = st.dataframe(view, hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row",
                          column_config={"score": st.column_config.NumberColumn(format="%.2f"), "threshold": st.column_config.NumberColumn(format="%.2f")})
        b = st.columns([1, 1, 1, 3])
        b[0].download_button("⬇ Export CSV", view.to_csv(index=False), "netsentinel_alerts.csv", "text/csv")
        sel = ev.selection.rows
        if sel:
            a = alerts[sel[0]]
            st.subheader(f"Alert #{a['id']} · {a['kind']}")
            st.markdown(pill(a["severity"]) + f" &nbsp; {a['summary']}", unsafe_allow_html=True)
            if a["kind"] == "log":
                st.dataframe(pd.DataFrame(a["detail"].get("lines", []))[["message", "surprise"]], hide_index=True, width="stretch")
            else:
                st.dataframe(pd.DataFrame([a["detail"]["features"]]), hide_index=True, width="stretch")
                st.dataframe(pd.DataFrame(a["detail"]["top_features"]), hide_index=True)
            if not a["acknowledged"] and st.button("✔ Acknowledge this alert"):
                call("POST", f"/alerts/{a['id']}/ack"); st.rerun()
    with st.expander("Danger zone"):
        if st.checkbox("I understand this deletes every stored alert") and st.button("Delete all alerts"):
            st.success(f"Deleted {call('DELETE', '/alerts')['deleted']} alerts"); st.rerun()

# ----------------------------------------------------------------------------- Model performance
elif page == "Model performance":
    st.title("Model performance")
    st.markdown("<div class='ns-banner'>All numbers below are measured on a held-out <b>chronological test split of synthetic data</b>. "
                "They validate the pipeline and compare models against each other; they are not claims about real networks.</div>", unsafe_allow_html=True)
    met = call("GET", "/metrics")
    NAMES = {"cnn": "CNN (NetSentinel)", "random_forest_baseline": "Random Forest", "logistic_regression_baseline": "Logistic Regression",
             "hybrid_transformer_plus_burst_rule": "Transformer + burst rule (NetSentinel)", "log_transformer_only": "Transformer only",
             "burst_rule_only": "Burst rule only", "isolation_forest_baseline": "Isolation Forest"}

    def table(section):
        rows = [{"Model": NAMES.get(k, k), "Precision": v["precision"], "Recall": v["recall"], "F1": v["f1"],
                 "False-positive rate": v["fpr"], "PR-AUC": v.get("pr_auc")} for k, v in section.items() if isinstance(v, dict) and "f1" in v]
        return pd.DataFrame(rows)

    fmt = {c: st.column_config.NumberColumn(format="%.3f") for c in ["Precision", "Recall", "F1", "PR-AUC"]}
    fmt["False-positive rate"] = st.column_config.NumberColumn(format="%.4f")
    t1, t2 = st.tabs(["🌐 Network flows", "📜 Logs"])
    for tab, key, best in ((t1, "flow", "cnn"), (t2, "log", "hybrid_transformer_plus_burst_rule")):
        with tab:
            sec = met.get(key)
            if not sec: st.warning("No metrics found — run `python -m netsentinel.pipeline`."); continue
            info = sec["_info"]; tdf = table(sec)
            st.caption(f"Split: {info['split']} · test size: {info.get('n_test', info.get('windows_test'))} · threshold: {info['threshold_rule']}")
            st.dataframe(tdf, hide_index=True, width="stretch", column_config=fmt)
            l, r = st.columns(2)
            with l:
                st.altair_chart(alt.Chart(tdf).mark_bar().encode(y=alt.Y("Model:N", sort="-x", title=None), x=alt.X("F1:Q", scale=alt.Scale(domain=[0, 1])),
                                tooltip=["Model", "F1"]).properties(height=200, title="F1 score"), width="stretch")
            with r:
                pr = [pd.DataFrame(v["pr_curve"]).assign(Model=NAMES.get(k, k)) for k, v in sec.items() if isinstance(v, dict) and "pr_curve" in v]
                st.altair_chart(alt.Chart(pd.concat(pr)).mark_line().encode(x=alt.X("recall:Q", scale=alt.Scale(domain=[0, 1])), y=alt.Y("precision:Q", scale=alt.Scale(domain=[0, 1.02])),
                                color=alt.Color("Model:N", legend=alt.Legend(orient="bottom", title=None))).properties(height=200, title="Precision–recall curve"), width="stretch")
            h = sec[best]
            st.markdown(f"**{NAMES[best]} — confusion matrix at the chosen threshold**")
            st.dataframe(pd.DataFrame([[h["tn"], h["fp"]], [h["fn"], h["tp"]]], index=["actual normal", "actual attack"], columns=["predicted normal", "predicted attack"]), width="stretch")
            if key == "flow" and "cnn_recall_by_attack_type" in sec:
                st.markdown("**CNN recall by attack family**")
                st.dataframe(pd.DataFrame(sec["cnn_recall_by_attack_type"].items(), columns=["attack type", "recall"]), hide_index=True,
                             column_config={"recall": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f")})
    with st.expander("How to read this page"):
        st.markdown("- **Chronological split:** train on the earliest 60 %, calibrate on the next 20 %, report on the final 20 % — the model never sees the future.\n"
                    "- **Thresholds** are chosen on validation data only, never on the test set.\n"
                    "- **False-positive rate** matters as much as recall in security: a small percentage of a large event stream is still a flood of alerts.\n"
                    "- **Baselines are honest:** a Random Forest is competitive with the CNN on tabular flow features, and the repetition rule fixes a blind spot of the sequence model.")

# ----------------------------------------------------------------------------- About
else:
    st.title("About NetSentinel")
    st.graphviz_chart("""digraph G { rankdir=LR; bgcolor="transparent"; node [shape=box, style="rounded,filled", fillcolor="#111a2b", color="#38bdf8", fontcolor="#e5edf8", fontname="Helvetica"]; edge [color="#8ea3c2"];
      Logs -> "Drain3 parser" -> "Log Transformer + burst rule" -> Engine; Flows -> "Scale (signed log)" -> "Flow CNN" -> Engine;
      Engine [label="Detection &\\nalert engine"]; Engine -> SQLite -> Dashboard; }""")
    st.markdown("""
**Detection**
- *Logs:* Drain3 turns raw lines into event templates; a small Transformer predicts each event from its neighbours. Events that are unexpected for their context score high. A repetition rule catches bursts (e.g. brute force) that look \"predictable\" to the sequence model.
- *Flows:* a 1D-CNN classifies 9 flow features; Random Forest and Logistic Regression run as baselines.
- *Thresholds* come from validation data. Severity scales with how far a score exceeds its threshold.

**Limitations (read before quoting any number)**
- Models are trained and evaluated on **synthetic data** generated by `netsentinel/data.py`. Real traffic is messier; expect lower performance.
- Log analysis uses message text only (no timestamps/hosts) and a fixed 16-event window.
- Not a replacement for a SIEM/IDS — it is a research/portfolio-grade prototype.

**Use real data:** `python -m netsentinel.train_flow --data your_flows.csv` (numeric columns + binary `label`), and `python -m netsentinel.train_log --data your_logs.csv` (`message`, optional `label`).
API docs: `/docs` on the API server.""")
