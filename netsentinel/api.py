"""NetSentinel detection API.  Run:  uvicorn netsentinel.api:app --port 8000   (docs at /docs)"""
import json
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from . import store
from .config import REPORTS
from .detector import Detector

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["detector"] = Detector()
    yield
    state.clear()


app = FastAPI(title="NetSentinel", version="1.0.0", lifespan=lifespan,
              description="Log + network-flow anomaly detection. Models are trained on SYNTHETIC demo data.")


class LogRequest(BaseModel):
    messages: list[str] = Field(..., min_length=1, max_length=500, description="Log lines, oldest first (message text only)")
    store_alert: bool = True
    source: str = Field("api", max_length=64)


class FlowRequest(BaseModel):
    features: dict[str, float] | list[float]
    store_alert: bool = True
    source: str = Field("api", max_length=64)


def _det() -> Detector:
    if "detector" not in state:
        raise HTTPException(503, "models not loaded")
    return state["detector"]


@app.get("/health")
def health():
    d = _det()
    return {"status": "ok", "version": app.version, "data_source": d.log_meta.get("data_source", "unknown"),
            "flow_features": d.features, "log_window": d.log_meta["seq_len"]}


@app.post("/detect/log")
def detect_log(req: LogRequest):
    try:
        r = _det().detect_log(req.messages)
    except ValueError as e:
        raise HTTPException(400, str(e))
    if r["is_anomaly"] and req.store_alert:
        top = max(r["lines"], key=lambda l: l["surprise"])
        r["alert_id"] = store.add_alert(req.source, "log", r["severity"], r["score"], r["threshold"],
                                        f"Anomalous log window ({r['n_lines']} lines). Most unusual: {top['message'][:110]}",
                                        {"lines": [l for l in r["lines"] if l["flagged"]][:20]})
    return r


@app.post("/detect/flow")
def detect_flow(req: FlowRequest):
    try:
        r = _det().detect_flow(req.features)
    except ValueError as e:
        raise HTTPException(400, str(e))
    if r["is_anomaly"] and req.store_alert:
        f = r["features"]
        r["alert_id"] = store.add_alert(req.source, "flow", r["severity"], r["probability"], r["threshold"],
                                        f"Suspicious flow: p(attack)={r['probability']:.2f}, {f['fwd_pkts']:.0f} fwd pkts in {f['duration']:.3f}s",
                                        {"features": f, "top_features": r["top_features"]})
    return r


@app.get("/alerts")
def alerts(limit: int = Query(200, ge=1, le=1000), severity: str | None = None, kind: str | None = None,
           acknowledged: bool | None = None):
    return store.list_alerts(limit, severity, kind, acknowledged)


@app.post("/alerts/{alert_id}/ack")
def ack(alert_id: int):
    if not store.acknowledge(alert_id):
        raise HTTPException(404, "alert not found")
    return {"id": alert_id, "acknowledged": True}


@app.delete("/alerts")
def clear_alerts():
    return {"deleted": store.clear()}


@app.get("/stats")
def stats():
    return store.stats()


@app.get("/metrics")
def metrics():
    out = {}
    for name in ("log", "flow"):
        p = REPORTS / f"{name}_metrics.json"
        out[name] = json.loads(p.read_text()) if p.exists() else None
    return out
