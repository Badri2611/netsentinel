from netsentinel.data import sample_flow, sample_log_window


def test_health(client):
    r = client.get("/health").json()
    assert r["status"] == "ok" and r["data_source"] == "synthetic" and len(r["flow_features"]) == 9


def test_detect_flow_stores_alert_and_ack(client):
    r = client.post("/detect/flow", json={"features": sample_flow("dos", seed=1), "source": "pytest"})
    assert r.status_code == 200 and r.json()["is_anomaly"] and "alert_id" in r.json()
    alerts = client.get("/alerts").json()
    assert len(alerts) == 1 and alerts[0]["kind"] == "flow" and not alerts[0]["acknowledged"]
    assert client.post(f"/alerts/{alerts[0]['id']}/ack").status_code == 200
    assert client.get("/alerts", params={"acknowledged": False}).json() == []
    assert client.post("/alerts/9999/ack").status_code == 404


def test_benign_flow_creates_no_alert(client):
    r = client.post("/detect/flow", json={"features": sample_flow("benign", seed=2)}).json()
    assert not r["is_anomaly"] and client.get("/alerts").json() == []


def test_detect_log_and_dry_run(client):
    bad = sample_log_window("brute_force", seed=4)
    assert client.post("/detect/log", json={"messages": bad, "store_alert": False}).json()["is_anomaly"]
    assert client.get("/alerts").json() == []                       # dry run stores nothing
    r = client.post("/detect/log", json={"messages": bad}).json()
    assert r["is_anomaly"] and client.get("/stats").json()["total"] == 1


def test_validation_errors(client):
    assert client.post("/detect/log", json={"messages": []}).status_code == 422
    assert client.post("/detect/flow", json={"features": [1, 2, 3]}).status_code == 400
    assert client.post("/detect/flow", json={"features": {"duration": 1}}).status_code == 400


def test_metrics_endpoint(client):
    m = client.get("/metrics").json()
    assert m["log"]["_info"]["data_source"] == "synthetic" and "cnn" in m["flow"]
