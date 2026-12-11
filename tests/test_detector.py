from netsentinel.data import FLOW_KINDS, sample_flow, sample_log_window


def rate(detector, fn, kinds, seeds=range(40)):
    return {k: sum(fn(detector, k, s) for s in seeds) / len(seeds) for k in kinds}


def test_log_detection_rates(detector):
    r = rate(detector, lambda d, k, s: d.detect_log(sample_log_window(k, seed=s))["is_anomaly"],
             ["normal", "brute_force", "priv_esc", "malware"])
    assert r["normal"] <= 0.10, r             # false-positive rate on benign windows
    assert r["brute_force"] >= 0.85 and r["priv_esc"] >= 0.85 and r["malware"] >= 0.6, r


def test_flow_detection_rates(detector):
    r = rate(detector, lambda d, k, s: d.detect_flow(sample_flow(k, seed=s))["is_anomaly"], FLOW_KINDS)
    assert r["benign"] <= 0.08, r
    assert min(r["dos"], r["portscan"], r["bruteforce"]) >= 0.85, r


def test_short_and_long_log_inputs(detector):
    one = detector.detect_log(["CRON[123]: (root) CMD (/usr/local/bin/backup.sh)"])
    assert one["n_lines"] == 1 and not one["is_anomaly"]
    long = detector.detect_log(sample_log_window("normal", seed=1, n=12) * 5)   # 60 lines -> sliding windows
    assert long["n_lines"] == 60 and len(long["lines"]) == 60


def test_unseen_templates_raise_the_score(detector):
    r = detector.detect_log(["kernel: segfault at 0 ip 00007f error 4 in libc.so"] * 4)
    assert r["n_unseen_templates"] == 4 and r["is_anomaly"]


def test_flow_input_validation(detector):
    import pytest
    with pytest.raises(ValueError): detector.detect_flow([1.0, 2.0])
    with pytest.raises(ValueError): detector.detect_flow({"duration": 1.0})
    with pytest.raises(ValueError): detector.detect_flow([float("nan")] * 9)
