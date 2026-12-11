import numpy as np

from netsentinel.config import MODELS
from netsentinel.data import FLOW_FEATURES, make_flows, make_logs, sample_log_window
from netsentinel.parser import STATE_PATH, LogParser


def test_data_is_deterministic_and_clean():
    a, b = make_flows(500, seed=1), make_flows(500, seed=1)
    assert a.equals(b)
    assert np.isfinite(a[FLOW_FEATURES].to_numpy()).all()
    assert 0.02 < make_logs(500, seed=1).label.mean() < 0.3


def test_persisted_parser_matches_the_trained_vocab():
    """Regression test for the original bug: inference IDs must exist in the training vocab."""
    import json
    vocab = json.loads((MODELS / "log_meta.json").read_text())["vocab"]
    parser = LogParser(STATE_PATH)
    ids = [parser.match(m) for m in sample_log_window("normal", seed=3)]
    assert all(i is not None for i in ids), "benign lines must match a known template"
    assert all(str(i) in vocab for i in ids)


def test_unseen_message_is_not_matched():
    assert LogParser(STATE_PATH).match("totally novel kernel exploit message zzz qqq") is None
