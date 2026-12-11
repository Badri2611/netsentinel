import os
import tempfile

# must be set before netsentinel.config is imported anywhere
os.environ["NETSENTINEL_DB"] = os.path.join(tempfile.mkdtemp(), "test_alerts.db")

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="session")
def detector():
    from netsentinel.detector import Detector
    return Detector()


@pytest.fixture()
def client():
    from netsentinel.api import app
    with TestClient(app) as c:
        c.delete("/alerts")
        yield c
