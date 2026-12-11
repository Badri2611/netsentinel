"""Central paths and constants (everything resolves relative to the project root)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
DATA = ROOT / "data" / "demo"
REPORTS = ROOT / "reports"
DB_PATH = Path(os.environ.get("NETSENTINEL_DB", ROOT / "netsentinel.db"))
API_URL = os.environ.get("NETSENTINEL_API", "http://127.0.0.1:8000")

SEQ_LEN = 16          # log events per analysis window
TOPK = 3              # window score = mean of the K most surprising events
PAD, UNK, MASK = 0, 1, 2
N_SPECIAL = 3
SEED = 42
