#!/usr/bin/env python
"""Start the NetSentinel API and dashboard together:  python run.py   (Ctrl+C stops both)"""
import argparse
import subprocess
import sys
import time
import webbrowser
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--api-port", type=int, default=8000)
    ap.add_argument("--ui-port", type=int, default=8501)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    env = {**__import__("os").environ, "NETSENTINEL_API": f"http://127.0.0.1:{a.api_port}"}

    if not (ROOT / "models" / "log_model.pt").exists():
        print("No trained models found - training now (about a minute)...")
        subprocess.check_call([sys.executable, "-m", "netsentinel.pipeline"], cwd=ROOT)

    api = subprocess.Popen([sys.executable, "-m", "uvicorn", "netsentinel.api:app", "--host", a.host, "--port", str(a.api_port)], cwd=ROOT, env=env)
    try:
        for _ in range(60):
            try:
                if requests.get(f"http://127.0.0.1:{a.api_port}/health", timeout=1).ok: break
            except requests.RequestException:
                time.sleep(1)
        else:
            sys.exit("API did not start - see the error above.")
        print(f"\nAPI docs  : http://{a.host}:{a.api_port}/docs\nDashboard : http://{a.host}:{a.ui_port}\n")
        if not a.no_browser: webbrowser.open(f"http://127.0.0.1:{a.ui_port}")
        subprocess.call([sys.executable, "-m", "streamlit", "run", "dashboard/app.py", "--server.port", str(a.ui_port),
                         "--server.address", a.host, "--server.headless", "true"], cwd=ROOT, env=env)
    except KeyboardInterrupt:
        pass
    finally:
        api.terminate()


if __name__ == "__main__":
    main()
