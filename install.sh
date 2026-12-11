#!/usr/bin/env sh
set -e
python3 -m venv .venv && . .venv/bin/activate
pip install --upgrade pip && pip install -r requirements.txt
echo "Installed. Start with:  . .venv/bin/activate && python run.py"
