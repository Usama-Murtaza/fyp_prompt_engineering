"""Check that the experiment environment is ready, and save a record of it.

Run from the project folder, with the virtual environment active:
    python scripts/check_environment.py
"""
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OLLAMA_URL = "http://localhost:11434"
PACKAGES = ["numpy", "pandas", "scipy", "statsmodels", "scikit-learn",
            "matplotlib", "seaborn", "datasets", "requests", "PyYAML", "pytest"]
# Frozen model pair (decided 2026-11-18). Value = first 12 characters of the digest.
EXPECTED_MODELS = {
    "llama3.2:3b-instruct-q4_K_M": "a80c4f17acd5",
    "llama3.1:8b-instruct-q4_K_M": "46e0c10c039e",
}


def main() -> int:
    problems = []
    record = {"checked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}

    # 1. Python and virtual environment
    record["python_version"] = platform.python_version()
    record["python_executable"] = sys.executable
    record["inside_virtual_env"] = sys.prefix != sys.base_prefix
    if not record["inside_virtual_env"]:
        problems.append("Not running inside the .venv virtual environment.")

    # 2. Operating system
    record["os"] = platform.platform()

    # 3. Python packages
    record["packages"] = {}
    for name in PACKAGES:
        try:
            record["packages"][name] = version(name)
        except PackageNotFoundError:
            record["packages"][name] = None
            problems.append(f"Package not installed: {name}")

    # 4. GPU (asks the NVIDIA tool directly)
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=20, check=True)
        record["gpu"] = result.stdout.strip()
    except Exception as exc:
        record["gpu"] = None
        problems.append(f"nvidia-smi failed: {exc}")

    # 5. Ollama server and the two pinned models
    try:
        resp = requests.get(f"{OLLAMA_URL}/api/version", timeout=10)
        resp.raise_for_status()
        record["ollama_version"] = resp.json().get("version")

        resp = requests.get(f"{OLLAMA_URL}/api/tags", timeout=10)
        resp.raise_for_status()
        installed = {m["name"]: m.get("digest", "").removeprefix("sha256:")
                     for m in resp.json().get("models", [])}
        record["models"] = {}
        for tag, short_id in EXPECTED_MODELS.items():
            digest = installed.get(tag)
            record["models"][tag] = digest
            if digest is None:
                problems.append(f"Model missing in Ollama: {tag}")
            elif not digest.startswith(short_id):
                problems.append(f"Model {tag} has digest {digest[:12]}, expected {short_id}")
    except requests.RequestException as exc:
        problems.append(f"Ollama API not reachable at {OLLAMA_URL}: {exc}")

    record["problems"] = problems
    record["status"] = "PASS" if not problems else "FAIL"

    # Show the result and save a copy as evidence
    print(json.dumps(record, indent=2))
    logs_dir = PROJECT_ROOT / "logs"
    logs_dir.mkdir(exist_ok=True)
    out_file = logs_dir / f"environment_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    out_file.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"\nSaved: {out_file}")
    print(f"STATUS: {record['status']}")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
