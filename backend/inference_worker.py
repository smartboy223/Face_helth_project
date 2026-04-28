"""
Long-running process: load the Keras model once, then read JSON lines from stdin
and write one JSON result line per request. The Node server spawns a single
worker so TensorFlow is not re-initialized on every image (fast repeat analyses).

Send: {"image": "/absolute/path/to.jpg"}\n
Receive: {"primary_condition": ...}  or  {"error": "..."}\n
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ["SFD_INFERENCE_QUIET"] = "1"
os.environ["PYTHONUNBUFFERED"] = "1"

# Must set env before importing inference (tqdm/tf logging)
from inference import load_assets, predict  # noqa: E402

if __name__ == "__main__":
    try:
        load_assets()
    except Exception as exc:
        print(json.dumps({"error": str(exc)}), flush=True)
        raise SystemExit(1)

    # First stdout line: tells Node this process is ready (model loaded once)
    print(json.dumps({"_ready": True}), flush=True)
    print(
        "[inference] Model kept in memory; further photos re-use it (no reload each time).",
        file=sys.stderr,
        flush=True,
    )

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        out = None
        try:
            msg = json.loads(line)
        except json.JSONDecodeError as exc:
            out = {"error": f"Invalid JSON line: {exc}"}
        else:
            image_path = msg.get("image") or msg.get("path")
            if not image_path:
                out = {"error": "Missing 'image' or 'path' in request"}
            else:
                p = Path(image_path)
                if not p.is_file():
                    out = {"error": f"Image not found: {p}"}
                else:
                    try:
                        out = predict(p)
                    except Exception as exc:  # noqa: BLE001
                        out = {"error": str(exc)}
        print(json.dumps(out), flush=True)
