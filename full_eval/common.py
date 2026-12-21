"""Atomic outputs, immutable specifications and append-only run history."""

import csv
import datetime as dt
import hashlib
import importlib.metadata as meta
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

from .download import digest

HERE = Path(__file__).resolve().parents[1]
OLD = HERE / "results/experiment"
OUTPUT = HERE / "results/full_evaluation"
PROTOCOLS = {"v1": "v1_reproduction", "v2": "v2_deduplicated"}


def now():
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def key(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def fingerprint(*files):
    return key({str(f): digest(HERE / f) for f in files})


def load(path):
    return json.loads(path.read_text("utf8"))


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def atomic(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    tmp.replace(path)


def save(path, value):
    atomic(
        path, json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )


def freeze(path, spec):
    if path.exists():
        if load(path) != spec:
            raise ValueError(f"Inputs changed for {path}. Use a new run ID.")
    else:
        save(path, spec)


def table(path, items, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields or list(items[0]))
        w.writeheader()
        w.writerows(items)
    tmp.replace(path)


def git(*args):
    return subprocess.check_output(["git", "-C", str(HERE), *args], text=True).strip()


def environment():
    names = [
        "torch",
        "torchvision",
        "timm",
        "numpy",
        "Pillow",
        "opencv-python",
        "lmdb",
        "segmentation-models-pytorch",
        "rapidocr-onnxruntime",
        "onnxruntime",
        "scikit-learn",
        "matplotlib",
        "safetensors",
        "PyYAML",
    ]
    gpu = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,driver_version",
            "--format=csv,noheader",
        ],
        capture_output=True,
        text=True,
    )
    return {
        "python": platform.python_version(),
        "gpu": gpu.stdout.strip(),
        "packages": {p: meta.version(p) for p in names},
    }


class Log:
    def __init__(self, root, run_id, stage, version):
        self.root = root
        self.work = root / "runs/full_evaluation"
        self.id = run_id
        self.stage = stage
        self.version = version
        self.start = time.monotonic()
        self.commit = git("rev-parse", "HEAD")
        self.attempt = str(time.time_ns())
        self.logs = self.work / "logs" / run_id
        self.logs.mkdir(parents=True, exist_ok=True)
        self.status = self.work / "status" / (run_id + ".json")
        self.env = environment()
        self.event(
            "start",
            argv=sys.argv,
            git_subject=git("log", "-1", "--format=%s"),
            parent=git("rev-parse", "HEAD^"),
            env=self.env,
            source=fingerprint(
                *sorted(p.relative_to(HERE) for p in (HERE / "full_eval").glob("*.py")),
                "docguard.py",
                "core/detector.py",
                "core/unet_training.py",
            ),
            dirty=git(
                "status", "--porcelain", "--", "*.py", "configs", "requirements.txt"
            ),
        )

    def event(self, state, **fields):
        d = dict(
            time=now(),
            run_id=self.id,
            attempt=self.attempt,
            git=self.commit,
            pid=os.getpid(),
            stage=self.stage,
            protocol=self.version,
            state=state,
            attempt_elapsed_s=round(time.monotonic() - self.start, 3),
            **fields,
        )
        with (self.logs / "events.jsonl").open("a", encoding="utf8") as f:
            f.write(json.dumps(d, ensure_ascii=False, allow_nan=False) + "\n")
        save(self.status, d)
        detail = " ".join(
            f"{k}={v}" for k, v in fields.items() if k not in ("env", "traceback")
        )
        line = f"{d['time']} {self.stage}/{self.version} {state} {detail}"
        with (self.logs / "history.md").open("a", encoding="utf8") as f:
            f.write(f"- {line} [{self.commit[:8]}, attempt {self.attempt}]\n")
        print(line, flush=True)
