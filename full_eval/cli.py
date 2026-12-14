"""CLI entry points. Smoke and formal runs use disjoint namespaces."""

import argparse
import json
import re
import traceback
from pathlib import Path

from filelock import FileLock

from .common import OUTPUT, PROTOCOLS, Log, load

FORMAL = ("train", "robustness", "generalization", "diagnostics", "summarize", "full")
STAGES = ("prepare", "audit", "smoke", "status", *FORMAL)


class Interrupted(RuntimeError):
    """Repeatable fault injection used exclusively in the isolated smoke run."""


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=STAGES)
    p.add_argument("--root", type=Path, default=Path("D:/DocGuard_data"))
    p.add_argument("--protocol", choices=["v1", "v2", "both"])
    p.add_argument("--run-id", default="review01")
    p.add_argument(
        "--approve-full",
        action="store_true",
        help="Launch formal work only after CP3 review",
    )
    p.add_argument("--peer-dir", type=Path, help="Kaggle output directory for V1 only")
    p.add_argument(
        "--interrupt-at",
        choices=["training", "prediction"],
        help="Simulate interruption in smoke only",
    )
    p.add_argument(
        "--replay",
        action="store_true",
        help="Smoke: fail instead of computing missing predictions",
    )
    a = p.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,39}", a.run_id):
        p.error("Invalid run id")
    if a.stage in FORMAL and (
        not a.approve_full or a.run_id.lower().startswith(("review", "smoke"))
    ):
        p.error("Use --approve-full and a separate formal --run-id after CP3 review")
    if (a.interrupt_at or a.replay) and a.stage != "smoke":
        p.error("Interruption and replay options are for smoke tests only")
    if a.stage == "smoke" and (
        a.approve_full
        or a.peer_dir
        or not a.run_id.lower().startswith(("review", "smoke"))
    ):
        p.error(
            "Smoke requires an isolated review or smoke run id, without formal flags"
        )
    if a.stage in ("prepare", "audit", "status") and a.approve_full:
        p.error("Unexpected formal flag")
    if not a.protocol:
        a.protocol = "v2" if a.stage == "smoke" else "both"
    a.root = a.root.resolve()
    return a


def main(argv=None):
    a = arguments(argv)
    base = a.root / "runs/full_evaluation"
    if a.stage == "status":
        path = base / "status" / (a.run_id + ".json")
        print(
            json.dumps(
                load(path) if path.exists() else {"state": "not started"}, indent=2
            )
        )
        for p in (base / "checkpoints" / a.run_id).glob("*/latest.json"):
            print(p, load(p))
        for p in (base / "logs" / a.run_id).glob("events.jsonl"):
            events = [json.loads(line) for line in p.read_text("utf8").splitlines()]
            for version in ("v1", "v2"):
                last = {}
                for e in events:
                    if e["protocol"] == version and e["state"] in (
                        "predict",
                        "all_text",
                        "validation",
                        "scoring",
                    ):
                        last[(e["state"], e.get("model", ""), e.get("task", ""))] = e
                for e in last.values():
                    print(
                        e["time"],
                        version,
                        e["state"],
                        e.get("task", ""),
                        e.get("model", ""),
                        e.get("completed", e.get("pages")),
                        "/",
                        e["total"],
                    )
        return
    (a.root / "runs").mkdir(parents=True, exist_ok=True)
    with FileLock(str(a.root / "runs/experiment.lock"), timeout=0):
        from .data import prepare, verify

        log = Log(a.root, a.run_id, a.stage, a.protocol)
        try:
            report = prepare(log) if a.stage == "prepare" else verify(log)
            if a.stage in ("prepare", "audit"):
                print(json.dumps(report, indent=2))
            else:
                from .pipeline import compare, execute

                versions = list(PROTOCOLS) if a.protocol == "both" else [a.protocol]
                for version in versions:
                    log.version = version
                    execute(log, a, report, version)
                if len(versions) == 2 and a.stage in ("full", "summarize"):
                    compare(log)
            log.event(
                "awaiting_review" if a.stage == "smoke" else "complete",
                output=str(OUTPUT),
            )
        except (Interrupted, KeyboardInterrupt) as exc:
            log.event("interrupted", reason=str(exc))
            raise SystemExit(75) from exc
        except BaseException as exc:
            log.event("failed", reason=str(exc), traceback=traceback.format_exc())
            raise
