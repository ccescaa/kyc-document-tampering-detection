"""Run assembly and dependency order. Formal stages never silently launch training."""

import os
import shutil

import cv2
import yaml

from .common import (
    HERE,
    OUTPUT,
    PROTOCOLS,
    digest,
    fingerprint,
    freeze,
    load,
    rows,
    save,
    table,
)
from .data import partition


class Context:
    def __init__(self, log, a, report, version):
        self.log, self.version = log, version
        self.smoke = a.stage == "smoke"
        self.interrupt = a.interrupt_at
        self.replay = a.replay or a.stage == "summarize"
        self.out = (
            OUTPUT / "smoke" / log.id / version
            if self.smoke
            else OUTPUT / PROTOCOLS[version] / log.id
        )
        self.ckpt = log.work / "checkpoints" / log.id / version
        self.cache = (
            log.work / "prediction_cache" / ("smoke" if self.smoke else "formal")
        )
        self.manifests = log.work / "manifests"
        self.folder = self.manifests / version
        config = (
            HERE
            / "configs"
            / ("reproduction.yaml" if version == "v1" else "deduplicated.yaml")
        )
        self.cfg = yaml.safe_load(config.read_text("utf8"))
        if (
            self.cfg["protocol"] != version
            or self.cfg["unet_policy"] != "validation"
            or self.cfg["trufor_policy"]
            != ("historical" if version == "v1" else "validation")
        ):
            raise ValueError("Invalid protocol")
        if self.smoke:
            self.cfg.update(epochs=2, checkpoint_every=2, validation_count=16)
        parts = partition(rows(self.folder / "manifest.csv"))
        self.train_keys = [int(r["key"]) for r in parts["train"]]
        self.val = parts["val"][: self.cfg["validation_count"]]
        self.val_keys = [int(r["key"]) for r in self.val]
        lookup = {int(r["key"]): r for r in parts["test"]}
        self.grid = [lookup[i] for i in load(self.folder / "grid_keys.json")]
        tiles = rows(self.manifests / "sroie_test.csv")
        if self.smoke:
            self.train_keys = self.train_keys[:128]
            self.grid = self.grid[:20]
            self.cross = self.grid + parts["fcd"][:6] + parts["scd"][:6]
            for clean in (False, True):
                self.cross.extend(
                    [r for r in tiles if (int(r["tamper_px"]) == 0) == clean][:6]
                )
        else:
            self.cross = parts["test"] + parts["fcd"] + parts["scd"] + tiles
        self.peer = None
        if not self.smoke and version == "v1":
            peer = a.peer_dir or log.root / "peer_phase2"
            if a.peer_dir or peer.is_dir():
                from .training import peer_inputs

                self.peer = peer_inputs(peer, self.folder)
        self.spec = dict(
            protocol=version,
            run_id=log.id,
            scope="SMOKE ONLY" if self.smoke else "formal",
            seal=report["seal"],
            config=self.cfg,
            environment=log.env,
            peer=self.peer[2] if self.peer else None,
            train_count=len(self.train_keys),
            grid_count=len(self.grid),
            cross_count=len(self.cross),
            training_code=fingerprint(
                "full_eval/training.py", "core/unet_training.py", "full_eval/metrics.py"
            ),
            validation_count=len(self.val),
            grid_hash=report["grid_hash"],
        )
        freeze(self.out / "protocol.json", self.spec)
        freeze(
            self.out / "selected_keys.json",
            dict(
                train=self.train_keys,
                validation=self.val_keys,
                grid=[int(r["key"]) for r in self.grid],
                cross=[[r["split"], r["key"]] for r in self.cross],
            ),
        )
        log.event(
            "protocol",
            scope=self.spec["scope"],
            output=str(self.out),
            config=str(config),
            train=len(self.train_keys),
            val=len(self.val),
            grid=len(self.grid),
            cross=len(self.cross),
            free_gib=round(shutil.disk_usage(log.root).free / 2**30, 2),
        )


def execute(log, a, report, version):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch

    from .inference import generate, predictors, thresholds
    from .training import training_stage

    cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    ctx = Context(log, a, report, version)
    combined = a.stage in ("smoke", "full")
    if not ctx.replay and not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    if combined or a.stage == "train":
        info = training_stage(ctx, ctx.interrupt)
    else:
        info = load(ctx.ckpt / "complete.json")
        if digest(ctx.ckpt / "best.pth") != info["weights"] or info != load(
            ctx.out / "best.json"
        ):
            raise ValueError("Unverified training state")
    preds = predictors(ctx, info)
    frozen = thresholds(ctx, preds, info)
    if a.stage == "train":
        return
    for task in ("robustness", "generalization"):
        if combined or a.stage == task:
            generate(ctx, preds, task)
    if combined or a.stage in ("diagnostics", "summarize"):
        from .diagnostics import diagnostics

        diagnostics(ctx)
    if combined or a.stage == "summarize":
        from .analysis import summarize
        from .evidence import record

        for pred in preds.values():
            pred.readonly = True
        summarize(ctx, preds, frozen)
        record(ctx)
        log.event("results_verified", path=str(ctx.out))
    if ctx.smoke:
        log.event("smoke_only", cache=str(ctx.cache), checkpoints=str(ctx.ckpt))


def compare(log):
    records = []
    for v, name in PROTOCOLS.items():
        folder = OUTPUT / name / log.id
        for r in rows(folder / "summary.csv"):
            records.append({"protocol": v, **r})
    dest = OUTPUT / "comparison" / log.id
    table(dest / "protocols.csv", records)
    save(
        dest / "sources.json",
        {
            v: digest(OUTPUT / name / log.id / "summary.csv")
            for v, name in PROTOCOLS.items()
        },
    )
