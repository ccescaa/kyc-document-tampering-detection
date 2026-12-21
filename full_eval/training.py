"""Local ResNet34 U-Net, with replayable epoch order and durable mid-epoch recovery."""

import gc
import hashlib
import random
import time

import numpy as np
import torch
from safetensors.torch import load_file
from torch.nn import functional as F
from torch.utils.data import DataLoader

from core.unet_training import (
    ENCODER_SHA256,
    TrainingImages,
    init_worker,
    new_model,
    save_checkpoint,
)

from .cli import Interrupted
from .common import digest, freeze, key, load, rows, save, table
from .metrics import CUTS, best, counts


def tensor_hash(weights):
    h = hashlib.sha256()
    for k, v in sorted(weights.items()):
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def rng_state():
    arr = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": [arr[0], arr[1].tolist(), *arr[2:]],
        "cpu": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all(),
    }


def restore_rng(state):
    random.setstate(state["python"])
    name, arr, *tail = state["numpy"]
    np.random.set_state((name, np.array(arr, dtype=np.uint32), *tail))
    torch.set_rng_state(state["cpu"])
    torch.cuda.set_rng_state_all(state["cuda"])


def checkpoint(folder, state):
    name = f"step-{state['step']:08d}-{state['epoch']:02d}.pth"
    save_checkpoint(torch, state, folder / name)
    save(
        (folder / name).with_suffix(".json"),
        dict(sha256=digest(folder / name), spec=state["spec"]),
    )
    save(
        folder / "latest.json",
        dict(
            file=name,
            epoch=state["epoch"],
            batch=state["batch"],
            step=state["step"],
            best=state["best"],
            spec=state["spec"],
        ),
    )
    for old in sorted(folder.glob("step-*.pth"))[:-2]:
        old.unlink()
        old.with_suffix(".json").unlink(missing_ok=True)


def recover(folder, spec, log):
    candidates = sorted(folder.glob("step-*.pth"), reverse=True)
    for p in candidates:
        receipt = p.with_suffix(".json")
        if not receipt.exists() or digest(p) != load(receipt)["sha256"]:
            log.event("corrupt_checkpoint", file=str(p))
            continue
        state = torch.load(p, map_location="cpu", weights_only=True)
        if state["spec"] != spec:
            raise ValueError("Checkpoint configuration mismatch")
        return state
    if candidates and (folder / "latest.json").exists():
        raise ValueError("No verified training checkpoint. Use a new run ID.")
    return None


@torch.inference_mode()
def validate(model, folder, keys):
    ds = TrainingImages(folder, keys)
    loader = DataLoader(
        ds,
        batch_size=16,
        shuffle=False,
        num_workers=0,
        generator=torch.Generator().manual_seed(0),
    )
    model.eval()
    total = np.zeros((2, len(CUTS)), np.int64)
    positives = 0
    try:
        for x, y in loader:
            with torch.amp.autocast("cuda"):
                maps = model(x.cuda())[:, 0].float().sigmoid().cpu().numpy()
            for heat, truth in zip(maps, y[:, 0].numpy() > 0, strict=True):
                total += counts(heat, truth)
                positives += int(truth.sum())
    finally:
        if ds.db is not None:
            ds.db.close()
    return best(total, positives)


def peer_inputs(folder, work):
    def unique(name):
        files = list(folder.rglob(name))
        if len(files) != 1:
            raise ValueError(f"Expected one peer {name}, found {len(files)}")
        return files[0]

    expected = rows(work / "manifest.csv")
    peer = rows(unique("manifest.csv"))
    if [(r["split"], int(r["key"])) for r in peer] != [
        (r["split"], int(r["key"])) for r in expected
    ]:
        raise ValueError("Peer manifest order or assignment differs from V1")
    for name in ["grid_keys.json", "split_keys.json"]:
        if load(unique(name)) != load(work / name):
            raise ValueError(f"Peer {name} differs from V1")
    history = rows(unique("pretrained_full_log.csv"))
    if len(history) != 12 or [int(r["epoch"]) for r in history] != list(range(12)):
        raise ValueError("Incomplete peer history")
    path = unique("pretrained_full.pt")
    return (
        path,
        history,
        {"weights": digest(path), "history": key(history), "manifest": key(peer)},
    )


def train(ctx, folder, interrupt=False):
    cfg = ctx.cfg
    log = ctx.log
    folder.mkdir(parents=True, exist_ok=True)
    peer = ctx.peer
    spec = key([ctx.spec, ctx.train_keys, ctx.val_keys])
    freeze(folder / "spec.json", {"spec": spec})
    final = folder / "best.pth"
    if (folder / "complete.json").exists():
        info = load(folder / "complete.json")
        if (
            final.exists()
            and digest(final) == info["weights"]
            and digest(folder / "training.csv") == info["history"]
        ):
            return info
        raise ValueError(
            "Training output damaged. Check latest checkpoint and history."
        )
    if ctx.replay:
        raise ValueError("Replay requires completed training")
    seed = cfg["seed"]
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.cuda.reset_peak_memory_stats()
    source = log.root / "DocTamper/DocTamperV1-TrainingSet"
    model = new_model()
    if peer:
        path, hist, proof = peer
        model.load_state_dict(
            torch.load(path, map_location="cpu", weights_only=True), strict=True
        )
        metrics = validate(model.cuda(), source, ctx.val_keys)
        winner = max(hist, key=lambda r: float(r["F1_best"]))
        if (
            abs(float(winner["F1_best"]) - metrics["F1"]) > 0.002
            or float(winner["thr"]) != metrics["threshold"]
        ):
            raise ValueError("Peer checkpoint does not reproduce its validation log")
        save_checkpoint(torch, model.state_dict(), final)
        table(folder / "training.csv", hist)
        info = {
            "origin": "peer",
            "proof": proof,
            "epoch": int(winner["epoch"]) + 1,
            **metrics,
        }
    else:
        encoder = log.root / "runs/benchmark_encoder/model.safetensors"
        if digest(encoder) != ENCODER_SHA256:
            raise ValueError("ImageNet encoder hash mismatch")
        model.encoder.load_state_dict(load_file(str(encoder)))
        model.cuda()
        batch = cfg["batch_size"]
        batches = len(ctx.train_keys) // batch
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=cfg["learning_rate"],
            weight_decay=cfg["weight_decay"],
        )
        scaler = torch.amp.GradScaler("cuda")
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=cfg["learning_rate"],
            total_steps=cfg["epochs"] * batches,
            pct_start=0.15,
            anneal_strategy="cos",
            cycle_momentum=False,
        )
        state = recover(folder, spec, log)
        start = cursor = step = 0
        history = []
        losses = []
        winner = None
        elapsed = 0.0
        order = None
        if state:
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            scaler.load_state_dict(state["scaler"])
            restore_rng(state["rng"])
            start, cursor, step = state["epoch"], state["batch"], state["step"]
            history, losses, order = state["history"], state["losses"], state["order"]
            winner, elapsed = state["best"], state["elapsed"]
            log.event("train_resume", epoch=start + 1, batch=cursor, step=step)
            del state

        def persist(epoch, b, seconds):
            checkpoint(
                folder,
                dict(
                    spec=spec,
                    model=model.state_dict(),
                    optimizer=optimizer.state_dict(),
                    scheduler=scheduler.state_dict(),
                    scaler=scaler.state_dict(),
                    rng=rng_state(),
                    epoch=epoch,
                    batch=b,
                    step=step,
                    order=order,
                    losses=losses,
                    history=history,
                    best=winner,
                    elapsed=seconds,
                ),
            )

        for epoch in range(start, cfg["epochs"]):
            t0 = time.perf_counter()
            if order is None:
                order = torch.randperm(
                    len(ctx.train_keys),
                    generator=torch.Generator().manual_seed(seed + epoch),
                ).tolist()
            ds = TrainingImages(source, ctx.train_keys, epoch)
            workers = 0 if ctx.smoke else 2
            dl = DataLoader(
                ds,
                batch_size=batch,
                sampler=order[cursor * batch :],
                num_workers=workers,
                pin_memory=True,
                drop_last=True,
                worker_init_fn=init_worker,
                generator=torch.Generator().manual_seed(seed + epoch),
            )
            model.train()
            try:
                for b, (x, y) in enumerate(dl, cursor + 1):
                    x, y = x.cuda(), y.cuda()
                    optimizer.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda"):
                        logits = model(x).float()
                    p = logits.sigmoid()
                    bce = F.binary_cross_entropy_with_logits(logits, y)
                    dice = 1 - (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1)
                    loss = bce + dice
                    if not torch.isfinite(loss):
                        raise ValueError(f"Non-finite loss {epoch}/{b}")
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                    scheduler.step()
                    losses.append(
                        [
                            float(loss.detach()),
                            float(bce.detach()),
                            float(dice.detach()),
                        ]
                    )
                    step += 1
                    if b % cfg["checkpoint_every"] == 0:
                        persist(epoch, b, elapsed + time.perf_counter() - t0)
                        log.event(
                            "train_checkpoint",
                            epoch=epoch + 1,
                            batch=b,
                            batches=batches,
                            step=step,
                            loss=losses[-1][0],
                            gpu_mib=round(torch.cuda.max_memory_allocated() / 2**20),
                        )
                        if interrupt and step == cfg["checkpoint_every"]:
                            raise Interrupted("Smoke checkpoint persisted mid-epoch")
            finally:
                if ds.db is not None:
                    ds.db.close()
            if len(losses) != batches:
                raise ValueError("Incorrect number of batches after recovery")
            metrics = validate(model, source, ctx.val_keys)
            loss, bce, dice = np.mean(losses, axis=0).tolist()
            row = dict(
                epoch=epoch + 1,
                loss=loss,
                bce=bce,
                dice=dice,
                **metrics,
                lr=optimizer.param_groups[0]["lr"],
                seconds=elapsed + time.perf_counter() - t0,
                peak_mib=round(torch.cuda.max_memory_allocated() / 2**20),
                model_sha256=tensor_hash(model.state_dict()),
            )
            if winner is None or row["F1"] > winner["F1"]:
                winner = row
                save_checkpoint(
                    torch, model.state_dict(), folder / f"best-{epoch + 1:02d}.pth"
                )
            row["best_epoch"] = winner["epoch"]
            history.append(row)
            cursor, order, losses, elapsed = 0, None, [], 0.0
            persist(epoch + 1, 0, 0.0)
            table(folder / "training.csv", history)
            log.event("epoch_complete", **row)
        path = folder / f"best-{winner['epoch']:02d}.pth"
        weights = torch.load(path, map_location="cpu", weights_only=True)
        if tensor_hash(weights) != winner["model_sha256"]:
            raise ValueError("Best weight integrity failure")
        save_checkpoint(torch, weights, final)
        table(folder / "training.csv", history)
        info = {
            "origin": "local independent reproduction",
            "encoder_sha256": ENCODER_SHA256,
            **winner,
        }
    info.update(
        weights=digest(final), history=digest(folder / "training.csv"), spec=spec
    )
    save(folder / "complete.json", info)
    return info


def training_stage(ctx, interrupt=None):
    result = train(ctx, ctx.ckpt, interrupt == "training")
    gc.collect()
    torch.cuda.empty_cache()
    if ctx.smoke:
        reference = ctx.ckpt / "uninterrupted"
        train(ctx, reference)
        fields = (
            "epoch",
            "loss",
            "bce",
            "dice",
            "F1",
            "IoU",
            "threshold",
            "model_sha256",
            "best_epoch",
            "lr",
        )
        a, b = [rows(p / "training.csv") for p in [ctx.ckpt, reference]]
        mismatch = [
            f for x, y in zip(a, b, strict=True) for f in fields if x[f] != y[f]
        ]
        if mismatch:
            raise ValueError(f"Training replay mismatch: {mismatch}")
        save(
            ctx.out / "training_replay.json",
            dict(
                identical=True,
                fields=list(fields),
                epochs=len(a),
                final_state=a[-1]["model_sha256"],
                best_epoch=result["epoch"],
            ),
        )
        ctx.log.event(
            "training_replay_ok", epochs=len(a), model_sha256=a[-1]["model_sha256"]
        )
    table(ctx.out / "training.csv", rows(ctx.ckpt / "training.csv"))
    save(ctx.out / "best.json", result)
    return result
