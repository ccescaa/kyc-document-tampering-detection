"""Reproduce the Phase 2 pretrained U-Net using disjoint DocTamper manifests."""

import hashlib
import json
import random
from pathlib import Path

import cv2
import lmdb
import numpy as np

from core.experiment_metrics import BINS, curves, histogram, write_csv

PHASE2 = "fed9875a4787e625886ff30eae351b7ba5482954"
TRAIN_COUNT, VAL_COUNT = 6000, 600
CROP, STEP, MARGIN = 256, 8, 16
MARGIN_KERNEL = np.ones((2 * MARGIN + 1, 2 * MARGIN + 1), dtype=np.uint8)
THRESHOLDS = (
    0.01,
    0.02,
    0.03,
    0.05,
    0.075,
    0.10,
    0.15,
    0.20,
    0.25,
    0.30,
    0.35,
    0.40,
    0.45,
    0.50,
    0.55,
    0.60,
    0.65,
    0.70,
    0.75,
    0.80,
    0.85,
    0.90,
    0.95,
)
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
ENCODER_REPO = "smp-hub/resnet34.imagenet"
ENCODER_REVISION = "7a57b34f723329ff020b3f8bc41771163c519d0c"
ENCODER_SHA256 = "6549ccd46a2d20a0a74fca866cfc5c6f9b3672d468b0a92aa94a58545a61103e"


def file_hash(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def spec_key(spec):
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode("utf-8")).hexdigest()


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def open_training(folder):
    return lmdb.open(
        str(folder), readonly=True, lock=False, readahead=False, meminit=False
    )


def get_value(txn, prefix, key):
    return txn.get(f"{prefix}-{key:09d}".encode())


def choose_splits(folder, test_hashes, train_count=TRAIN_COUNT, val_count=VAL_COUNT):
    """Apply the notebook's seed-42 sampling, then skip duplicate image bytes."""
    with open_training(folder) as db, db.begin(buffers=True) as txn:
        total = int(txn.get(b"num-samples"))
        sampled = random.Random(42).sample(range(total), 20_000)
        jpeg_keys = []
        for key in sampled:
            source = get_value(txn, "image", key)
            if source and source[:2] == b"\xff\xd8" and get_value(txn, "label", key):
                jpeg_keys.append(key)
        # The notebook uses pandas sample(frac=1, random_state=42) on this row order.
        order = np.random.RandomState(42).choice(
            len(jpeg_keys), len(jpeg_keys), replace=False
        )
        held_out = set(order[:2000])
        validation = [jpeg_keys[i] for i in order[:2000]]
        training = [key for i, key in enumerate(jpeg_keys) if i not in held_out]
        used = set(test_hashes)
        rows = []
        for split, pool, count in (
            ("val", validation, val_count),
            ("train", training, train_count),
        ):
            selected = 0
            for key in pool:
                digest = hashlib.sha256(get_value(txn, "image", key)).hexdigest()
                if digest in used:
                    continue
                rows.append({"split": split, "key": key, "sha256": digest})
                used.add(digest)
                selected += 1
                if selected == count:
                    break
            if selected != count:
                raise ValueError(
                    f"Only {selected} distinct {split} images found, expected {count}"
                )
    return rows


def window_sums(mask):
    integral = cv2.integral(mask.astype(np.uint8))
    ys = np.arange(0, mask.shape[0] - CROP + 1, STEP)
    xs = np.arange(0, mask.shape[1] - CROP + 1, STEP)
    y, x = np.meshgrid(ys, xs, indexing="ij")
    sums = integral[y + CROP, x + CROP] - integral[y, x + CROP]
    sums -= integral[y + CROP, x] - integral[y, x]
    return sums


def select_crop(mask, want_edit, rng):
    if want_edit:
        sums = window_sums(mask)
        maximum = sums.max()
        if not maximum:
            return None
        eligible = sums >= min(64, maximum)
    else:
        expanded = cv2.dilate(mask.astype(np.uint8), MARGIN_KERNEL) > 0
        eligible = window_sums(expanded) == 0
    positions = np.argwhere(eligible)
    if len(positions):
        return tuple(
            int(coordinate) * STEP
            for coordinate in positions[rng.integers(len(positions))]
        )
    return None


def normalize(rgb):
    values = (rgb.astype(np.float32) / 255 - MEAN) / STD
    return values.transpose(2, 0, 1).copy()


class TrainingImages:
    def __init__(self, folder, keys, epoch=None):
        self.folder = folder
        self.keys = keys
        self.epoch = epoch
        self.db = None

    @staticmethod
    def decode(txn, key):
        image = cv2.imdecode(
            np.frombuffer(get_value(txn, "image", key), dtype=np.uint8),
            cv2.IMREAD_COLOR,
        )
        mask = cv2.imdecode(
            np.frombuffer(get_value(txn, "label", key), dtype=np.uint8),
            cv2.IMREAD_GRAYSCALE,
        )
        if (
            image is None
            or mask is None
            or image.shape[:2] != (512, 512)
            or mask.shape != (512, 512)
        ):
            raise ValueError(f"Invalid training image or mask at key {key}")
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB), mask > 0

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, index):
        if self.db is None:
            self.db = open_training(self.folder)
        key = self.keys[index]
        with self.db.begin() as txn:
            if self.epoch is None:
                image, mask = self.decode(txn, key)
                return normalize(image), mask[None].astype(np.float32)
            rng = np.random.default_rng([0, self.epoch, index])
            want_edit = rng.random() < 0.5
            for attempt in range(20):
                image, mask = self.decode(txn, key)
                corner = select_crop(mask, want_edit, rng)
                if corner is not None:
                    break
                if attempt < 19:
                    key = self.keys[int(rng.integers(len(self.keys)))]
            if corner is None:
                corner = select_crop(mask, True, rng)
            if corner is None:
                raise ValueError(f"No annotated training crop at key {key}")
        y, x = corner
        return normalize(image[y : y + CROP, x : x + CROP]), mask[
            None, y : y + CROP, x : x + CROP
        ].astype(np.float32)


def init_worker(_):
    cv2.setNumThreads(1)


def new_model():
    from segmentation_models_pytorch import Unet

    return Unet(encoder_name="resnet34", encoder_weights=None, in_channels=3, classes=1)


def validation_score(hist):
    _, f1, iou = curves(hist)
    threshold = max(
        THRESHOLDS, key=lambda value: (f1[np.float16(value).view(np.uint16)], value)
    )
    code = np.float16(threshold).view(np.uint16)
    return {
        "threshold": threshold,
        "val_F1": float(f1[code]),
        "val_IoU": float(iou[code]),
    }


def save_checkpoint(torch, data, path):
    temporary = path.with_suffix(".tmp")
    torch.save(data, temporary)
    temporary.replace(path)


def train(root, work, test_hashes):
    import torch
    from safetensors.torch import load_file
    from torch.nn import functional as F
    from torch.utils.data import DataLoader

    folder = root / "DocTamper" / "DocTamperV1-TrainingSet"
    if not (folder / "data.mdb").is_file():
        raise FileNotFoundError(f"Training LMDB is required at {folder / 'data.mdb'}")
    encoder = root / "runs" / "benchmark_encoder" / "model.safetensors"
    if not encoder.is_file():
        from huggingface_hub import hf_hub_download

        encoder = Path(
            hf_hub_download(
                ENCODER_REPO, "model.safetensors", revision=ENCODER_REVISION
            )
        )
    encoder_digest = file_hash(encoder)
    if encoder_digest != ENCODER_SHA256:
        raise ValueError(f"ImageNet encoder checksum mismatch for {encoder}")
    spec = {
        "source": "local reproduction",
        "phase2_commit": PHASE2,
        "architecture": "resnet34_unet",
        "selection_seed": 42,
        "train_seed": 0,
        "batch_size": 32,
        "learning_rate": 0.0003,
        "weight_decay": 0.0001,
        "epochs": 8,
        "train_count": TRAIN_COUNT,
        "val_count": VAL_COUNT,
        "encoder_repo": ENCODER_REPO,
        "encoder_revision": ENCODER_REVISION,
        "encoder_sha256": encoder_digest,
        "test_set_sha256": spec_key(sorted(test_hashes)),
        "torch": torch.__version__,
        "implementation_sha256": file_hash(Path(__file__)),
    }
    destination = work / "unet_training" / spec_key(spec)
    destination.mkdir(parents=True, exist_ok=True)
    manifest = destination / "training_manifest.csv"
    metadata_path = destination / "checkpoint.json"
    best_path = destination / "checkpoint.pth"
    log_path = destination / "training_log.csv"
    if metadata_path.is_file():
        return best_path, metadata_path, manifest, log_path

    print(
        "Auditing training and validation against the frozen test image hashes.",
        flush=True,
    )
    selected = choose_splits(folder, test_hashes)
    write_csv(manifest, selected)
    train_keys = [row["key"] for row in selected if row["split"] == "train"]
    val_keys = [row["key"] for row in selected if row["split"] == "val"]
    torch.manual_seed(spec["train_seed"])
    model = new_model()
    model.encoder.load_state_dict(load_file(str(encoder)))
    model.cuda()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=spec["learning_rate"], weight_decay=spec["weight_decay"]
    )
    scaler = torch.amp.GradScaler("cuda")
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=spec["learning_rate"],
        total_steps=spec["epochs"] * (len(train_keys) // spec["batch_size"]),
        pct_start=0.15,
        anneal_strategy="cos",
        cycle_momentum=False,
    )
    validation = DataLoader(
        TrainingImages(folder, val_keys),
        batch_size=16,
        num_workers=2,
        pin_memory=True,
        worker_init_fn=init_worker,
    )
    history = []
    checkpoints = sorted(destination.glob("epoch-*.pth"))
    if checkpoints:
        state = torch.load(checkpoints[-1], map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        scheduler.load_state_dict(state["scheduler"])
        history = state["history"]
        del state
        print(f"Resuming U-Net after {len(history)} completed epochs.", flush=True)

    for epoch in range(len(history), spec["epochs"]):
        loader = DataLoader(
            TrainingImages(folder, train_keys, epoch),
            batch_size=spec["batch_size"],
            shuffle=True,
            generator=torch.Generator().manual_seed(epoch),
            num_workers=4,
            pin_memory=True,
            drop_last=True,
            worker_init_fn=init_worker,
        )
        model.train()
        losses = []
        for step, (images, masks) in enumerate(loader, start=1):
            images, masks = (
                images.cuda(non_blocking=True),
                masks.cuda(non_blocking=True),
            )
            with torch.amp.autocast("cuda"):
                logits = model(images).float()
            probabilities = logits.sigmoid()
            bce = F.binary_cross_entropy_with_logits(logits, masks)
            dice = 1 - (2 * (probabilities * masks).sum() + 1) / (
                probabilities.sum() + masks.sum() + 1
            )
            loss = bce + dice
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            losses.append(float(loss.detach()))
            if step == 1 or step % 60 == 0:
                print(
                    f"U-Net epoch {epoch + 1}/{spec['epochs']}: {step}/{len(loader)} batches",
                    flush=True,
                )
        model.eval()
        pooled = np.zeros((2, BINS), dtype=np.int64)
        with torch.inference_mode():
            for images, masks in validation:
                with torch.amp.autocast("cuda"):
                    logits = model(images.cuda(non_blocking=True))
                maps = logits[:, 0].float().sigmoid().cpu().numpy()
                for heat, mask in zip(maps, masks[:, 0].numpy(), strict=True):
                    pooled += histogram(heat, mask > 0)
        row = dict(
            epoch=epoch + 1,
            train_loss=float(np.mean(losses)),
            **validation_score(pooled),
        )
        history.append(row)
        save_checkpoint(
            torch,
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "scheduler": scheduler.state_dict(),
                "history": history,
            },
            destination / f"epoch-{epoch + 1:02d}.pth",
        )
        write_csv(log_path, history)
        print(
            f"U-Net epoch {epoch + 1}: validation pooled F1={row['val_F1']:.4f}, threshold={row['threshold']:.3f}",
            flush=True,
        )

    best = max(history, key=lambda row: (row["val_F1"], -row["epoch"]))
    state = torch.load(
        destination / f"epoch-{best['epoch']:02d}.pth",
        map_location="cpu",
        weights_only=True,
    )
    save_checkpoint(torch, state["model"], best_path)
    write_json(
        metadata_path,
        {
            **spec,
            **best,
            "checkpoint_sha256": file_hash(best_path),
            "manifest_sha256": file_hash(manifest),
            "metric": "maximum validation pooled pixel F1 on the Phase 2 grid",
        },
    )
    return best_path, metadata_path, manifest, log_path
