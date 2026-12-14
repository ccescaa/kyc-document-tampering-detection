"""Notebook 03 keys in manifest order, notebook 01 receipt crops and hash audit."""

import hashlib
import random
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations

import cv2
import lmdb
import numpy as np

from .common import (
    OUTPUT,
    PROTOCOLS,
    digest,
    fingerprint,
    key,
    load,
    rows,
    save,
    table,
)
from .download import SIZES, check_db, download

PLAN = {
    "TrainingSet": ("train", 20000),
    "TestingSet": ("test", 4000),
    "FCD": ("fcd", 2000),
    "SCD": ("scd", 3000),
}
FOLDERS = {s: "DocTamperV1-" + s for s in PLAN}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def area_bin(pixels):
    return (
        "<0.5%"
        if pixels < 512**2 * 0.005
        else "0.5-2%"
        if pixels <= 512**2 * 0.02
        else ">2%"
    )


def decode(image, label):
    rgb = cv2.imdecode(np.frombuffer(image, np.uint8), cv2.IMREAD_COLOR)
    mask = cv2.imdecode(np.frombuffer(label, np.uint8), cv2.IMREAD_GRAYSCALE)
    if (
        rgb is None
        or mask is None
        or rgb.shape != (512, 512, 3)
        or mask.shape != (512, 512)
    ):
        raise ValueError("Invalid 512x512 image/mask")
    return cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB), mask > 0


def pair(txn, k):
    return tuple(txn.get(f"{p}-{int(k):09d}".encode()) for p in ("image", "label"))


def scan(path, source):
    role, n = PLAN[source]
    records = []
    with (
        lmdb.open(
            str(path), subdir=False, readonly=True, lock=False, readahead=False
        ) as db,
        db.begin() as txn,
    ):
        selected = random.Random(42).sample(range(int(txn.get(b"num-samples"))), n)
        for k in selected:
            image, label = pair(txn, k)
            if not image or not label:
                raise ValueError(f"Missing {source}/{k}")
            fmt = (
                "JPEG"
                if image[:2] == b"\xff\xd8"
                else "PNG"
                if image[:4] == b"\x89PNG"
                else "OTHER"
            )
            split = "excluded_nonjpeg" if role == "train" and fmt != "JPEG" else role
            rgb, mask = decode(image, label)
            px = int(mask.sum())
            if not 0 < px < mask.size:
                raise ValueError(f"Invalid mask for {source}/{k}")
            records.append(
                dict(
                    folder=FOLDERS[source],
                    split=split,
                    key=k,
                    fmt=fmt,
                    width=512,
                    height=512,
                    img_bytes=len(image),
                    tamper_px=px,
                    tamper_pct=100 * px / mask.size,
                    n_regions=cv2.connectedComponents(mask.astype(np.uint8))[0] - 1,
                    area_bin=area_bin(px),
                    image_sha256=sha(image),
                    mask_sha256=sha(label),
                )
            )
    if source == "TrainingSet":
        pool = [r for r in records if r["split"] == "train"]
        for i in np.random.RandomState(42).choice(len(pool), len(pool), replace=False)[
            :2000
        ]:
            pool[i]["split"] = "val"
    return records


def partition(records):
    return {
        s: [r for r in records if r["split"] == s]
        for s in ("train", "val", "test", "fcd", "scd")
    }


def deduplicate(records, extra=()):
    """Keep held-out distribution intact. Validation has priority over training."""
    groups = partition(records)
    kept = set()
    seen = {h: "sroie" for h in extra}
    excluded = []
    for split in ["test", "fcd", "scd", "val", "train"]:
        for r in groups[split]:
            h = r["image_sha256"]
            if split in ("val", "train") and h in seen:
                excluded.append(
                    dict(split=split, key=r["key"], image_sha256=h, kept=seen[h])
                )
            else:
                kept.add((split, r["key"]))
                seen.setdefault(h, f"{split}/{r['key']}")
    return [r for r in records if (r["split"], r["key"]) in kept], excluded


def audit(records, extra=()):
    pools = partition(records)
    sets = {s: {r["image_sha256"] for r in g} for s, g in pools.items()}
    sets["sroie"] = set(extra)
    duplicates = {s: len(g) - len(sets[s]) for s, g in pools.items()}
    overlaps = {a + "__" + b: len(sets[a] & sets[b]) for a, b in combinations(sets, 2)}
    return dict(
        counts=dict(Counter(r["split"] for r in records)),
        duplicates=duplicates,
        overlaps=overlaps,
        train_vs_first_1000_val=len(
            sets["train"] & {r["image_sha256"] for r in pools["val"][:1000]}
        ),
    )


def require_clean(result):
    if any(result["duplicates"][s] for s in ("train", "val")) or any(
        n for k, n in result["overlaps"].items() if k.startswith(("train__", "val__"))
    ):
        raise ValueError("Leakage in V2")


def positions(n):
    p = list(range(0, n - 511, 512))
    if p[-1] + 512 < n:
        p.append((n - 512) // 8 * 8)
    return p


def mask_for(im, annotations):
    mask = np.zeros((im["height"], im["width"]), np.uint8)
    for a in annotations:
        if a["category_id"] == 2:
            for pts in a["segmentation"]:
                cv2.fillPoly(mask, [np.array(pts, np.int32).reshape(-1, 2)], 1)
    return mask


def receipt_info(src, split):
    data = load(src / f"sroie_{split}_1011.json")
    byid = defaultdict(list)
    for a in data["annotations"]:
        byid[a["image_id"]].append(a)
    return {im["file_name"]: (im, byid[im["id"]]) for im in data["images"]}


def receipts(src):
    rng = np.random.default_rng(42)
    selected = []
    sources = []
    for split in ("train", "test"):
        for name, (im, anns) in receipt_info(src, split).items():
            path = src / split / name
            h, w = im["height"], im["width"]
            data = path.read_bytes()
            rgb = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if rgb is None or rgb.shape[:2] != (h, w):
                raise ValueError(f"Bad receipt {name}")
            parent = sha(data)
            sources.append(
                dict(
                    split=split,
                    file=name,
                    sha256=parent,
                    width=w,
                    height=h,
                    usable=int(min(h, w) >= 512),
                    annotation=key(anns),
                )
            )
            if min(h, w) < 512:
                continue
            m = mask_for(im, anns)
            boxes = [
                (y, x, int(m[y : y + 512, x : x + 512].sum()))
                for y in positions(h)
                for x in positions(w)
            ]
            for candidates, limit in [
                ([b for b in boxes if b[2] >= 100], 4),
                ([b for b in boxes if not b[2]], 2),
            ]:
                for idx in rng.permutation(len(candidates))[:limit]:
                    y, x, px = candidates[idx]
                    if split == "test":
                        tile = cv2.cvtColor(
                            rgb[y : y + 512, x : x + 512], cv2.COLOR_BGR2RGB
                        )
                        selected.append(
                            dict(
                                folder="sroie/test",
                                split="sroie",
                                key=f"{name}_{y}_{x}",
                                file=name,
                                parent_sha256=parent,
                                x=x,
                                y=y,
                                width=512,
                                height=512,
                                tamper_px=px,
                                area_bin=area_bin(px) if px else "clean",
                                image_sha256=sha(tile.tobytes()),
                                mask_sha256=sha(m[y : y + 512, x : x + 512].tobytes()),
                            )
                        )
    return selected, sources


def source_id(path):
    stat = path.stat()
    return [stat.st_size, stat.st_mtime_ns]


def prepare(log):
    cv2.setNumThreads(1)
    download(log.root)
    work = log.work / "manifests"
    algorithm = fingerprint("full_eval/data.py")
    raw = []
    inputs = {}
    for name in PLAN:
        path = log.root / "DocTamper" / FOLDERS[name] / "data.mdb"
        check_db(path, name)
        out = work / "sources" / (name + ".csv")
        meta = out.with_suffix(".json")
        info = load(meta) if meta.exists() else {}
        signature = [algorithm, *source_id(path)]
        if (
            info.get("file") != signature
            or not out.exists()
            or info["csv"] != digest(out)
        ):
            log.event("scanning", source=name)
            table(out, scan(path, name))
            info = dict(
                file=signature,
                csv=digest(out),
                database_sha256=digest(path),
                n=SIZES[name],
            )
            save(meta, info)
        raw.extend(rows(out))
        inputs[name] = info
        log.event("verified", source=name, sha256=info["csv"])
    src = log.root / "sroie"
    tiles = work / "sroie_test.csv"
    pages = work / "receipts.csv"
    receipt_signature = key(
        [
            algorithm,
            [(p.name, source_id(p)) for p in sorted(src.rglob("*")) if p.is_file()],
        ]
    )
    stamp = work / "receipts.json"
    info = load(stamp) if stamp.exists() else {}
    if info.get("source") != receipt_signature or any(
        not p.exists() or digest(p) != info[p.name] for p in [tiles, pages]
    ):
        selected, sources = receipts(src)
        table(tiles, selected)
        table(pages, sources)
        info = {
            "source": receipt_signature,
            tiles.name: digest(tiles),
            pages.name: digest(pages),
        }
        save(stamp, info)
    inputs["receipts"] = info
    extra = {r["sha256"] for r in rows(pages) if r["split"] == "test"}
    clean, excluded = deduplicate(raw, extra)
    groups = partition(raw)
    if [len(v) for v in groups.values()] != [17675, 2000, 4000, 2000, 3000]:
        raise ValueError("Phase 2 split count mismatch")
    grid = sorted(
        np.random.default_rng(0)
        .choice([int(r["key"]) for r in groups["test"]], 1000, replace=False)
        .tolist()
    )
    hashes = Counter(r["image_sha256"] for r in raw if r["split"] != "excluded_nonjpeg")
    table(work / "duplicates.csv", [r for r in raw if hashes[r["image_sha256"]] > 1])
    table(work / "excluded_v2.csv", excluded)
    for version, items in [("v1", raw), ("v2", clean)]:
        dest = work / version
        table(dest / "manifest.csv", items)
        save(
            dest / "split_keys.json",
            {
                s: sorted(int(r["key"]) for r in items if r["split"] == s)
                for s in sorted({r["split"] for r in items})
            },
        )
        save(dest / "grid_keys.json", grid)
        save(
            dest / "validation_keys.json",
            [int(r["key"]) for r in partition(items)["val"][:1000]],
        )
    seal = {
        str(p.relative_to(work)): digest(p)
        for p in sorted(work.rglob("*"))
        if p.is_file() and p.name != "seal.json"
    }
    save(work / "seal.json", dict(files=seal, inputs=inputs, algorithm=algorithm))
    return verify(log)


def verify(log):
    work = log.work / "manifests"
    seal = load(work / "seal.json")
    for name, h in seal["files"].items():
        if digest(work / name) != h:
            raise ValueError(f"Changed data inventory {name}. Run prepare.")
    if seal["algorithm"] != fingerprint("full_eval/data.py"):
        raise ValueError("Manifest code changed. Run prepare.")
    for s in PLAN:
        if (
            source_id(log.root / "DocTamper" / FOLDERS[s] / "data.mdb")
            != seal["inputs"][s]["file"][1:]
        ):
            raise ValueError(f"Changed database {s}. Run prepare.")
    src = log.root / "sroie"
    if (
        key(
            [
                seal["algorithm"],
                [(p.name, source_id(p)) for p in sorted(src.rglob("*")) if p.is_file()],
            ]
        )
        != seal["inputs"]["receipts"]["source"]
    ):
        raise ValueError("Changed receipt sources. Run prepare.")
    tiles = rows(work / "sroie_test.csv")
    pages = rows(work / "receipts.csv")
    extra = {p["sha256"] for p in pages if p["split"] == "test"}
    report = {}
    for v in PROTOCOLS:
        dest = work / v
        records = rows(dest / "manifest.csv")
        result = audit(records, extra)
        report[v] = result
        if v == "v2":
            require_clean(result)
        ids = load(dest / "grid_keys.json")
        if len(set(ids)) != 1000 or not set(ids) <= {
            int(r["key"]) for r in records if r["split"] == "test"
        }:
            raise ValueError("Grid keys do not match test")
        if result["counts"]["val"] < 1000:
            raise ValueError("Not enough validation data")
    if len(pages) != 986 or len(extra) != 360:
        raise ValueError("Unexpected receipt cohort")
    report["receipts"] = dict(
        test=len(extra),
        usable=len({r["file"] for r in tiles}),
        crops=len(tiles),
        edited=sum(int(r["tamper_px"]) > 0 for r in tiles),
        clean=sum(int(r["tamper_px"]) == 0 for r in tiles),
    )
    report["seal"] = digest(work / "seal.json")
    report["grid_hash"] = digest(work / "v1/grid_keys.json")
    report["removed"] = dict(
        Counter(r["split"] for r in rows(work / "excluded_v2.csv"))
    )
    folder = OUTPUT / "audit" / report["seal"][:16]
    save(folder / "audit.json", report)
    save(folder / "seal.json", seal)
    log.event("audit_ok", seal=report["seal"], result=str(folder))
    return report


class Reader:
    def __init__(self, root):
        self.root = root
        self.dbs = {}
        self.receipt_info = receipt_info(root / "sroie", "test")

    @lru_cache(maxsize=1)
    def receipt(self, name):
        data = (self.root / "sroie/test" / name).read_bytes()
        bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        return (
            cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
            mask_for(*self.receipt_info[name]),
            sha(data),
        )

    def get(self, r):
        if r["split"] == "sroie":
            image, truth, parent = self.receipt(r["file"])
            if parent != r["parent_sha256"]:
                raise ValueError("Receipt hash changed")
            y, x = int(r["y"]), int(r["x"])
            rgb = image[y : y + 512, x : x + 512].copy()
            mask = truth[y : y + 512, x : x + 512].astype(bool)
            hashes = sha(rgb.tobytes()), sha(mask.tobytes())
        else:
            folder = r["folder"]
            if folder not in self.dbs:
                self.dbs[folder] = lmdb.open(
                    str(self.root / "DocTamper" / folder),
                    readonly=True,
                    lock=False,
                    readahead=False,
                )
            with self.dbs[folder].begin() as txn:
                image, label = pair(txn, r["key"])
            hashes = sha(image), sha(label)
            rgb, mask = decode(image, label)
        if hashes != (r["image_sha256"], r["mask_sha256"]) or mask.sum() != int(
            r["tamper_px"]
        ):
            raise ValueError(f"Input hash mismatch {r['key']}")
        return rgb, mask

    def close(self):
        self.receipt.cache_clear()
        for db in self.dbs.values():
            db.close()
        self.dbs.clear()
