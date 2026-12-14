"""Resume individual Kaggle ZIP ranges without modifying previous exports."""

import hashlib
import json
import shutil
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import lmdb
import requests
from filelock import FileLock

ARCHIVES = {"TestingSet": 4010692875, "FCD": 447177357, "SCD": 1943962497}
SIZES = {"TrainingSet": 120000, "TestingSet": 30000, "FCD": 2000, "SCD": 18000}
BASE = "https://www.kaggle.com/api/v1/datasets/download/dinmkeljiame/doctamper/"
CHUNK = 32 * 1024**2


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_db(path, split):
    with (
        lmdb.open(
            str(path), subdir=False, readonly=True, lock=False, readahead=False
        ) as db,
        db.begin() as txn,
    ):
        if int(txn.get(b"num-samples")) != SIZES[split]:
            raise ValueError(f"Wrong {split} count")
        for i in [0, SIZES[split] - 1]:
            if not all(txn.get(f"{k}-{i:09d}".encode()) for k in ("image", "label")):
                raise ValueError(f"Missing {split}/{i}")


def fetch(folder, url, total, start):
    stop = min(start + CHUNK, total)
    part = folder / f"{start:012d}.part"
    for retry in range(12):
        have = part.stat().st_size if part.is_file() else 0
        low = start + have
        if low == stop:
            return part
        if low > stop:
            raise ValueError(f"Oversize range {part}")
        try:
            hdr = {"Range": f"bytes={low}-{stop - 1}", "Accept-Encoding": "identity"}
            with requests.get(
                url, stream=True, headers=hdr, timeout=(12, 40)
            ) as response:
                if (
                    response.status_code != 206
                    or response.headers.get("Content-Range")
                    != f"bytes {low}-{stop - 1}/{total}"
                ):
                    raise OSError(f"Unexpected range HTTP {response.status_code}")
                with part.open("ab") as f:
                    for data in response.iter_content(512 * 1024):
                        if f.tell() + len(data) > stop - start:
                            raise ValueError("Oversize response")
                        f.write(data)
                if part.stat().st_size == stop - start:
                    return part
        except (OSError, requests.RequestException) as exc:
            print(
                f"retry {folder.name}/{low} {retry + 1} {type(exc).__name__}",
                flush=True,
            )
            time.sleep(min(2**retry, 10))
    raise OSError(f"Cannot download {part}")


def download(root):
    base = root / "runs/full_evaluation/downloads"
    base.mkdir(parents=True, exist_ok=True)
    with FileLock(str(base / "download.lock"), timeout=0):
        for split, total in ARCHIVES.items():
            name = "DocTamperV1-" + split
            dest = root / "DocTamper" / name / "data.mdb"
            if dest.exists():
                check_db(dest, split)
                print("Verified local", split, flush=True)
                continue
            url = BASE + name + "%2Fdata.mdb"
            folder = base / split
            folder.mkdir(exist_ok=True)
            if shutil.disk_usage(base).free < 4 * total:
                raise OSError(f"Not enough space for {split}")
            archive = folder / "source.zip"
            if not archive.exists():
                starts = list(range(0, total, CHUNK))
                parts = {}
                with ThreadPoolExecutor(10) as pool:
                    futures = {
                        pool.submit(fetch, folder, url, total, n): n for n in starts
                    }
                    for i, f in enumerate(as_completed(futures), 1):
                        parts[futures[f]] = f.result()
                        if i % 10 == 0 or i == len(starts):
                            print(split, i, "/", len(starts), flush=True)
                tmp = folder / "assembly.tmp"
                with tmp.open("wb") as f:
                    for n in starts:
                        with parts[n].open("rb") as src:
                            shutil.copyfileobj(src, f, 1024**2)
                if tmp.stat().st_size != total:
                    raise OSError("ZIP length mismatch")
                tmp.replace(archive)
            dest.parent.mkdir(exist_ok=True, parents=True)
            tmp = dest.with_suffix(".download")
            try:
                with zipfile.ZipFile(archive) as z:
                    (member,) = [
                        m for m in z.infolist() if Path(m.filename).name == "data.mdb"
                    ]
                    if member.file_size > 2 * total:
                        raise ValueError("Unexpected member size")
                    # Reading to EOF verifies the archive member's CRC.
                    with z.open(member) as src, tmp.open("wb") as f:
                        shutil.copyfileobj(src, f, 1024**2)
                    if tmp.stat().st_size != member.file_size:
                        raise OSError("LMDB size mismatch")
                check_db(tmp, split)
            except (zipfile.BadZipFile, ValueError, lmdb.Error):
                folder.rename(base / f"{split}-invalid-{time.time_ns()}")
                raise
            info = dict(
                split=split,
                url=url,
                bytes=total,
                sha256=digest(archive),
                data_sha256=digest(tmp),
                count=SIZES[split],
                crc=member.CRC,
            )
            receipt = folder / "source.json"
            receipt.with_suffix(".tmp").write_text(json.dumps(info, indent=2))
            receipt.with_suffix(".tmp").replace(receipt)
            if dest.exists():
                raise FileExistsError(dest)
            tmp.rename(dest)
            for n in range(0, total, CHUNK):
                (folder / f"{n:012d}.part").unlink(missing_ok=True)
            print("Ready", split, info, flush=True)


if __name__ == "__main__":
    import sys

    download(Path(sys.argv[1]))
