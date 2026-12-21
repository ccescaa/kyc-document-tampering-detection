"""Offline checks for the formal01 publication. Only the Python standard library is needed."""
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "results/full_evaluation"
MAN = BASE / "manifests"
CMP = BASE / "comparison/formal01"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def audit_data():
    for rel, expected in read(MAN / "seal.json")["files"].items():
        check(sha(MAN / rel.replace(chr(92), "/")) == expected, rel)
    splits = defaultdict(set)
    for r in records(MAN / "v2/manifest.csv"):
        splits[r["split"]].add(r["image_sha256"])
    test = splits["test"] | splits["scd"] | splits["fcd"]
    test.update(r["sha256"] for r in records(MAN / "receipts.csv") if r["split"] == "test")
    check(len(splits["train"]) == 16883 and len(splits["val"]) == 1966, "V2 counts")
    check(splits["train"].isdisjoint(splits["val"] | test)
          and splits["val"].isdisjoint(test), "Overlap between V2 roles")


def audit_run(version, folder):
    out = BASE / folder / "formal01"
    verified = read(out / "verified.json")
    frozen = read(out / "frozen.json")
    check(verified["seal"] == sha(MAN / "seal.json") == frozen["manifest"], "Data seal")
    check(verified["thresholds"] == sha(out / "frozen.json"), "Policy")
    check(verified["model_hashes"] == sha(out / "models.json"), "Models")
    check(frozen["validation_keys"] == read(MAN / version / "validation_keys.json"), "Validation")
    for filename, expected in verified["hashes"].items():
        check(sha(out / filename) == expected, filename)
    check(sha(out / "summary.csv") == read(CMP / "sources.json")[version], "Source table")
    inputs, scores = {}, defaultdict(list)
    for filename in ("pages.csv", "clean_crops.csv"):
        for r in records(out / filename):
            group = (r["task"], r["split"], r["condition"])
            model = r["model"]
            uid = group + (r["key"], r["occurrence"], filename)
            pair = inputs.setdefault(uid, {})
            check(model not in pair, "Duplicate prediction")
            check(float(r["threshold"]) == frozen[model]["fixed"], "Threshold")
            pair[model] = (r["input_sha256"], r["mask_sha256"], r["cluster"], r["image_sha256"])
            if filename == "pages.csv":
                scores[group, model].append(float(r["F1"]))
    check(len(inputs) == 20887, "Wrong number of pairs")
    for pair in inputs.values():
        check(pair["trufor"] == pair["unet"], "Mismatched model inputs")
    compared = set()
    for r in records(CMP / "head_to_head.csv"):
        if r["protocol"] != version:
            continue
        group = (r["task"], r["split"], r["condition"])
        compared.add(group)
        means = {}
        for m in ("unet", "trufor"):
            vals = scores[group, m]
            check(len(vals) == int(r["n"]), group)
            means[m] = math.fsum(vals) / len(vals)
            check(math.isclose(means[m], float(r[m + "_mean_F1"]), abs_tol=1e-10), group)
        check(math.isclose(means["unet"] - means["trufor"],
                           float(r["mean_F1_unet_minus_trufor"]), abs_tol=1e-10), group)
    check(len(compared) == 14, "Incomplete comparison")
    print(version, "verified", len(inputs) * 2, "rows,", len(compared), "paired mean F1 contrasts")
    return inputs


if __name__ == "__main__":
    audit_data()
    evidence = read(CMP / "crosscheck.json")
    for file in ("protocols", "head_to_head"):
        check(sha(CMP / (file + ".csv")) == evidence[file + "_sha256"], file)
    check(audit_run("v1", "v1_reproduction") == audit_run("v2", "v2_deduplicated"),
          "Mismatched protocols")
    print("Passed. V2 splits are hash-disjoint and both protocols use identical test inputs.")
