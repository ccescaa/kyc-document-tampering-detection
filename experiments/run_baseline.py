r"""
Baseline B0: Run inference with the official TruFor weights without fine-tuning.
Save each image's predictions in a separate npz file (map / conf / score). Skip existing files to resume interrupted runs.
Write elapsed time and GPU memory usage to results.csv and progress to log.txt.

Usage:
    python -m experiments.run_baseline --data D:\DocGuard_data\subsets\FCD_raw --limit 20     # Trial run
    python -m experiments.run_baseline --data D:\DocGuard_data\subsets\FCD_raw
"""
import os
import csv
import time
import glob
from pathlib import Path
from core.detector import Detector
from filelock import FileLock
import argparse

import numpy as np
import torch
from PIL import Image

parser = argparse.ArgumentParser()
parser.add_argument('--data', required=True)                                    # Directory exported by experiments.prepare_data
parser.add_argument('--out_root', default=r'D:\DocGuard_data\runs\B0')
parser.add_argument('--trufor', default=r'D:\DocGuard_data\TruFor\TruFor_train_test')  # Official TruFor code (kept outside this repository)
parser.add_argument('--weights', default='pretrained_models/weights/trufor.pth.tar')
parser.add_argument('--max_side', type=int, default=2048)   # On an 8 GB GPU, 2048x2048 uses about 7.3 GB. Downscale larger images first.
parser.add_argument('--limit', type=int, default=0)        # If > 0, process only the first limit images for a timing test.
args = parser.parse_args()

# ---------- Load the official TruFor model ----------

files = sorted(glob.glob(os.path.join(args.data, 'images', '*')))
manifest = Path(args.data) / 'meta.csv'
if manifest.exists():
    with manifest.open(newline='') as handle:
        files = [str(manifest.parent / 'images' / row['file']) for row in csv.DictReader(handle)]
if not files:
    raise ValueError(f'No input images in {args.data}')
if args.limit > 0:
    files = files[:args.limit]
out_dir = os.path.join(args.out_root, os.path.basename(os.path.normpath(args.data)))
os.makedirs(os.path.join(out_dir, 'maps'), exist_ok=True)
csv_path = os.path.join(out_dir, 'results.csv')
run_lock = FileLock(os.path.join(out_dir, 'inference.lock'), timeout=0)
run_lock.acquire()
log = open(os.path.join(out_dir, 'log.txt'), 'a', encoding='utf-8')

done = set()
if os.path.exists(csv_path):
    with open(csv_path) as f:
        done = {r['file'] for r in csv.DictReader(f)}
new_csv = not os.path.exists(csv_path)
fcsv = open(csv_path, 'a', newline='')
writer = csv.writer(fcsv)
if new_csv:
    writer.writerow(['file', 'h', 'w', 'score', 'seconds', 'peak_mem_gb'])

todo = [f for f in files if os.path.basename(f) not in done]
msg = '%s | total %d, already done %d, to run %d' % (time.strftime('%H:%M:%S'), len(files), len(files) - len(todo), len(todo))
print(msg); log.write(msg + '\n'); log.flush()

if todo:
    detector = Detector(args.trufor, args.weights, args.max_side)

t_start = time.time()
report_at = {max(1, int(len(todo) * p)): p for p in (0.1, 0.5, 1.0)}
for k, f in enumerate(todo, 1):
    img = np.array(Image.open(f).convert('RGB'))
    h, w = img.shape[:2]
    loc, conf, score, sec = detector.predict(img)
    name = os.path.basename(f)
    map_path = Path(out_dir) / 'maps' / (Path(name).stem + '.npz')
    temporary = map_path.with_suffix('.tmp')
    with temporary.open('wb') as handle:
        np.savez_compressed(handle, map=loc, conf=conf, score=score)
    temporary.replace(map_path)
    writer.writerow([name, h, w, round(score, 5), round(sec, 4), round(torch.cuda.max_memory_allocated() / 1e9, 3)])
    fcsv.flush()

    if k in report_at:
        el = time.time() - t_start
        msg = '%s | %3d%% (%d/%d) elapsed %.1f min, remaining ~%.1f min' % (
            time.strftime('%H:%M:%S'), int(report_at[k] * 100), k, len(todo), el / 60, el / k * (len(todo) - k) / 60)
        print(msg); log.write(msg + '\n'); log.flush()

fcsv.close()
log.close()
run_lock.release()
print('outputs in', out_dir)
