"""
Evaluate baseline localization results and write tables and plots to results/
Compute pixel-level metrics using both methods:
  (1) Average per-image F1@0.5, IoU@0.5 and pixel AUC.
  (2) Follow the DocTamper paper: pool pixel counts for IoU and compute F from mean per-image precision and recall.
Image-level AUC is undefined because all DocTamper images are tampered with. Report only detection scores and the fraction with score > 0.5.

Usage:
    python -m experiments.evaluate --sets FCD_raw FCD_q75 TestingSet_raw TestingSet_q75
"""
import os
import csv
import argparse

import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score

parser = argparse.ArgumentParser()
parser.add_argument('--sets', nargs='+', required=True)
parser.add_argument('--data_root', default=r'D:\DocGuard_data\subsets')
parser.add_argument('--run_root', default=r'D:\DocGuard_data\runs\B0')
parser.add_argument('--out', default='results')
parser.add_argument('--thr', type=float, default=0.5)
args = parser.parse_args()
os.makedirs(args.out, exist_ok=True)

# Bin by tampered area as a fraction of the full image.
AREA_BINS = [(0, 0.005, 'small(<0.5%)'), (0.005, 0.02, 'medium(0.5-2%)'), (0.02, 1.01, 'large(>2%)')]


def per_image(pred, gt):
    pb = pred >= args.thr
    tp = np.logical_and(pb, gt).sum()
    fp = np.logical_and(pb, ~gt).sum()
    fn = np.logical_and(~pb, gt).sum()
    p = tp / (tp + fp + 1e-8)
    r = tp / (tp + fn + 1e-8)
    f1 = 2 * p * r / (p + r + 1e-8)
    iou = tp / (tp + fp + fn + 1e-8)
    # Subsample pixels at regular intervals to speed up sklearn AUC on large inputs.
    step = max(1, int(np.sqrt(gt.size / 200000)))
    g, s = gt[::step, ::step].ravel(), pred[::step, ::step].ravel()
    auc = roc_auc_score(g, s) if 0 < g.sum() < g.size else np.nan
    return dict(p=p, r=r, f1=f1, iou=iou, auc=auc, tp=tp, fp=fp, fn=fn)


summary, all_rows = [], {}
for name in args.sets:
    data_dir = os.path.join(args.data_root, name)
    run_dir = os.path.join(args.run_root, name)
    with open(os.path.join(data_dir, 'meta.csv')) as f:
        meta = {os.path.splitext(r['file'])[0]: r for r in csv.DictReader(f)}
    with open(os.path.join(run_dir, 'results.csv')) as f:
        res = {os.path.splitext(r['file'])[0]: r for r in csv.DictReader(f)}

    missing = sorted(set(meta) - set(res))
    if missing:
        raise ValueError(f"{name}: missing predictions {missing}")
    rows = []
    for key, m in meta.items():
        pred = np.load(os.path.join(run_dir, 'maps', key + '.npz'))['map'].astype(np.float32)
        gt = cv2.imread(os.path.join(data_dir, 'masks', key + '.png'), 0) > 0
        d = per_image(pred, gt)
        d.update(key=key, type=m['type'], ratio=float(m['tamper_ratio']),
                 score=float(res[key]['score']), sec=float(res[key]['seconds']))
        rows.append(d)
    all_rows[name] = rows
    print('%s: evaluated %d images' % (name, len(rows)))

    def summarize(rs, group):
        tp = sum(r['tp'] for r in rs); fp = sum(r['fp'] for r in rs); fn = sum(r['fn'] for r in rs)
        P = np.mean([r['p'] for r in rs]); R = np.mean([r['r'] for r in rs])
        return dict(set=name, group=group, n=len(rs),
                    F1=np.mean([r['f1'] for r in rs]), IoU=np.mean([r['iou'] for r in rs]),
                    AUC=np.nanmean([r['auc'] for r in rs]),
                    DT_P=P, DT_R=R, DT_F=2 * P * R / (P + R + 1e-8), DT_IoU=tp / (tp + fp + fn + 1e-8),
                    score_mean=np.mean([r['score'] for r in rs]),
                    det_rate=np.mean([r['score'] > 0.5 for r in rs]),
                    sec_per_img=np.mean([r['sec'] for r in rs]))

    summary.append(summarize(rows, 'all'))
    for t in sorted({r['type'] for r in rows}):
        summary.append(summarize([r for r in rows if r['type'] == t], 'type=' + t))
    for lo, hi, lab in AREA_BINS:
        sub = [r for r in rows if lo <= r['ratio'] < hi]
        if sub:
            summary.append(summarize(sub, 'area=' + lab))

# ---------- Tables ----------
cols = ['set', 'group', 'n', 'F1', 'IoU', 'AUC', 'DT_P', 'DT_R', 'DT_F', 'DT_IoU', 'score_mean', 'det_rate', 'sec_per_img']
with open(os.path.join(args.out, 'b0_metrics.csv'), 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(cols)
    for s in summary:
        w.writerow([s[c] if isinstance(s[c], (str, int)) else round(float(s[c]), 4) for c in cols])
fmt = lambda v, wd: ('%-*s' % (wd, v)) if isinstance(v, (str, int)) else ('%-*.3f' % (wd, v))
widths = [15, 20] + [9] * (len(cols) - 2)
print('\n' + ' '.join('%-*s' % (wd, c) for c, wd in zip(cols, widths)))
for s in summary:
    print(' '.join(fmt(s[c], wd) for c, wd in zip(cols, widths)))

# ---------- Figure 1: F1 by tampering type ----------
fig, ax = plt.subplots(figsize=(8, 4.5))
types = ['CM', 'SP', 'GE']
width = 0.8 / len(args.sets)
for i, name in enumerate(args.sets):
    vals = [next((s['F1'] for s in summary if s['set'] == name and s['group'] == 'type=' + t), 0) for t in types]
    ax.bar(np.arange(len(types)) + i * width, vals, width, label=name)
ax.set_xticks(np.arange(len(types)) + width * (len(args.sets) - 1) / 2)
ax.set_xticklabels(['copy-move', 'splicing', 'generation'])
ax.set_ylabel(f'pixel F1 @ {args.thr:g}')
ax.set_title('TruFor B0 on DocTamper subsets')
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(args.out, 'b0_f1_by_type.png'), dpi=150)
plt.close()

# ---------- Figure 2: Two examples per score tier (high, medium, low) for each dataset ----------
for name, rows in all_rows.items():
    rs = sorted(rows, key=lambda r: r['f1'])
    picks = [rs[-1], rs[-2], rs[len(rs) // 2], rs[len(rs) // 2 + 1], rs[1], rs[0]]
    data_dir = os.path.join(args.data_root, name)
    run_dir = os.path.join(args.run_root, name)
    fig, axes = plt.subplots(len(picks), 3, figsize=(12, 3.2 * len(picks)))
    for row, r in zip(axes, picks):
        img_file = [x for x in os.listdir(os.path.join(data_dir, 'images')) if x.startswith(r['key'])][0]
        img = cv2.cvtColor(cv2.imread(os.path.join(data_dir, 'images', img_file)), cv2.COLOR_BGR2RGB)
        gt = cv2.imread(os.path.join(data_dir, 'masks', r['key'] + '.png'), 0)
        pred = np.load(os.path.join(run_dir, 'maps', r['key'] + '.npz'))['map'].astype(np.float32)
        row[0].imshow(img); row[0].set_title('#%s  %s  score=%.2f' % (r['key'], r['type'], r['score']))
        row[1].imshow(gt, cmap='gray'); row[1].set_title('ground truth')
        row[2].imshow(pred, cmap='jet', vmin=0, vmax=1); row[2].set_title('TruFor map  F1=%.2f' % r['f1'])
        for a in row:
            a.axis('off')
    plt.tight_layout()
    plt.savefig(os.path.join(args.out, 'b0_examples_%s.png' % name), dpi=110)
    plt.close()
print('saved tables and figures to', args.out)
