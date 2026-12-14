"""
DocTamper 数据准备
1. --check: 扫一遍整个 LMDB，检查张数、能否解码、图和 mask 尺寸是否一致、mask 取值、空 mask、重复图
2. 默认: 按篡改类型分层抽样 n 张，导出成 图片 + mask + meta.csv，方便后面推理和评估

用法:
    python prepare_data.py --subset FCD --check
    python prepare_data.py --subset FCD --n 500 --protocol raw
    python prepare_data.py --subset FCD --n 500 --protocol q75
"""
import os
import io
import csv
import json
import pickle
import random
import hashlib
import argparse
from collections import Counter

import cv2
import lmdb
import numpy as np
from PIL import Image

parser = argparse.ArgumentParser()
parser.add_argument('--data_root', default=r'D:\DocGuard_data\DocTamper')   # 放 DocTamperV1-xxx 文件夹的地方
parser.add_argument('--ref_root', default=r'D:\DocGuard_data\ref')         # 官方仓库的 tampering_types / pks
parser.add_argument('--out_root', default=r'D:\DocGuard_data\subsets')
parser.add_argument('--subset', default='FCD', choices=['TrainingSet', 'TestingSet', 'FCD', 'SCD'])
parser.add_argument('--n', type=int, default=500)
parser.add_argument('--protocol', default='raw', choices=['raw', 'q75'])
parser.add_argument('--seed', type=int, default=0)
parser.add_argument('--check', action='store_true')
args = parser.parse_args()

name = 'DocTamperV1-' + args.subset
env = lmdb.open(os.path.join(args.data_root, name), readonly=True, lock=False, readahead=False, meminit=False)
with env.begin() as txn:
    n_total = int(txn.get(b'num-samples'))
print(name, 'num-samples =', n_total)

# 官方给的每张图的篡改类型: CM=copy-move, SP=splicing, GE=generation
if args.subset == 'TrainingSet':
    types = dict.fromkeys(range(n_total), 'unlabelled')
else:
    with open(os.path.join(args.ref_root, 'tampering_types', name + '.pk'), 'rb') as f:
        types = pickle.load(f)


def read_sample(txn, i):
    img_bytes = txn.get(('image-%09d' % i).encode())
    lbl_bytes = txn.get(('label-%09d' % i).encode())
    img = Image.open(io.BytesIO(img_bytes))
    mask = cv2.imdecode(np.frombuffer(lbl_bytes, np.uint8), 0)
    return img_bytes, img, mask


def official_q75(img, record):
    # 照官方 dataloader 的测试协议: 先转灰度, 再按记录的质量因子连续 JPEG 压缩 1~3 次
    # record 里最后一个是最终质量, 前面的是更早的压缩
    im = img.convert('L')
    for q in record:
        buf = io.BytesIO()
        im.save(buf, 'JPEG', quality=int(q))
        buf.seek(0)
        im = Image.open(buf)
        im.load()
    return buf.getvalue()  # 直接存最后一次压缩出来的 jpg 字节, 不再二次编码


if args.check:
    # ---------- 完整性检查 ----------
    bad, size_mismatch, empty, nonbinary = [], [], [], []
    mask_vals = Counter()
    hashes = {}
    dup = []
    sizes, ratios = [], []
    with env.begin() as txn:
        for i in range(n_total):
            try:
                img_bytes, img, mask = read_sample(txn, i)
                w, h = img.size
            except Exception as e:
                bad.append(i)
                continue
            if mask is None or mask.shape != (h, w):
                size_mismatch.append(i)
                continue
            u = np.unique(mask)
            mask_vals.update(u.tolist() if len(u) <= 3 else ['>3 values'])
            if len(u) > 2:
                nonbinary.append(i)
            m = mask > 0
            if m.sum() == 0:
                empty.append(i)
            ratios.append(m.mean())
            sizes.append((h, w))
            md5 = hashlib.md5(img_bytes).hexdigest()
            if md5 in hashes:
                dup.append((hashes[md5], i))
            else:
                hashes[md5] = i
            if (i + 1) % 2000 == 0:
                print('  checked %d / %d' % (i + 1, n_total))
    hs = np.array([s[0] for s in sizes]); ws = np.array([s[1] for s in sizes]); ratios = np.array(ratios)
    report = {
        'subset': name, 'num_samples': n_total, 'num_type_labels': len(types),
        'type_counts': dict(Counter(types.values())),
        'decode_fail': len(bad), 'size_mismatch': len(size_mismatch),
        'nonbinary_mask': len(nonbinary), 'empty_mask': len(empty), 'duplicate_images': len(dup),
        'mask_values_seen': {str(k): v for k, v in mask_vals.items()},
        'height_min_med_max': [int(hs.min()), int(np.median(hs)), int(hs.max())],
        'width_min_med_max': [int(ws.min()), int(np.median(ws)), int(ws.max())],
        'tamper_ratio_mean': float(ratios.mean()),
        'tamper_ratio_p10_p50_p90': [float(np.percentile(ratios, p)) for p in (10, 50, 90)],
        'examples_dup': dup[:10], 'examples_empty': empty[:10],
    }
    os.makedirs(args.out_root, exist_ok=True)
    with open(os.path.join(args.out_root, 'check_%s.json' % args.subset), 'w') as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    raise SystemExit

# ---------- 分层抽样导出 ----------
records = None
if args.protocol == 'q75':
    with open(os.path.join(args.ref_root, 'pks', name + '_75.pk'), 'rb') as f:
        records = pickle.load(f)

from sampling import stratified_ids
chosen = stratified_ids(types, n_total, args.n, args.seed)

out_dir = os.path.join(args.out_root, '%s_%s' % (args.subset, args.protocol))
os.makedirs(os.path.join(out_dir, 'images'), exist_ok=True)
os.makedirs(os.path.join(out_dir, 'masks'), exist_ok=True)

rows = []
with env.begin() as txn:
    for i in chosen:
        img_bytes, img, mask = read_sample(txn, i)
        if mask is None or mask.shape != (img.height, img.width):
            raise ValueError(f'Invalid mask dimensions at {name}/{i}')
        mask = ((mask > 0) * 255).astype(np.uint8)
        if args.protocol == 'raw':
            fn = f'{i:06d}.' + {'JPEG': 'jpg', 'PNG': 'png'}[img.format]
            with open(os.path.join(out_dir, 'images', fn), 'wb') as f:
                f.write(img_bytes)
        else:
            fn = '%06d.jpg' % i
            with open(os.path.join(out_dir, 'images', fn), 'wb') as f:
                f.write(official_q75(img, records[i]))
        Image.fromarray(mask).save(os.path.join(out_dir, 'masks', '%06d.png' % i))
        rows.append([i, fn, types[i], img.size[1], img.size[0], round(float((mask > 0).mean()), 5)])

with open(os.path.join(out_dir, 'meta.csv'), 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['index', 'file', 'type', 'h', 'w', 'tamper_ratio'])
    w.writerows(rows)
print('saved %d samples to %s' % (len(rows), out_dir), Counter(r[2] for r in rows))
