# DocGuard 数据审计 · 2026-12-14

本地运行 `data01` 使用同伴的 [Notebook 03](https://github.com/ccescaa/kyc-document-tampering-detection/blob/f18365cb63e94ce118afd9b4e0a35001a8f3b684/03_doctamper_training_and_degradation.ipynb) 重建了抽样顺序。未拿到同伴的 Kaggle 输出，尚不能证明两端的清单逐字节一致。

## 结论

V1 中，训练集与 TestingSet 共享 157 个原图哈希，验证集与 TestingSet 共享 27 个。固定的 1,000 张退化测试图中有 998 个不同原图哈希，其中 42 个与训练集重合，8 个与验证池重合。这两组可能相交，不直接相加。V1 只用于复现。V2 适合用于主对比。

| 集合 | V1 行数 | V1 独立原图 | V2 行数 | V2 独立原图 |
|---|---:|---:|---:|---:|
| Train | 17,675 | 17,150 | 16,883 | 16,883 |
| Validation | 2,000 | 1,993 | 1,966 | 1,966 |
| TestingSet | 4,000 | 3,961 | 4,000 | 3,961 |
| FCD | 2,000 | 1,945 | 2,000 | 1,945 |
| SCD | 3,000 | 2,996 | 3,000 | 2,996 |

V1 训练集与验证池重合 110 个原图哈希，其中 58 个涉及实际用于选模型的前 1,000 行。V2 先保留全部测试数据，再按清单顺序保留验证、训练中的首个独立样本。V2 排除训练 792 行和验证 34 行。训练、验证与各测试来源间的原图 SHA-256 交集均为零。两版测试清单逐行相同。

测试集内部的 98 个重复行仍参与评分。区间估计以原始哈希为单位整组重采样。所有 DocTamper 抽样记录中，重复图像未发现不同掩膜字节。该核查只识别字节一致的图片，不能排除经过重编码或其他变换的近重复图片。

## 重建依据

1. 对四个 DocTamper LMDB 分别使用 Python Random(42) 抽取 20,000、4,000、2,000、3,000 个键。对抽中记录解码，检查大小、掩膜非空且非全正，计算原始图像与标注字节的 SHA-256。检查全库样本数和首尾键，未对全库 170,000 张图片逐张解码。
2. 训练池排除 325 张非 JPEG。按同伴的 pandas 随机种子 42 决定 2,000 个验证成员，按原始 manifest 行序取前 1,000 张验证。另用 pandas 重算并核对了 V1 的成员和行序。
3. 从 TestingSet 清单的原有顺序用 NumPy default_rng(0) 无放回选出 1,000 张后排序。不得先把 TestingSet 按键号排序。与旧的 500 张分层测试清单只重合 17 个编号。
4. T-SROIE 依 Notebook 01 顺序从 train 到 test 消耗同一随机数流，按原分辨率、8 像素对齐、512×512 裁剪。只保留 test 的结果。每张收据最多 4 个正裁剪和 2 个负裁剪，正样本要求至少 100 个编辑像素，负样本要求 0 个。986 张收据有 986 个不同的原图哈希。360 张测试收据中有 351 张尺寸合格，产生 1,236 个正裁剪和 651 个负裁剪。负裁剪只用来估计未编辑区域的误报，不能代表真实无篡改文档。
5. 旧的整页研究与新裁剪研究使用不同的推理和评价单位。旧的 50 张开发、120 张独立验证、360 张测试收据单列。V2 的正式阈值只用独立的 DocTamper 验证数据决定。

## 可追溯文件

[公开数据清单](../results/full_evaluation/manifests/)包含两版样本编号、来源、面积、哈希、排除项和原始校验文件。

- [审计结果](../results/full_evaluation/audit/b63a855df1ce5351/audit.json)和[文件校验表](../results/full_evaluation/audit/b63a855df1ce5351/seal.json)。
- 数据根目录为 `D:/DocGuard_data/runs/full_evaluation/`。其中 `manifests/duplicates.csv` 列出有重复的全部 1,674 行，`manifests/excluded_v2.csv` 列出 826 个被排除的样本及对应保留者。两个文件的统计口径不同。
- `manifests/v1/` 和 `manifests/v2/` 各有 manifest、split_keys、grid_keys、validation_keys。`sroie_test.csv` 含收据、坐标、掩膜哈希，以及解码后 RGB 裁剪的哈希。
- 三个补下载的数据库均通过 ZIP 成员 CRC、长度和 LMDB 检查。每个归档的下载地址、哈希、解压文件哈希保存在 `downloads/<split>/source.json`。
- 完整清单封印 SHA-256 为 `b63a855df1ce5351f95c519c0d63a05d55f52000d4f6f50a2d166bcf44b458ce`。两版 grid_keys 文件的 SHA-256 均为 `42e4b90733662ef04e8bd4923eaecd90bd57ceee9da1f969b7a23e48e65dd9d7`。
