# DocGuard · Checkpoint 3 审查清单

**历史审查点。** 2026 年 12 月 14 日 13:31，`review01` 最后状态为 `awaiting_review`。截至该时刻仅运行数据准备、审计、单元测试和两版小样。13:34 获准启动独立的正式运行 `formal01`，详见[实验记录](EXPERIMENT_LOG.md)。小样的阈值、权重、缓存均不作为正式结果。

## 先审查三个决定

1. **主结果使用 V2。** V1 按同伴代码重建，原训练集和 TestingSet 有 157 个相同图像哈希。V2 保留相同测试输入，训练集缩至 16,883 张、验证池缩至 1,966 张。实际验证取前 1,000 张。见[数据审计](DATA_AUDIT.md)。
2. **两个阈值协议分别展示。** [V1 配置](../configs/reproduction.yaml)保留 TruFor 旧阈值，U-Net 同时提供验证选点和 0.50 对照。[V2 配置](../configs/deduplicated.yaml)让两个模型分别在相同验证样本上确定阈值，另存 TruFor 历史对照。测试阶段不调阈值。
3. **同伴文件缺失时本地复现。** 如果开跑前收到同伴的 5 个 Kaggle 文件，放在 `D:/DocGuard_data/peer_phase2/` 或通过 `--peer-dir` 指定。程序核对 manifest 行序、split_keys、grid_keys、12 轮日志、模型结构和验证成绩。仅 V1 可加载同伴权重，验证冲突时会停止并记录原因。当前没有该目录，默认本地各训练 12 轮。

## 验收证据

| 核查项 | 结果 |
|---|---|
| 原始工作 | 历史基线已归档。历史 results/experiment 目录无差异。主线 f18365cb 是本分支祖先。 |
| 自动测试 | 19 项通过，包括阈值边界、分层抽样、去重、损坏缓存、成对评分、Bootstrap、断点回退和正式启动保护。 |
| 样本一致性 | 两版测试清单逐行一致。重建的 grid 与原 500 张测试清单重合 17 张。所有双模型记录的输入和掩膜哈希相同。 |
| 训练恢复 | V2 训练中断一次，从第 2 个 batch 后恢复。两轮均与连续训练的权重张量哈希、损失、学习率、阈值、F1 和 IoU 一致。 |
| 推理恢复 | 写入 17 张 TruFor 预测后强制中断。恢复时 17 张全部复用，V1 也复用了同一批 TruFor 测试预测。 |
| 两版小样 | 每版 20 × 10 × 2 = 400 条退化记录、44 × 2 = 88 条跨域记录。476 条正样本结果另加 12 条干净裁剪预测。 |
| 重放和统计 | 两版分别复算 14 张 CSV，全部哈希一致。再次独立从逐图表重算各固定阈值组的均值并核对。每版有 159 行分组摘要、123 行配对区间。 |
| 断点和图表 | 核对两版最近两个恢复点与最佳模型的文件哈希，验证各 5 张统计图和 2 张案例图。含原图的 JPG 保存在本地并从 Git 排除。 |

[机器可读验证记录](../results/full_evaluation/smoke/review01/checks.json) · [运行时间线](EXPERIMENT_LOG.md) · [代码迭代](CHANGELOG.md)

| 小样 | 结果表 | 配对区间 | 训练记录 | 图表 |
|---|---|---|---|---|
| V1 原版 | [分组摘要](../results/full_evaluation/smoke/review01/v1/summary.csv) | [CSV](../results/full_evaluation/smoke/review01/v1/paired_ci.csv) | [训练](../results/full_evaluation/smoke/review01/v1/training.csv) | [图表目录](../results/full_evaluation/smoke/review01/v1/figures) |
| V2 去重版 | [分组摘要](../results/full_evaluation/smoke/review01/v2/summary.csv) | [CSV](../results/full_evaluation/smoke/review01/v2/paired_ci.csv) | [中断验证](../results/full_evaluation/smoke/review01/v2/training_replay.json) | [图表目录](../results/full_evaluation/smoke/review01/v2/figures) |

## 预计资源和未验证项

- 本次额外使用约 16 GiB，含 6.4 GB 的压缩归档、解压后的数据库、两版小样恢复点和缓存。D 盘剩约 86 GiB。
- 正式实验每版有 20,000 条退化、21,774 条跨域记录。训练和验证单列。退化原图也计入跨域表，预测按输入哈希复用。两版合计 83,548 条评价记录，不等于需要 83,548 次推理。
- 按小样平均缓存大小估算，正式推理新增约 22 GiB，连同恢复点、历轮最优权重、日志及临时空间建议预留 35–45 GiB。按历史每轮训练时间、小样推理及 OCR 实测，预计完整本地运行约 3–5 小时。外接电源、GPU 负载和磁盘吞吐会影响时长。
- 尚未实测全量耗时、正式多进程数据加载、同伴权重导入和完整 480 张历史收据复核。小样只验证各 4 张整页数据。全量运行将检查 50 张开发页上的阈值、360 张测试收据与 120 张独立验证收据。如果数据或权重变化，保留当前版本并换新的 run ID。

新环境复现请使用[运行说明](REPRODUCE.md)。
