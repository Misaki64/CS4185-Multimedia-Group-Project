# B 阶段进展 README

## 1. 当前阶段概况

B 同学负责的检索、评估、阈值实验与结果导出流程目前已经完成并跑通。

当前项目主线采用 CNN 图像检索方案，使用 ImageNet 预训练的 ResNet18 提取图像特征。现阶段已经完成：

- 检索结果排序与阈值筛选
- Top-1 正确性评估
- Precision / Recall 评估
- 7 张 query 的 CNN benchmark
- CNN threshold coarse sweep
- CNN threshold fine sweep
- 默认 threshold 选择
- 检索结果图片导出
- `results.json` 结果清单导出
- CNN feature cache 接入
- 单张 query 的完整命令行检索流程

---

## 2. B 当前负责的主要模块

### `retrieval.py`

负责核心检索流程，包括：

- `rank_results(...)`
- `filter_results(...)`
- `search(...)`

当前 `search(...)` 的主要流程为：

```text
query image
→ 提取 query feature
→ 与数据库 FeatureIndex 计算相似度
→ 排序
→ threshold filtering
→ SearchResponse
```

返回结果中包括：

- `best_match`
- `matches`
- `threshold`
- `search_seconds`

---

### `evaluation.py`

负责检索效果评估，目前已支持：

- Top-1 correctness
- Retrieved count
- Relevant count
- True Positive count
- Precision
- Recall
- 多 query benchmark 汇总

---

### `export.py`

负责导出超过 threshold 的检索结果。

当前导出内容包括：

```text
output_folder/
├── images/
│   ├── 0001.jpg
│   ├── 0002.jpg
│   └── ...
└── results.json
```

`results.json` 中记录：

- rank
- image ID
- similarity score
- source path
- exported path

---

## 3. CNN Benchmark 当前结果

当前正式 CNN 模型：

```text
Model: ResNet18 pretrained on ImageNet
Mode : cnn
```

数据库：

```text
1000 images
10 categories
```

测试 query：

```text
7 images
```

当前正式默认 threshold：

```text
0.815
```

在 threshold = `0.815` 时：

| Metric | Result |
|---|---:|
| Top-1 Accuracy | 100.00% |
| Mean Precision | 65.39% |
| Mean Recall | 74.86% |
| F1（由平均 Precision 和 Recall 计算） | 69.80% |
| Mean Retrieved Images | 152.9 |

目前 7 张 query 的 Top-1 均正确。

---

## 4. Threshold Sweep 进展

CNN threshold 实验分成两部分。

### Coarse Sweep

扫描范围：

```text
0.70
0.75
0.80
0.82
0.84
0.86
0.88
0.90
0.92
0.94
0.96
0.98
```

用于观察 Precision / Recall 随 threshold 变化的整体趋势。

### Fine Sweep

在有效区间进一步测试：

```text
0.805
0.810
0.815
0.820
0.825
0.830
0.835
```

结果：

| Threshold | Precision | Recall | F1 |
|---:|---:|---:|---:|
| 0.805 | 55.52% | 84.43% | 66.99% |
| 0.810 | 61.87% | 79.14% | 69.45% |
| **0.815** | **65.39%** | **74.86%** | **69.80%** |
| 0.820 | 69.01% | 68.29% | 68.65% |
| 0.825 | 73.39% | 63.14% | 67.88% |
| 0.830 | 76.31% | 57.29% | 65.44% |
| 0.835 | 79.44% | 52.14% | 62.96% |

当前 threshold selection 规则为：

```text
Precision >= 60%
AND
Recall >= 60%
```

在满足条件的候选中，以 F1 作为平衡指标进行选择。

最终选定：

```text
threshold = 0.815
```

---

## 5. Selected Threshold 的 Per-query 结果

threshold = `0.815`：

| Query | Top-1 | Retrieved | TP | Precision | Recall |
|---|---|---:|---:|---:|---:|
| beach.jpg | YES | 176 | 87 | 49.43% | 87.00% |
| dinosaur.jpg | YES | 352 | 98 | 27.84% | 98.00% |
| elephant.jpg | YES | 236 | 100 | 42.37% | 100.00% |
| flower.jpg | YES | 47 | 47 | 100.00% | 47.00% |
| food.jpg | YES | 63 | 62 | 98.41% | 62.00% |
| horse.jpg | YES | 47 | 36 | 76.60% | 36.00% |
| mountain.jpg | YES | 149 | 94 | 63.09% | 94.00% |

汇总：

```text
Top-1 Accuracy : 100.00%
Mean Precision : 65.39%
Mean Recall    : 74.86%
F1             : 69.80%
Mean N         : 152.9
```

---

## 6. 当前正式实验脚本

### `benchmark_cnn.py`

用于在固定 threshold 下运行正式 CNN benchmark。

当前默认 threshold 已更新为：

```python
THRESHOLD = 0.815
```

### `threshold_sweep_cnn.py`

当前正式 threshold 实验脚本。

支持：

- coarse sweep
- fine sweep
- Precision / Recall 输出
- F1 输出
- 自动 threshold selection
- selected threshold 的 per-query detail

### `run_cnn_retrieval.py`

用于执行单张 query 的完整检索流程。

运行示例：

```bash
python run_cnn_retrieval.py image.query/beach.jpg
```

当前默认：

```text
Mode      : cnn
Threshold : 0.815
Cache     : cache_cnn.npy
```

流程：

```text
load database
→ load / reuse CNN cache
→ search
→ threshold filtering
→ evaluation
→ export
```

---

## 7. 单张 Query 完整运行验证

已使用：

```bash
python run_cnn_retrieval.py image.query/beach.jpg
```

完成实际端到端测试。

结果：

```text
Top-1 match : 132.jpg
Similarity  : 0.901826
Retrieved   : 176
TP          : 87
Precision   : 49.43%
Recall      : 87.00%
```

导出成功：

```text
retrieval_output/
└── beach_t0.815/
    ├── images/
    └── results.json
```

本次结果与 threshold sweep 中 `beach.jpg @ 0.815` 的 benchmark 结果一致。

---

## 8. CNN Cache 当前状态

当前 CNN 检索已接入：

```text
cache_cnn.npy
```

实际运行时已验证：

```text
[Cache] HIT: database features were not recomputed.
```

说明数据库 CNN 特征可以被已有 cache 复用，无需每次重新提取全部数据库特征。

---

## 9. 当前 B 阶段状态

目前已经完成：

- [x] `retrieval.py`
- [x] 排序逻辑
- [x] threshold filtering
- [x] `evaluation.py`
- [x] Top-1 evaluation
- [x] Precision / Recall evaluation
- [x] 7-query CNN benchmark
- [x] coarse threshold sweep
- [x] fine threshold sweep
- [x] 正式 threshold = `0.815`
- [x] `export.py`
- [x] 图片结果导出
- [x] `results.json`
- [x] `run_cnn_retrieval.py`
- [x] CNN cache 接入验证
- [x] 单 query 端到端检索验证

当前 B 侧 CNN 检索与评估主链路已经完整跑通。
