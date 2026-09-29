# B 同学模块 README / README for Student B Modules

> 本 README 仅说明当前版本的 `contracts.py`、`retrieval.py` 与 `export.py`。  
> This README documents the current versions of `contracts.py`, `retrieval.py`, and `export.py` only.

---

# 中文说明

## 1. 模块概览

B 同学当前负责的这三个文件主要承担以下职责：

- `contracts.py`：定义模块之间共享的数据结构。
- `retrieval.py`：组织单次图像检索流程，包括相似度结果排序、阈值筛选，以及统一的 `search()` 接口。
- `export.py`：将已经得到的检索结果复制到新的输出目录，并保存 `results.json` 清单。

其中，`retrieval.py` 负责“检索逻辑”，`export.py` 只负责“保存已有结果”，不会重新提取特征、计算相似度、调整排序或判断结果是否相关。

---

## 2. 文件与职责

```text
contracts.py
├─ SearchHit
├─ Metrics
├─ ImageRecord
├─ FeatureIndex
├─ SearchResponse
├─ ExportItem
├─ BenchmarkQuery
├─ BenchmarkItem
├─ BenchmarkSummary
└─ BenchmarkReport

retrieval.py
├─ rank_results(...)
├─ filter_results(...)
└─ search(...)

export.py
└─ export_results(...)
```

> 注意：`contracts.py` 是共享数据结构文件。正式与 A/C 同学代码合并时，应核对字段和接口，不应直接覆盖其他同学已经确认的共享版本。

---

## 3. `contracts.py`

`contracts.py` 使用 `dataclass` 定义项目各模块共享的数据对象。

### 3.1 `SearchHit`

表示一条检索结果。

```python
@dataclass(frozen=True)
class SearchHit:
    image_id: str
    score: float
```

字段：

- `image_id`：数据库图片 ID。
- `score`：相似度分数，约定为数值越大表示越相似。

---

### 3.2 `Metrics`

表示一次检索的评价结果。

```python
@dataclass(frozen=True)
class Metrics:
    retrieved_count: int
    relevant_count: int
    true_positive_count: int
    precision: float
    recall: float
```

字段：

- `retrieved_count`：检索返回的图片数量。
- `relevant_count`：数据库中与查询目标相关的图片总数。
- `true_positive_count`：返回结果中真正相关的图片数量。
- `precision`：Precision，范围为 0–1。
- `recall`：Recall，范围为 0–1。

该对象主要供评估模块使用。

---

### 3.3 `ImageRecord`

表示数据库中的一张图片。

```python
@dataclass(frozen=True)
class ImageRecord:
    image_id: str
    path: str | Path
```

字段：

- `image_id`：图片 ID。
- `path`：原始图片路径。

`export.py` 可以直接使用 `ImageRecord` 映射来定位原图。

---

### 3.4 `FeatureIndex`

表示数据库图片与其特征向量之间的对应关系。

```python
@dataclass(frozen=True)
class FeatureIndex:
    image_ids: Any
    vectors: Any
    feature_signature: str = ""
    dataset_signature: str = ""
```

字段：

- `image_ids`：数据库图片 ID 序列。
- `vectors`：与 `image_ids` 顺序对应的数据库特征矩阵。
- `feature_signature`：特征算法或配置版本标识。
- `dataset_signature`：数据集版本标识。

`retrieval.search()` 假定 `image_ids` 与 `vectors` 中的行一一对应。

---

### 3.5 `SearchResponse`

表示一次完整搜索的返回结果。

```python
@dataclass(frozen=True)
class SearchResponse:
    best_match: SearchHit | None
    matches: list[SearchHit]
    threshold: float
    search_seconds: float
```

字段：

- `best_match`：阈值筛选前，全数据库排序第一的结果；空索引时为 `None`。
- `matches`：所有满足 `score > threshold` 的结果。
- `threshold`：本次使用的阈值。
- `search_seconds`：从特征提取开始，到排序和阈值筛选完成的耗时。

---

### 3.6 `ExportItem`

表示一次导出中的单个条目。

```python
@dataclass(frozen=True)
class ExportItem:
    rank: int
    image_id: str
    score: float
    source_path: Path
    exported_path: Path
```

字段：

- `rank`：导出顺序，从 1 开始。
- `image_id`：图片 ID。
- `score`：检索分数。
- `source_path`：原图路径。
- `exported_path`：导出后的图片路径。

---

### 3.7 Benchmark 相关数据对象

`contracts.py` 还定义了以下 benchmark 结构，供评估模块使用：

- `BenchmarkQuery`
- `BenchmarkItem`
- `BenchmarkSummary`
- `BenchmarkReport`

它们不参与 `retrieval.py` 与 `export.py` 的基础流程，但属于 B 模块使用的共享数据结构。

---

## 4. `retrieval.py`

`retrieval.py` 负责排序、阈值筛选以及统一检索流程。

### 4.1 外部依赖

```python
import features
import similarity
```

当前接口约定：

```python
features.extract_feature(query_image, config)
similarity.score_database(query_vector, database_vectors, config)
```

因此，B 的检索模块依赖 A 提供的特征提取和相似度计算实现。

---

### 4.2 `rank_results(image_ids, scores)`

函数签名：

```python
rank_results(image_ids, scores) -> list[SearchHit]
```

功能：

1. 将图片 ID 与对应相似度分数配对。
2. 检查 ID 与分数数量是否一致。
3. 检查图片 ID 是否为非空字符串且不重复。
4. 检查分数是否为有限实数。
5. 按分数从高到低排序。
6. 分数相同时，按字符串形式的 `image_id` 升序排序。

排序规则：

```text
score: descending
image_id: ascending when scores are equal
```

示例：

```python
hits = rank_results(
    ["img_b", "img_a", "img_c"],
    [0.8, 0.8, 0.4],
)
```

结果顺序：

```text
img_a  0.8
img_b  0.8
img_c  0.4
```

---

### 4.3 `filter_results(ranked_hits, threshold)`

函数签名：

```python
filter_results(ranked_hits, threshold) -> list[SearchHit]
```

功能：

- 保留所有严格满足以下条件的结果：

```python
score > threshold
```

- 不重新排序，维持输入顺序。

注意这里是严格大于 `>`，不是 `>=`。

示例：

```python
matches = filter_results(ranked_hits, threshold=0.6)
```

如果某个结果的分数恰好等于 `0.6`，该结果不会被返回。

---

### 4.4 `search(query_image, index, config, threshold)`

函数签名：

```python
search(query_image, index, config, threshold) -> SearchResponse
```

完整流程：

```text
query_image
    ↓
features.extract_feature(...)
    ↓
query feature vector
    ↓
similarity.score_database(...)
    ↓
similarity scores
    ↓
rank_results(...)
    ↓
full ranked results
    ↓
filter_results(...)
    ↓
SearchResponse
```

行为说明：

- `score` 越大表示越相似。
- `threshold` 与 `score` 使用相同尺度。
- `best_match` 来自阈值筛选前的全数据库第一名。
- `matches` 包含所有满足 `score > threshold` 的结果。
- 当数据库索引为空时，`best_match` 为 `None`。
- `search_seconds` 从调用 `extract_feature()` 前开始计时，到筛选结束为止。
- `similarity.score_database()` 返回的分数顺序必须与 `index.image_ids` / `index.vectors` 的顺序一致。

示例：

```python
from retrieval import search

response = search(
    query_image=query_image,
    index=feature_index,
    config=config,
    threshold=0.6,
)

print(response.best_match)
print(response.matches)
print(response.search_seconds)
```

---

## 5. `export.py`

`export.py` 负责保存已经产生的检索结果。

它不会：

- 提取特征；
- 计算相似度；
- 修改检索分数；
- 重新排序；
- 再次进行阈值筛选；
- 判断图片是否属于正确类别。

因此，正常情况下应把 `SearchResponse.matches` 传给 `export_results()`。

---

### 5.1 `export_results(hits, records, output_dir)`

函数签名：

```python
export_results(hits, records, output_dir) -> list[ExportItem]
```

参数：

- `hits`：要导出的 `SearchHit` 序列。
- `records`：图片 ID 到原始图片路径的映射。
- `output_dir`：本次导出的目标目录。

`records` 支持两种形式：

```python
{
    "img001": ImageRecord("img001", "/data/img001.jpg"),
}
```

或：

```python
{
    "img001": "/data/img001.jpg",
}
```

也支持 `pathlib.Path`。

---

### 5.2 输出目录要求

`output_dir` 必须是一个尚不存在的新路径。

如果目录已经存在，函数会抛出 `FileExistsError`，不会向旧目录追加内容，也不会覆盖已有结果。

成功导出后的结构类似：

```text
output_dir/
├─ images/
│  ├─ 0001.jpg
│  ├─ 0002.png
│  └─ 0003.jpg
└─ results.json
```

图片文件按传入 `hits` 的顺序编号，不使用原图片文件名作为导出文件名。

---

### 5.3 `results.json`

成功完成后，程序会写出 `results.json`。

结构示例：

```json
{
  "schema_version": 1,
  "exported_count": 2,
  "items": [
    {
      "rank": 1,
      "image_id": "img001",
      "score": 0.92,
      "source_path": "/data/img001.jpg",
      "exported_path": "images/0001.jpg"
    },
    {
      "rank": 2,
      "image_id": "img010",
      "score": 0.84,
      "source_path": "/data/img010.jpg",
      "exported_path": "images/0002.jpg"
    }
  ]
}
```

其中 `exported_path` 保存为相对于输出目录的路径，因此整个导出文件夹移动后，内部相对路径仍然有效。

---

### 5.4 导出时的验证

在真正创建输出目录之前，`export.py` 会先检查所有待导出项目，包括：

- `hits` 是否可迭代；
- 每一项是否为 `SearchHit`；
- 图片 ID 是否有效；
- 是否存在重复图片 ID；
- 分数是否为有限实数；
- `records` 是否包含对应 ID；
- `ImageRecord.image_id` 是否与映射键一致；
- 原始图片路径是否真实存在并指向普通文件；
- 文件扩展名是否符合当前跨平台命名约定。

只有全部检查完成后才会创建新的输出目录。

如果导出过程中发生可捕获异常，程序会尝试删除本次新建的输出目录。

注意：该清理逻辑不等同于数据库事务，不保证断电、强制终止或并发修改时的原子性。

---

## 6. 推荐调用流程

下面展示 `retrieval.py` 与 `export.py` 的典型组合方式：

```python
from retrieval import search
from export import export_results

response = search(
    query_image=query_image,
    index=feature_index,
    config=config,
    threshold=0.6,
)

items = export_results(
    hits=response.matches,
    records=records,
    output_dir="output/query_01",
)
```

逻辑关系：

```text
A: features / similarity
          ↓
B: retrieval.search()
          ↓
    SearchResponse
          ↓
    response.matches
          ↓
B: export.export_results()
          ↓
images/ + results.json
```

---

## 7. 与其他模块的接口约定

### 与 A 同学模块

`retrieval.py` 依赖：

```python
features.extract_feature(image, config)
similarity.score_database(query_vector, database_vectors, config)
```

B 不负责重新实现这两个函数。

### 与 C 同学模块

C 可以直接使用：

```python
SearchResponse.best_match
SearchResponse.matches
SearchResponse.threshold
SearchResponse.search_seconds
```

进行界面显示，并可把：

```python
response.matches
```

交给 `export_results()` 保存。

---

## 8. 重要约定

1. 相似度分数越大表示越相似。
2. 阈值条件为严格的 `score > threshold`。
3. `best_match` 不受阈值影响，它始终表示全数据库排序第一名。
4. `matches` 才是经过阈值筛选后的完整结果列表。
5. `FeatureIndex.image_ids` 与 `FeatureIndex.vectors` 必须保持顺序一致。
6. 导出模块不修改搜索结果，只保存传入的结果。
7. 每次导出必须使用新的 `output_dir`。
8. `contracts.py` 属于共享接口文件，团队正式合并前应与 A/C 核对。

---

# English Documentation

## 1. Module Overview

These three files currently cover the following responsibilities for Student B:

- `contracts.py`: defines shared data structures used across modules.
- `retrieval.py`: organizes the image retrieval pipeline, including ranking, threshold filtering, and the unified `search()` interface.
- `export.py`: copies already retrieved images to a new output directory and writes a `results.json` manifest.

`retrieval.py` is responsible for retrieval logic. `export.py` only saves existing results; it does not extract features, compute similarities, reorder results, apply another threshold, or decide whether a result is relevant.

---

## 2. Files and Responsibilities

```text
contracts.py
├─ SearchHit
├─ Metrics
├─ ImageRecord
├─ FeatureIndex
├─ SearchResponse
├─ ExportItem
├─ BenchmarkQuery
├─ BenchmarkItem
├─ BenchmarkSummary
└─ BenchmarkReport

retrieval.py
├─ rank_results(...)
├─ filter_results(...)
└─ search(...)

export.py
└─ export_results(...)
```

> Note: `contracts.py` is a shared interface file. Before merging with the final code from Students A and C, the team should verify the shared fields and interfaces instead of blindly overwriting another confirmed version.

---

## 3. `contracts.py`

`contracts.py` uses Python `dataclass` definitions for data exchanged between project modules.

### 3.1 `SearchHit`

Represents one retrieval result.

```python
@dataclass(frozen=True)
class SearchHit:
    image_id: str
    score: float
```

Fields:

- `image_id`: database image ID.
- `score`: similarity score; a larger value means a more similar image.

---

### 3.2 `Metrics`

Represents evaluation metrics for one retrieval query.

```python
@dataclass(frozen=True)
class Metrics:
    retrieved_count: int
    relevant_count: int
    true_positive_count: int
    precision: float
    recall: float
```

Fields:

- `retrieved_count`: number of returned images.
- `relevant_count`: total number of relevant images in the database.
- `true_positive_count`: number of returned images that are actually relevant.
- `precision`: precision value in the range 0–1.
- `recall`: recall value in the range 0–1.

This structure is mainly used by the evaluation module.

---

### 3.3 `ImageRecord`

Represents one image in the database.

```python
@dataclass(frozen=True)
class ImageRecord:
    image_id: str
    path: str | Path
```

Fields:

- `image_id`: image ID.
- `path`: path to the original image.

`export.py` can use mappings of `ImageRecord` objects to locate source image files.

---

### 3.4 `FeatureIndex`

Stores the correspondence between database image IDs and database feature vectors.

```python
@dataclass(frozen=True)
class FeatureIndex:
    image_ids: Any
    vectors: Any
    feature_signature: str = ""
    dataset_signature: str = ""
```

Fields:

- `image_ids`: sequence of database image IDs.
- `vectors`: feature matrix corresponding to `image_ids` in the same order.
- `feature_signature`: feature algorithm/configuration version identifier.
- `dataset_signature`: dataset version identifier.

`retrieval.search()` assumes that `image_ids` and the rows in `vectors` are aligned.

---

### 3.5 `SearchResponse`

Represents the complete output of one search.

```python
@dataclass(frozen=True)
class SearchResponse:
    best_match: SearchHit | None
    matches: list[SearchHit]
    threshold: float
    search_seconds: float
```

Fields:

- `best_match`: the highest-ranked database image before threshold filtering; `None` for an empty index.
- `matches`: all results satisfying `score > threshold`.
- `threshold`: threshold used for this search.
- `search_seconds`: elapsed time from feature extraction through ranking and filtering.

---

### 3.6 `ExportItem`

Represents one exported result.

```python
@dataclass(frozen=True)
class ExportItem:
    rank: int
    image_id: str
    score: float
    source_path: Path
    exported_path: Path
```

Fields:

- `rank`: export order, starting from 1.
- `image_id`: image ID.
- `score`: retrieval score.
- `source_path`: source image path.
- `exported_path`: destination path of the copied image.

---

### 3.7 Benchmark Data Structures

`contracts.py` also defines the following benchmark-related structures for the evaluation module:

- `BenchmarkQuery`
- `BenchmarkItem`
- `BenchmarkSummary`
- `BenchmarkReport`

They are not part of the basic `retrieval.py` + `export.py` pipeline, but they are shared B-side data structures.

---

## 4. `retrieval.py`

`retrieval.py` handles ranking, threshold filtering, and the unified search pipeline.

### 4.1 External Dependencies

```python
import features
import similarity
```

Expected interfaces:

```python
features.extract_feature(query_image, config)
similarity.score_database(query_vector, database_vectors, config)
```

Therefore, Student B's retrieval module depends on the feature extraction and similarity calculation implementations provided by Student A.

---

### 4.2 `rank_results(image_ids, scores)`

Signature:

```python
rank_results(image_ids, scores) -> list[SearchHit]
```

Responsibilities:

1. Pair image IDs with their similarity scores.
2. Verify that the number of IDs matches the number of scores.
3. Validate that image IDs are non-empty strings and are unique.
4. Validate that scores are finite real numbers.
5. Sort by score in descending order.
6. Break score ties by sorting `image_id` strings in ascending order.

Sorting rule:

```text
score: descending
image_id: ascending when scores are equal
```

Example:

```python
hits = rank_results(
    ["img_b", "img_a", "img_c"],
    [0.8, 0.8, 0.4],
)
```

Result order:

```text
img_a  0.8
img_b  0.8
img_c  0.4
```

---

### 4.3 `filter_results(ranked_hits, threshold)`

Signature:

```python
filter_results(ranked_hits, threshold) -> list[SearchHit]
```

Responsibilities:

- Keep all results satisfying the strict condition:

```python
score > threshold
```

- Preserve the existing ranked order.

The condition is strict `>`, not `>=`.

Example:

```python
matches = filter_results(ranked_hits, threshold=0.6)
```

A result whose score is exactly `0.6` is not included.

---

### 4.4 `search(query_image, index, config, threshold)`

Signature:

```python
search(query_image, index, config, threshold) -> SearchResponse
```

Pipeline:

```text
query_image
    ↓
features.extract_feature(...)
    ↓
query feature vector
    ↓
similarity.score_database(...)
    ↓
similarity scores
    ↓
rank_results(...)
    ↓
full ranked results
    ↓
filter_results(...)
    ↓
SearchResponse
```

Behavior:

- Larger scores represent more similar images.
- `threshold` uses the same score scale.
- `best_match` is the top-ranked result before threshold filtering.
- `matches` contains every result satisfying `score > threshold`.
- For an empty database index, `best_match` is `None`.
- `search_seconds` measures the time from before `extract_feature()` is called until filtering finishes.
- The score order returned by `similarity.score_database()` must align with `index.image_ids` / `index.vectors`.

Example:

```python
from retrieval import search

response = search(
    query_image=query_image,
    index=feature_index,
    config=config,
    threshold=0.6,
)

print(response.best_match)
print(response.matches)
print(response.search_seconds)
```

---

## 5. `export.py`

`export.py` saves retrieval results that have already been produced.

It does not:

- extract features;
- compute similarity scores;
- modify scores;
- reorder results;
- apply another threshold;
- decide whether an image belongs to the correct category.

In normal usage, `SearchResponse.matches` should therefore be passed to `export_results()`.

---

### 5.1 `export_results(hits, records, output_dir)`

Signature:

```python
export_results(hits, records, output_dir) -> list[ExportItem]
```

Arguments:

- `hits`: sequence of `SearchHit` objects to export.
- `records`: mapping from image IDs to source image paths.
- `output_dir`: destination directory for this export operation.

`records` supports either:

```python
{
    "img001": ImageRecord("img001", "/data/img001.jpg"),
}
```

or:

```python
{
    "img001": "/data/img001.jpg",
}
```

`pathlib.Path` values are also supported.

---

### 5.2 Output Directory Requirement

`output_dir` must be a new path that does not already exist.

If it already exists, the function raises `FileExistsError`. Existing export directories are never appended to or overwritten.

A successful export has a structure similar to:

```text
output_dir/
├─ images/
│  ├─ 0001.jpg
│  ├─ 0002.png
│  └─ 0003.jpg
└─ results.json
```

Image files are numbered according to the input `hits` order rather than using their original filenames.

---

### 5.3 `results.json`

After a successful export, the function writes `results.json`.

Example structure:

```json
{
  "schema_version": 1,
  "exported_count": 2,
  "items": [
    {
      "rank": 1,
      "image_id": "img001",
      "score": 0.92,
      "source_path": "/data/img001.jpg",
      "exported_path": "images/0001.jpg"
    },
    {
      "rank": 2,
      "image_id": "img010",
      "score": 0.84,
      "source_path": "/data/img010.jpg",
      "exported_path": "images/0002.jpg"
    }
  ]
}
```

`exported_path` is stored relative to the output directory, so the internal references remain valid if the complete export folder is moved elsewhere.

---

### 5.4 Export Validation

Before creating the output directory, `export.py` validates all items, including:

- whether `hits` is iterable;
- whether every item is a `SearchHit`;
- whether every image ID is valid;
- whether duplicate image IDs are present;
- whether scores are finite real numbers;
- whether each image ID exists in `records`;
- whether `ImageRecord.image_id` matches its mapping key;
- whether each source path exists and refers to a regular file;
- whether the file extension follows the current cross-platform naming rule.

The output directory is created only after all items pass validation.

If a catchable exception occurs during export, the function attempts to remove the newly created output directory.

This cleanup mechanism is not a database transaction and does not guarantee atomic behavior under power failure, forced termination, or concurrent modification.

---

## 6. Recommended Usage Flow

Typical combination of `retrieval.py` and `export.py`:

```python
from retrieval import search
from export import export_results

response = search(
    query_image=query_image,
    index=feature_index,
    config=config,
    threshold=0.6,
)

items = export_results(
    hits=response.matches,
    records=records,
    output_dir="output/query_01",
)
```

Relationship between modules:

```text
A: features / similarity
          ↓
B: retrieval.search()
          ↓
    SearchResponse
          ↓
    response.matches
          ↓
B: export.export_results()
          ↓
images/ + results.json
```

---

## 7. Integration Contracts with Other Modules

### Integration with Student A

`retrieval.py` depends on:

```python
features.extract_feature(image, config)
similarity.score_database(query_vector, database_vectors, config)
```

Student B does not reimplement these functions.

### Integration with Student C

Student C can use:

```python
SearchResponse.best_match
SearchResponse.matches
SearchResponse.threshold
SearchResponse.search_seconds
```

for UI display and can pass:

```python
response.matches
```

to `export_results()` when the user chooses to save the retrieved images.

---

## 8. Important Conventions

1. A larger similarity score means a more similar image.
2. Threshold filtering uses the strict condition `score > threshold`.
3. `best_match` is not affected by the threshold; it always represents the top-ranked database result.
4. `matches` is the complete threshold-filtered result list.
5. `FeatureIndex.image_ids` and `FeatureIndex.vectors` must remain aligned in the same order.
6. The export module never changes retrieval results; it only saves the supplied results.
7. Every export must use a new `output_dir`.
8. `contracts.py` is a shared interface file and should be reviewed with Students A and C before the final merge.
