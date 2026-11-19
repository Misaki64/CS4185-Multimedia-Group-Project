
| 模块        | 建议文件                       | 主要职责                       | 负责人  |
| --------- | -------------------------- | -------------------------- | ---- |
| 公共数据结构与配置 | `contracts.py`、`config.py` | 定义所有模块共同使用的数据格式和参数         | 三人商定 |
| 数据加载      | `dataset.py`               | 扫描数据库、读取图片、加载类别标签          | A    |
| 图像特征      | `features.py`              | 提取用于匹配的图像特征                | A    |
| 相似度计算     | `similarity.py`            | 比较查询特征与数据库特征               | A    |
| 特征缓存      | `feature_store.py`         | 保存、加载和校验已提取的数据库特征          | C    |
| 检索服务      | `retrieval.py`             | 组织检索流程、排序、按阈值筛选            | B    |
| 效果评估      | `evaluation.py`            | 计算最佳匹配正确性、Precision、Recall | B    |
| 结果导出      | `export.py`                | 保存检索图片和结果清单                | B    |
| 用户界面      | `ui.py`                    | 图片选择、阈值输入、结果展示和导出操作        | C    |
| 程序入口      | `main.py`                  | 初始化各模块并启动应用                | C    |

| 数据对象             | 命名                                                                            | 用途              |
| ---------------- | ----------------------------------------------------------------------------- | --------------- |
| `ImageRecord`    | `image_id`、`path`                                                             | 标识数据库中的一张图片     |
| `FeatureIndex`   | `image_ids`、`vectors`、`feature_signature`、`dataset_signature`                 | 存放数据库图片与特征的对应关系 |
| `SearchHit`      | `image_id`、`score`                                                            | 表示一条检索结果        |
| `SearchResponse` | `best_match`、`matches`、`threshold`、`search_seconds`                           | 返回一次检索的完整结果     |
| `Metrics`        | `retrieved_count`、`relevant_count`、`true_positive_count`、`precision`、`recall` | 表示评价结果          |

# A

| 函数                                                       | 输入             | 输出      |                  |
| -------------------------------------------------------- | -------------- | ------- | ---------------- |
| `extract_feature(image, config)`                         | 一张 BGR 图片、算法配置 | 一维特征向量  | 相同配置下，所有图片输出相同维度 |
| `extract_batch(images, config)`                          | 图片序列、算法配置      | 二维特征矩阵  | 保留输入顺序           |
| `score_database(query_vector, database_vectors, config)` | 查询特征、数据库特征矩阵   | 一维相似度数组 | 每个分数对应数据库矩阵中的同一行 |
| `get_feature_signature(config)`                          | 算法配置           | 特征版本标识  | 所有影响特征内容的参数都纳入标识 |

# B
| 函数                                                         | 输入               | 输出                  | 功能               |
| ---------------------------------------------------------- | ---------------- | ------------------- | ---------------- |
| `rank_results(image_ids, scores)`                          | 图片 ID、对应相似度      | 排序后的 `SearchHit` 列表 | 分数降序，同分按 ID 排序   |
| `filter_results(ranked_hits, threshold)`                   | 排序结果、阈值          | 通过阈值的结果             | 返回全部满足条件的图片      |
| `search(query_image, index, config, threshold)`            | 查询图片、特征索引、参数、阈值  | `SearchResponse`    | 调用 A 的函数，完成排序与筛选 |
| `evaluate_results(hits, relevant_ids)`                     | 返回结果、相关图片 ID 集合  | `Metrics`           | 只依据 ID 判断相关性     |
| `evaluate_top1(best_match, relevant_ids)`                  | 最佳匹配、相关 ID 集合    | 是否正确                | 无匹配结果时记为不正确      |
| `run_benchmark(queries, index, labels, config, threshold)` | 测试查询集及配置         | 各查询结果与汇总            | 支持七张查询及指定子集      |
| `export_results(hits, records, output_dir)`                | 检索结果、图片路径映射、输出目录 | 导出清单                | 保存图片及分数记录        |
# C
| 函数                                                            | 输入             | 输出                      | 功能              |
| ------------------------------------------------------------- | -------------- | ----------------------- | --------------- |
| `scan_database(database_dir)`                                 | 数据库目录          | `ImageRecord` 列表        | 顺序固定，忽略非图片文件    |
| `load_image(path)`                                            | 图片路径           | BGR 图片数组                | 读取失败时提供明确错误     |
| `load_labels(label_file)`                                     | 类别标签文件         | 图片 ID → 类别映射            | 供评估使用           |
| `save_feature_index(index, cache_path)`                       | 特征索引、保存位置      | 保存结果                    | 同时保存特征、ID 和版本信息 |
| `load_feature_index(cache_path)`                              | 缓存位置           | `FeatureIndex`          | 验证文件完整性及数据对应关系  |
| `is_cache_valid(index, dataset_signature, feature_signature)` | 缓存与当前数据/算法标识   | 是否有效<br>is vaild or not | 数据或算法改变时判为失效    |
| `display_results(response, records, metrics)`                 | 搜索结果、图片记录、可选指标 | 更新界面                    | 不重新计算相似度或指标     |
# Collobration
| 要求                  | 负责人 | 配合方式                 |     |
| ------------------- | --- | -------------------- | --- |
| 提高最佳匹配数量            | A   | B 负责统一评估             |     |
| 阈值检索与保存             | B   | C 提供界面入口             |     |
| 提高 Precision、Recall | A、B | A 改进匹配，B 提供可靠指标及阈值实验 |     |
| 特征存储等进阶技术           | C   | A 提供特征版本，B 接入检索流程    |     |
| 用户界面                | C   | B 提供结构稳定的搜索结果        |     |
| 报告、视频与提交            | 三人  | 各自提供成果，C 汇总交付材料      |     |
