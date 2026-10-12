# Task 2 工作包

**2026-10-12 衔接更新：** Task 3 已实现[条件性概率模型](../Task3/README.md)。核查发现 [NOAA R1 于 2026-03-17 停产](https://psl.noaa.gov/data/notices/)，因此不能直接用该流取得 2026 年 9 月大气输入。Task 2 历史降维结果保持有效；当前数据可用性与预测应用另见 Task 3，不能把历史降维完成视作当前预报输入齐备。

建议阅读顺序：

1. `Task1_Review.md`：原有进展、复算结果和目标定义问题。
2. `Weather_drivers.ipynb`：带实际输出的逐步降维分析。
3. `Task2_Findings.md`：英文方法与结果说明，可用于作业草稿。
4. `outputs/task2_factor_loadings.png` 和 `task2_variance_retention.png`：解释因子与信息损失。

**核心结论：13 个气象变量 → 3 个旋转主成分，保留 67.33% 方差。不能声称没有丢失关键信息，尤其 ENSO 与 Gulf 风切变保留不足。** 本包完成 Task 2 首版实证分析，没有提前生成 Task 3–5 的概率或行动阈值。

`data/weather_features_september.csv` 是 1982–2025 年的完整年度环境表，每行一年、每列变量，包含无风暴年份。假定 2026-10-10 为发布日，使用各年 9 月环境背景。2026 不参与训练。`weather_with_task1_counts.csv` 仅供衔接，**不要将其中的 storm counts 放入 PCA**。

## 复现

在项目根目录运行：

```sh
python3 -m pip install -r Task2/requirements.txt
python3 Task2/build_weather_data.py
python3 Task2/reduce_weather.py
python3 Task2/audit_task1.py
```

本机新增的 xarray/netCDF4/cftime 安装在项目 `.deps` 中，重建数据时可用：

```sh
PYTHONPATH=.deps python3 Task2/build_weather_data.py
MPLCONFIGDIR=/private/tmp/applied-risk-mpl python3 Task2/reduce_weather.py
```

数据下载约 65 MB，仅首次需要网络；已有缓存时不重新下载。重新下载当前源文件可能反映 NOAA 修订，提交时以保存的 manifest 和哈希为准。`audit_task1.py` 使用已保存的 HURDAT2 发布版。

Notebook 在项目根目录或 Task2 目录打开均可。若在 Colab 使用，可以克隆 GitHub 仓库后进入项目目录，或上传本地生成的 `Task2_review_bundle.zip` 并解压，保持目录结构。该 ZIP 未纳入 Git；小包包含年度表、代码、图和输出，支持离线重做 PCA。大体积原始 NetCDF 不在 Git 或小包内，必要时由下载脚本重新获取。小包不包含原 Task1 CSV 或 HURDAT2 文本，若要重建 join 或重跑 Task1 审计，建议使用完整仓库。

## 交付给 Task 3 的接口

- `outputs/factor_scores.csv`：44 年 × 3 因子。
- `outputs/transform.json`：特征顺序、均值、标准差和变换矩阵。
- `outputs/factor_weights.csv`：标准化变量到因子分数的权重。
- `outputs/rotated_loadings.csv`：变量与因子相关系数，**不是**分数权重。
- `outputs/variable_information_retention.csv`：原变量保留程度。
- `outputs/temporal_reconstruction_validation.csv`：按时间分割的重构检查。

后续预测的每个训练折内必须重新拟合标准化和降维；不能直接把全记录的因子分数用于声称无泄漏的历史回测。
