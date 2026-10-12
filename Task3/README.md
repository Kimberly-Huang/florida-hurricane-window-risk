# Task 3：预测风险模型

**研究版条件性基线：1.12%。** 事件为 2026 年 10 月 26 日至 11 月 10 日，至少一次以 Category 4–5 强度登陆佛州海岸；采用 UTC，结束时间为 11 月 11 日 00:00（不含）。发布日为 2026-10-12，气象前兆仍采用 9 月平均值，与 Task 2 保持一致。

该数值依赖零事件先验、登陆转化率恒定和缺失气象变量的分布假设，**尚未成为经业务验证的预报**。模型内概率的近似 95% 可信区间为 **0.00086%–6.48%**，没有涵盖全部结构不确定性。它也不是对是否登陆的二元结果的区间预测。

## 阅读顺序

1. [Predictive_risk_model.ipynb](Predictive_risk_model.ipynb)：中文逐步说明、实际运行输出。
2. [Task3_Findings.md](Task3_Findings.md)：完整方法、结果和限制，附英文交付段落。
3. [baseline_forecast.json](outputs/baseline_forecast.json)：机器可读的基线与适用边界。
4. [assumption_sensitivity.csv](outputs/assumption_sensitivity.csv)：先验、样本期与模型替代方案。

## 本次实际完成

- 重新核验事件标签：1966–2025 年有 38 个区域风暴、0 个目标登陆事件；1982–2025 年有 29 个区域风暴。
- 将 Task 2 三因子接入带收缩先验的 Poisson 区域风暴模型，再通过 Beta 转化率得到目标事件概率。
- 读取真实的 2026 年 9 月 OISST 与 Niño 3.4；9 个缺失大气变量保留为缺失，并对条件分布积分。
- 对 2002–2025 年逐年回测；每折重新拟合标准化、PCA 和缺失数据分布。另用 1997–2025 年检查验证起点敏感性。
- 对先验和模型结构做敏感性检查，保存源快照、哈希、拟合参数、数值积分样本与图表。

**数据修正：** NOAA R1 生产于 2026-03-17 停止，不能从该流取得 2026 年 9 月的风切变、湿度、气压。[NOAA 通知](https://psl.noaa.gov/data/notices/) 与 [本次访问记录](data/data_access_audit.json) 说明了原因与尝试结果。本次没有用历史均值冒充当前观测；也没有把不同再分析产品直接拼接。

## 复现

在项目根目录运行；源快照已经保存，通常不需要联网：

```sh
python -m pip install -r Task3/requirements.txt
python Task3/prepare_task3_data.py
python Task3/model_task3.py
python Task3/test_task3.py
jupyter nbconvert --to notebook --execute --inplace Task3/Predictive_risk_model.ipynb
```

Notebook 本身重新运行主模型、概率积分及回测，然后展示结果。完整复现依赖同一仓库中的 Task 1 年度表、Task 2 历史气象表、PCA 代码、变换文件和 HURDAT2 源快照。不能只拷贝 Task3 文件夹。

参数见 [config.json](config.json)；程序针对 2026 年本研究窗口设计，并不是可直接配置任意日期的通用预报系统。依赖未锁定，数值库版本变化可能造成小幅浮点差异。

## 与后续任务的边界

32,768 个 Sobol 数值积分点用于本次后验概率计算，物理范围筛选后保留 32,700 个。它们**不等于**已经完成 Task 4 要求的晚秋天气情景模拟和单变量不确定性归因。Task 4 仍需明确晚秋扰动、时间关联与归因方法；Task 5 仍需成本、可避免损失、提前量及行动权限，才能给出经论证的支出阈值。
