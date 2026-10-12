# Task 3 — Florida Hurricane Window Risk

## 1. 结论与适用范围

以 **2026-10-12** 为发布日，预测 **2026-10-26 00:00 UTC 至 2026-11-11 00:00 UTC（不含）** 期间，至少一个飓风以 **Category 4 或 5 的登陆时强度** 登陆佛州海岸。本研究给出的后验预测均值为 **1.12396%，报告为 1.12%**。期间包含 16 个日历日；若要改为佛州当地时间边界，须重建标签并重新拟合。

这是一个**依赖指定先验及数据缺失假设的研究基线**。历史记录内未找到目标事件，无法直接估计其气象响应或完成目标事件校准。本次已交付可运行模型和条件性概率计算，但没有证明该数值就是实际风险，也没有建立业务使用条件。

| 量 | 主模型结果 |
|---|---:|
| 后验预测概率均值 | 1.12396% |
| 条件概率分布中位数 | 0.41326% |
| 条件概率分布 2.5%–97.5% 分位数 | 0.000862%–6.48224% |
| 目标窗口区域风暴数的后验均值 | 0.89822 |
| 区域风暴转化为目标登陆的平均概率 | 1.28205% |
| 实际读取的 2026 年气象变量 | 4 / 13 |
| 通过条件分布积分的缺失大气变量 | 9 / 13 |

这里的区间描述**模型内未知概率的不确定性**，不是登陆结果的频率范围；也不是跨所有合理模型的稳健区间。概率分布明显右偏，因此均值高于中位数。最终单一概率使用均值，即对未知参数和缺失天气积分后的事件概率。

## 2. 事件标签与训练样本

沿用 Task 1 的区域：8–32°N、98–60°W，日期为每年 10 月 26 日至 11 月 10 日；TD、TS、HU、SD、SS 状态均作为区域风暴暴露。每个风暴每年只计一次，而不是把每条轨迹记录当独立样本。

目标标签要求 HURDAT2 的 `L` 登陆记录、飓风状态、登陆风速 ≥113 kt，并位于 Task 1 的佛州近似框（24.4–30.75°N，87.6–79.9°W）。扩展到包含佛州的更大矩形（24–32°N，88–79°W）后仍为零个 ≥113 kt 登陆候选，因此目前零结果不依赖原矩形的细小边界差异。该检查不能消除历史遗漏、强度误差或海岸线分类限制。

| 历史期 | 年数 | 区域风暴数 | 目标风暴数 |
|---|---:|---:|---:|
| 1851–2025 | 175 | 91 | 0 |
| 1966–2025 | 60 | 38 | 0 |
| 1982–2025 | 44 | 29 | 0 |

气象回归使用 1982–2025 年的 44 个年度样本，含无风暴年份。主模型的转化率使用现代观测期 1966–2025 年的 38 个区域风暴；起点选择是建模假设，并不意味着该时期无观测偏差。另报告全历史期和气象共同期的敏感性结果。

数据来自本仓库保存的 HURDAT2 1851–2025 发布版，SHA-256 为 `75202780ce56c8458f16fbef5fb8a026b99b00878dbb95c458211b3e6ef125b4`。目标并不是“在加勒比海达到过 Cat 4–5”或“佛州受到飓风影响”。

## 3. 三个天气驱动及当前输入

保持 Task 2 的 September 前兆设计，用 9 月背景环境预测晚秋窗口。Task 2 原始设计发布日为 10 月 10 日，本次明确推进到 10 月 12 日，未将未来的目标窗口天气当作已知输入。

标准化后的 13 维变量乘以已拟合的 PCA/varimax 得分权重，得到三个因子：

1. **F1 — 区域气压与环流**（Regional Pressure & Circulation）。
2. **F2 — 海表暖度与加勒比海干燥背景**（Surface Warmth–Caribbean Dryness）。
3. **F3 — 中层湿度与风切变**（Midlevel Moisture–Shear）。

三因子保留 67.33% 标准化方差；不能宣称完全保留关键信息。Niño 3.4 和 Gulf 风切变在 Task 2 的保留度不足，因此本次增加 ENSO 直接入模和全部 13 变量的对照。因子是统计关联，不是独立的物理因果机制。

| 2026 年 9 月观测 | 数值 | 相对 1982–2025 年范围 |
|---|---:|---|
| Gulf 区域 SST | 30.7416°C | 高于历史最大值 |
| Caribbean 区域 SST | 29.6212°C | 范围内 |
| Florida 区域 SST | 30.4312°C | 高于历史最大值 |
| Niño 3.4 异常 | +2.09°C | 高于历史最大值 |

SST 由 NOAA OISST 日格点提取，以纬度余弦面积加权后对 9 月 30 天取平均；区域与 Task 2 一致。Niño 序列源文件标注 ERSST V6、1981–2010 异常基准；历史共同年份与 Task 2 数据逐年核对一致。

**关键数据缺口：** [NOAA 通知](https://psl.noaa.gov/data/notices/) 说明 R1 生产于 2026-03-17 停止。本次无法取得与训练数据同产品的 2026 年 9 月 3 区域风切变、600 hPa 湿度和海平面气压。尝试访问替代 CORe 产品未取得可用数值，不代表不存在其他数据获取途径。原始输入 CSV 将九项明确保留为 NaN；来源请求、文件哈希和访问结果见 [manifest](data/source_manifest.json) 与 [访问审计](data/data_access_audit.json)。

对标准化天气历史样本拟合 Ledoit–Wolf 收缩协方差，并以四项观测为条件得到九项缺失量的多元高斯分布：

\[
Z_M\mid Z_O=z_O\sim N\left(\mu_M+\Sigma_{MO}\Sigma_{OO}^{-1}(z_O-\mu_O),\;\Sigma_{MM}-\Sigma_{MO}\Sigma_{OO}^{-1}\Sigma_{OM}\right).
\]

对风切变 <0、RH 不在 [0,100]、气压不在 [850,1100] hPa 的抽样拒绝接受，而不截断数值后伪装成观测。拒绝率为 0.2075%。此分布只是历史统计关系的外推，不是九个当前观测，也不是正式气象预测。其均值对应 F1≈0.56、F2≈3.11、F3≈0.63；三个实际观测超出历史范围，外推风险明显。历史风切变还是月平均风矢量构造的背景指标，不能等同于日风切变模长的月平均。

## 4. 两层稀有事件模型

令 \(N_y\) 为区域风暴个数，\(K_y\) 为其中满足目标登陆条件的个数，\(F_y\) 为三因子：

\[
N_y\mid F_y,\theta\sim\operatorname{Poisson}(\lambda_y),\qquad
\log\lambda_y=a+\beta_1F_{1y}+\beta_2F_{2y}+\beta_3F_{3y}.
\]

\[
K_y\mid N_y,q\sim\operatorname{Binomial}(N_y,q),\qquad
P(K_y\ge1\mid\lambda_y,q)=1-e^{-\lambda_yq}.
\]

这种 Poisson 稀释结构明确区分区域风暴频率与“登陆地点及登陆强度”的联合转化率。没有正例时，不能可靠地拟合目标事件的普通 logistic 气象回归。本模型并未从数据学出天气对 \(q\) 的影响，而是假设 \(q\) 跨风暴、天气、年份恒定，风暴彼此可交换。这是主要结构限制。

先验为 \(a\sim N(\log0.5,2^2)\)，各因子斜率 \(\beta_j\sim N(0,0.5^2)\)。用带先验的最大后验估计和 Hessian 构造 **Laplace 高斯近似后验**；不是精确后验或 MCMC。对 38 个暴露风暴、0 个目标事件，选用 Jeffreys 先验：

\[
q\sim\operatorname{Beta}(0.5,0.5),\qquad
q\mid\text{历史}\sim\operatorname{Beta}(0.5,38.5).
\]

Jeffreys 是一种明确选择的先验，不是经验证的物理概率；有限的零事件记录只约束上尾，不能识别风险的精确大小。三个天气斜率的近似 95% 区间均跨零，不能给因子强加显著因果解释。

MAP 方程约为：

\[
\log\lambda=-0.4605-0.2681F_1+0.0840F_2+0.0624F_3.
\]

报告的单一概率通过对回归系数、转化率以及缺失天气联合积分计算：

\[
\widehat P=E_{\theta,q,Z_M\mid\mathcal D,Z_O}\left[1-\exp\{-q\exp(a+\beta^TF)\}\right].
\]

不能简单把 \(E[\lambda]\) 和 \(E[q]\) 代入非线性公式冒充该期望。使用 32,768 个扰乱 Sobol 积分点，物理筛选后 32,700 点；另一个随机扰乱的结果相差 0.00093 个百分点，支持数值显示到 1.12%，**不代表科学预测精度达到小数点后两位**。

## 5. 按时间回测

主回测预测 2002–2025 年，每年只用 1982 至前一年的训练样本。每一折重新拟合标准化、PCA/旋转、天气协方差和计数模型。测试年只给与当前相同的 SST/ENSO 四项变量，其余九项积分处理。这样避免直接使用全时期 Task 2 得分进行回测造成泄漏。

这属于使用当前历史数据版本的伪实时检验：历史发布延迟、修订版本和真正当时可用性没有完整重放。

| 模型 | 24 年 Poisson deviance（低为好） | 风暴计数 MAE | 区域有无风暴 Brier |
|---|---:|---:|---:|
| 历史恒定率 | 0.9113 | 0.6454 | 0.2723 |
| 主模型：三因子 | 0.8547 | 0.6029 | 0.2598 |
| 三因子 + ENSO | 0.7684 | 0.5921 | 0.2634 |
| 全部 13 变量（收缩回归） | 0.7914 | 0.5866 | 0.2576 |

主模型 deviance 相对历史恒定率降低约 6.2%；样本仅 24 年，未证明该差异具有统计显著性。不同指标的最佳对照不同；扩展到 1997–2025 年 29 次预测后，全部 13 变量的 deviance 最低（0.7615），三因子为 0.8138、历史恒定率为 0.8518。验证起点影响排序，不能据此宣称一个模型稳定最优。

保留三因子作为 Task 2→Task 3 的主接口，同时披露更高维对照的结果。不存在证据支持三因子已完整保留预测所需信息。全 13 变量模型斜率先验标准差设为 \(0.5\sqrt{3/13}\)，大致对齐总先验强度，但因相关性存在并非严格等价。

**上述所有验证指标衡量区域风暴数量或区域风暴发生，不衡量 Cat 4–5 佛州登陆概率的校准。** 没有目标正例时，简单预测全部为零也能得到看似好看的分类准确率，因此不报告这种误导性指标。

![Regional validation](outputs/task3_validation.png)

## 6. 先验与结构敏感性

以下保持天气层不变，仅改变转化率先验与历史期：

| 转化率历史期 | Jeffreys Beta(0.5,0.5) | 均匀 Beta(1,1) | 均值 1% 的 Beta(1,99) |
|---|---:|---:|---:|
| 1851–2025 | 0.4831% | 0.9525% | 0.4671% |
| 1966–2025（主历史期） | **1.1240%** | 2.1758% | 0.6448% |
| 1982–2025 | 1.4511% | 2.7834% | 0.6894% |

Beta(1,99) 是人为设定的稀有事件先验，提供敏感性对照，不是额外观测证据。历史期越长零事件越多会降低转化率，但早期记录的可比性较差。表格展示假设差异，**不是置信区间**。

固定主转化率设定，三因子 + ENSO 结果为 0.6939%，全部 13 变量为 0.8055%，历史恒定率为 0.8485%。三因子斜率先验标准差从 0.5 改为 0.25 或 1.0，结果分别为 1.0512%、1.1503%。这些差异说明稀有事件假设和天气表示都影响结论。

![Probability and assumption sensitivity](outputs/task3_probability_sensitivity.png)

## 7. 未涵盖的不确定性与后续工作

当前区间对 PCA 载荷、协方差估计和源数据值视作固定；未包含其估计误差、再分析修订、气象观测误差、历史漏报、海岸线分类误差、气候非平稳性、9 月到晚秋关系的变化，也没有估计天气如何改变登陆转化率。区域 Poisson 独立性与恒定转化率仍需研究。

下一步提升模型的主要途径是：取得一致可校准的 2026 年大气资料，并对替代产品做历史重叠期校准；在不混淆目标事件定义的前提下，构建更广泛的强度、路径与登陆资料或有物理依据的合成事件模型来约束转化率。本项目未运行 CAPRA，也不把 CAPRA 的一般方法当作已有预测结果。

Task 4 应另行定义晚秋天气情景的联合扰动和变量不确定性归因，不能把本次后验数值积分当作已完成该任务。Task 5 的行动阈值需要准备成本、可避免损失、提前量和决策责任等信息；本次不从 1.12% 直接推导一个无成本依据的支出阈值。

## English submission paragraph

As of October 12, 2026, our three-factor Bayesian Poisson-thinning model produces a **conditional research baseline of 1.12%** for at least one Category 4 or 5 hurricane landfall on Florida's coast during October 26–November 10, 2026 (UTC, both calendar endpoints included). We model regional storm frequency using the three September weather factors from Task 2, then apply a separately specified landfall/intensity conversion probability. The modern calibration record contains 38 regional storms and no exact target events, yielding a Beta(0.5, 38.5) conversion posterior under the chosen Jeffreys prior. Current September SST and Niño 3.4 are observed; nine unavailable atmospheric inputs are integrated over an explicitly modeled conditional distribution. The approximate model-conditional 95% credible interval for the probability is 0.00086%–6.48%. Expanding-window tests modestly improve regional storm-count predictions over climatology, but do not validate the exact landfall probability. Prior sensitivity, out-of-range current observations, missing atmospheric data, and the assumed weather-independent conversion rate prevent treating this result as an operationally calibrated forecast.
