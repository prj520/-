# MICE扩展比较报告

## 本轮做了什么

新增MICE-线性PMM和MICE-随机森林PMM，各32案例、100份补全。与原5方法合并只读结果，共224次评估。
没有重新选遮挡窗口，没有填补真实缺口；1,632个真实NaN保留，旧实验与原数据文件指纹不变。
建模窗口2025-05-28至2026-08-30；所有人工缺口及其背景早于2026-06-01留出期。

## 两个新增方法

1. **MICE-线性PMM**：调用statsmodels.MICEData，OLS条件模型、Gaussian系数扰动、k=5预测均值匹配；更新100次，每次保留一份。
2. **MICE-随机森林PMM**：调用miceforest.ImputationKernel及LightGBM random_forest模式，100个数据集，每份更新1轮，k=5供体匹配。不是R的mice-CART或mice-rf复现。

两个方法只允许power缺失，预测列都是完整时间特征。因此不存在多列缺失相互反馈，每次拟合仍仅使用可见出力；一轮即可生成一份条件抽样，100轮不是收敛证明。
共同特征为原版局部趋势、3阶日周期和1阶周周期（除截距外9列）。不使用天气、原始完整列滞后、其他案例的隐藏答案。
PMM取的是预测值相近的已观测供体原值，不是把预测均值直接填入。两种方法均未显式建模整段残差联合时间相关，份间不同也不自动保证统计推断有效。

## 相同条件

- 32个冻结案例，四季×1/2/3/4天×2次；共7,680个遮挡点，缺口前后各14个完整日。
- 七种方法使用相同遮挡和答案；旧5方法的数值未重跑、未挑选或修改。
- 属于离线内部缺口重建，可用缺口后已知背景；不是当时可执行的日前预测。
- 所有概率方法保存100份，点估计为逐点中位数，区间为逐点5%-95%分位数；没有用Rubin合并把缺失值变成唯一真值。
- 参数在本轮评分前固定，不因排名再调参。此次是在已查看v0后追加的开发期探索，不是预先盲测的最终结论。

## 点误差

主排序为各案例MAE等权平均，不按缺口长度加权；源字段单位未核实，不称MW。nMAE分母为可见背景平均绝对出力，不是装机容量。

| 方法 | MAE | RMSE | nMAE（%） | 爬坡MAE |
|---|---:|---:|---:|---:|
| 日周期回归+AR(1) MI | 1534.92 | 1981.84 | 21.81 | 196.78 |
| MICE-随机森林PMM | 1855.24 | 2289.41 | 26.25 | 299.21 |
| 同一时刻中位数 | 1995.99 | 2405.13 | 28.20 | 212.47 |
| MICE-线性PMM | 2086.42 | 2506.24 | 29.48 | 474.39 |
| 日周期贝叶斯回归MI | 2097.73 | 2481.73 | 29.60 | 411.28 |
| 线性插值 | 3450.11 | 4891.91 | 48.96 | 279.48 |
| PCHIP保形插值 | 3472.90 | 4938.85 | 49.36 | 279.40 |

- MICE-线性PMM：相对原AR(1)，在32个案例中MAE更低的有8个。
- MICE-随机森林PMM：相对原AR(1)，在32个案例中MAE更低的有11个。

## 概率质量

| 方法 | 90%区间覆盖率 | 宽度 | CRPS | 负样本率 |
|---|---:|---:|---:|---:|
| 日周期回归+AR(1) MI | 81.9% | 5328.90 | 1120.37 | 2.03% |
| MICE-随机森林PMM | 55.3% | 3587.18 | 1449.32 | 0.00% |
| MICE-线性PMM | 81.3% | 7256.22 | 1481.05 | 0.00% |
| 日周期贝叶斯回归MI | 83.4% | 7659.97 | 1487.51 | 3.01% |

覆盖率目标90%；明显不足说明区间偏窄或条件分布失配，不能只凭MAE选真实填补方案。PMM保留供体范围，但长缺口中逐点随机供体可能破坏轨迹平滑性，应同时看爬坡误差与样本曲线。

## 图表

![七方法误差与概率覆盖率](figures/mice_comparison.png)

![固定案例的三方法曲线](figures/mice_example_gaps.png)

## 结论边界与下一步

本轮开发期主指标最低为 **日周期回归+AR(1) MI**。这不能证明该方法在所有缺失机制或边缘缺口上最好，也不能证明MICE本身无效或普遍优于其他MI。
案例背景可能重叠，未作独立重复显著性声明。仅测试“完整时间特征+一列缺失”的MICE基线，未测试滞后联立插补、整日宽表、时序状态空间或天气辅助的MICE。
仍停在比较验证，真实缺口须由用户另行决定；没有真实填补命令。

## 文件与代码

- `执行表.md`：本轮流程与完成状态，不是单元测试结果。
- `case_metrics.csv`、`method_summary.csv`、`by_gap_length.csv`、`by_season.csv`：七方法指标。
- `paired_case_mae.csv`：同一个案例中逐方法MAE及相对AR(1)差值。
- `predictions.csv`：53,760行七方法对照，含原值、估计及概率区间；另有gzip版。
- `example_100_mice_pmm.csv`、`example_100_mice_rf_pmm.csv`：C002一日缺口各100份，可直接用Excel查看。
- `imputations/`、`diagnostics/`：新增64个抽样文件、64个诊断；旧概率文件仍在v0目录，不复制覆盖。
- `config_snapshot.json`、`frozen_artifacts.json`、`integrity_checks.json`、`validation_summary.json`：配置、旧材料指纹、读回审计、版本。
- 正式实验：`src/evaluation/run_power_mice_validation.py`；方法：`src/preprocess/power_mice_methods.py`，均逐段中文注释。

## 方法来源

- [statsmodels MICEData](https://www.statsmodels.org/stable/generated/statsmodels.imputation.mice.MICEData.html)：官方线性MICE/PMM实现。
- [miceforest ImputationKernel](https://miceforest.readthedocs.io/en/latest/ImputationKernel.html)：多数据集、条件模型和随机供体匹配。
- [miceforest源码与默认参数](https://github.com/AnotherSamWilson/miceforest)：本轮RF模式来自其官方实现，参数见配置快照。
- [MICE原始方法说明](https://www.jstatsoft.org/article/view/v045i03)：链式方程框架，不意味着自动解决时间依赖。
