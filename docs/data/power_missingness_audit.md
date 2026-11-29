# 广东新能源合计出力缺失数据审计（建模时间窗）

> 建模时间窗从2025-05-28开始。本报告只诊断缺失情况；全量源数据仍保留，没有插补出力，也没有启动模型训练。

## 结论摘要

- 完整时间轴为 `2025-05-28T00:00:00` 至 `2026-08-30T23:45:00`，共 44,160 个15分钟时刻、460个自然日。
- 真实观测为 42,528 点，缺失为 1,632 点，缺失率 3.70%。
- 完整日 443 天；整日无记录 13 天；整日有行但目标全空 4 天。
- 缺失组成 8 个连续缺口，最长 4 天。
- 单个15分钟孤立缺点共有 0 个。当前数据没有线性插值最适合的孤立缺点。

## 连续缺口清单

| Gap | Start | End | Days | Pattern | Primary handling |
|---|---|---|---:|---|---|
| G001 | 2025-05-29 00:00 | 2025-06-01 23:45 | 4 | missing_row | `sensitivity_only_keep_separate_from_observed` |
| G002 | 2025-06-05 00:00 | 2025-06-08 23:45 | 4 | missing_row | `sensitivity_only_keep_separate_from_observed` |
| G003 | 2025-06-28 00:00 | 2025-06-28 23:45 | 1 | target_null | `benchmark_model_based_methods_keep_separate_from_observed` |
| G004 | 2025-07-01 00:00 | 2025-07-01 23:45 | 1 | target_null | `benchmark_model_based_methods_keep_separate_from_observed` |
| G005 | 2025-07-03 00:00 | 2025-07-03 23:45 | 1 | target_null | `benchmark_model_based_methods_keep_separate_from_observed` |
| G006 | 2025-11-17 00:00 | 2025-11-19 23:45 | 3 | missing_row | `sensitivity_only_keep_separate_from_observed` |
| G007 | 2025-12-30 00:00 | 2025-12-31 23:45 | 2 | missing_row | `sensitivity_only_keep_separate_from_observed` |
| G008 | 2026-03-11 00:00 | 2026-03-11 23:45 | 1 | target_null | `benchmark_model_based_methods_keep_separate_from_observed` |

## 如何理解“不删除”

- 保留完整15分钟时间轴，否则长缺口两侧会被错误拼接成相邻样本。
- 原始观测列必须保持原样；以后若做插补，应另建插补列和 `is_imputed` 标记。
- 缺失目标可以不进入监督学习损失函数，这不等于删除时间戳。
- 测试指标只能在真实观测标签上计算，不能把插补值当作真实答案。

## 本批数据的处理边界

- 1天缺口可以进入后续人工遮挡验证，比较季节中位数、状态空间/Kalman、MICE和天气驱动模型。
- 2至4天缺口只适合敏感性分析；插补结果必须与真实观测分开。
- 原全量数据中的99天缺口已通过时间窗选择排除，而不是通过插补伪造。
- 当前时间窗内最长缺口为4天，只适合在人工遮挡验证后决定是否进入敏感性分析。
- ERA5质量摘要显示925个候选点、8个逐小时变量均无空值；小时到15分钟属于时间尺度对齐，不是缺失值修复。
- 尚未下载的ECMWF日期属于数据获取未完成，不能按气象缺失值直接插补。

## 下一阶段建议（尚未执行）

1. 在完整观测日上人工制造15分钟、1小时、半天、1天和3天缺口。
2. 在同一批遮挡样本上比较简单插值、季节基线、Kalman、MICE及天气驱动模型。
3. 按MAE、RMSE、日能量偏差、爬坡误差和边界连续性选择分层规则。
4. 先按日期切分训练、验证和测试，再拟合任何插补器，防止未来信息泄漏。

## 产物

- `data_processed/power/model_window_v0/`：从2025-05-28开始的建模数据副本。
- `data_processed/power/daily_missingness_audit.csv`：逐日状态。
- `data_processed/power/missing_gap_inventory.csv`：连续缺口明细。
- `data_processed/power/monthly_target_completeness.csv`：逐月完整率。
- `data_processed/power/missingness_audit_summary.json`：机器可读汇总。
- `outputs/figures/power_missingness_audit.png`：缺失时间轴与缺口图。

## 方法参考

- Zhong, Wu and Pei (2024), *Wind power generation prediction during the COVID-19 epidemic based on novel hybrid deep learning techniques*, DOI: https://doi.org/10.1016/j.renene.2023.119863
- Tawn, Browell and Dinwoodie (2020), *Missing data in wind farm time series: properties and effect on forecasts*, DOI: https://doi.org/10.1016/j.epsr.2020.106640
- Mantuano et al. (2025), *Data imputation methods for intermittent renewable energy sources*, DOI: https://doi.org/10.1016/j.enconman.2025.119857
