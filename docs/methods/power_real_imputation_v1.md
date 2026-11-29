# 真实出力缺口填补

2026-10-21用户明确授权，采用已比较的日周期回归+AR(1) MI，填2025-05-28至2026-08-30的真实缺口。
这是全量人工比较之后的独立执行阶段。旧配置、32个人工案例、答案及三轮结果均不修改。

## 执行表

| 步骤 | 执行内容 | 核对标准 |
|---|---|---|
| 1 | 检查源表、配置、真实缺口和旧质检 | 44,160位置、42,528观测、1,632缺失、8段、源指纹匹配 |
| 2 | 运行真实填补自检 | 单缺口复现旧数学、多缺口共享参数、不回灌生成值、不改零值 |
| 3 | 一次全量贝叶斯拟合并抽100份 | 仅已知出力进入似然，每份共同参数生成全部缺口 |
| 4 | 导出两份主数据和100份完整MI | 普通CSV，不把生成值改标为实测 |
| 5 | 新进程读回并按种子重新生成 | 原值逐值相同、NaN副本保留、100份可复现、旧产物不变 |

## 方法

模型仍为时间回归加平稳AR(1)高斯残差，复用旧`regression_posterior`和`ar1_bridge`，不另造一个插补算法。
三阶日周期、一阶周周期、趋势、Normal-Inverse-Gamma先验、rho网格及100份均继承原配置。
真实8段同时未知，全部从拟合似然中积分掉；不按缺口先后填入并重新训练，不读人工答案、不引入925点天气。
每份先抽rho、创新方差、整组回归系数，再抽各缺口的AR桥。已知端点条件下各桥独立，但共享参数保留跨缺口不确定性。

人工比较每例用缺口中点居中。本次对多段进行一个联合模型拟合，统一用完整时间窗中点居中。
14天仅为趋势数值尺度，不限制拟合范围；这一统一参考点在参数文件中明示，不声称与旧人工案例逐值相同。
负值样本保留并标记，不截零、不选样、不添加尚未比较的非负模型。
真实缺口没有真值，所以不计算其MAE或实际覆盖率。

## 文件和字段

数据目录：`data_processed/power/real_imputation_v1_20261021/`。

| 文件 | 内容 |
|---|---|
| target_original_missing_15min.csv | 完整时间轴与原六列，真实NaN保留 |
| target_filled_median_15min.csv | 主目标列填入100份的逐点中位数，另外保留原目标与标记 |
| target_multiple_imputations_15min.csv | 44,160行，100列分别是一份完整时序，所有观测在每份中原样保留 |

普通CSV均保留，另有gzip压缩副本供传输。每个文件只有44,160行，不触及Excel行数上限。
`target_renewable_power`为新完整目标；`target_renewable_power_observed`仍有真实缺失。
`is_imputed`与`gap_id`用于追踪生成位置。`target_status`与`row_exists`仍是原源记录状态。
`imputation_lower90/upper90`是未校准逐点模型区间，只在原缺失点有值。
`imputation_negative_probability`记录每点100份中负值比例，`imputed_point_negative`标记中位数是否为负。

结果目录：`outputs/power_imputation/real_v1_20261021/`，含缺口汇总、后验与100组参数、可视图、质量摘要和读回审计。
G001左侧在当前窗内仅1天观测；多日缺口与出现负样本的时刻需要保留检查标记，不能当成已恢复真值。
源出力单位和实际/预测口径待确认，补新能源合计而不是拆分风电、光伏。
这份全时段离线重建数据不能直接冒充独立日前预测验证，后续实验由用户另行指挥。

## 命令与代码

```powershell
.\.venv-imputation\Scripts\python.exe -m unittest discover -s tests -p test_power_real_imputation.py -v
.\.venv-imputation\Scripts\python.exe -u -m src.preprocess.fill_power_real_missing --stage fill
.\.venv-imputation\Scripts\python.exe -m src.preprocess.fill_power_real_missing --stage audit
```

先读`configs/power_real_imputation_v1.json`，再读数学过程`src/preprocess/power_real_imputation_methods.py`和正式入口`src/preprocess/fill_power_real_missing.py`。
各逻辑块附中文注释。再次执行fill遇到已完成目录会只做审计；半成品不自动删除或覆盖。
