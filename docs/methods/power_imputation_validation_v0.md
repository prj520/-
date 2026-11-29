# 出力插补验证：执行方案与代码导航

## 本轮边界

只做到“人工制造缺失、不同方法比较、形成验证结果”。不填补任何真实缺口，不输入天气，不启动新能源预测或选点实验。不改变已有数据文件或旧实验配置。

| 步骤 | 具体执行 | 验收标准 | 输出 |
|---|---|---|---|
| 1 数据核对 | 固定2025-05-28至2026-08-30的出力时间轴 | 44,160点、真实缺失1,632点；连续15分钟、无重复时间 | 样本元数据、源文件哈希 |
| 2 保留最终留出期 | 2026-06-01及以后不参加本次比较 | 所有案例连同上下文都早于该日期 | 配置快照、案例清单 |
| 3 人工遮挡 | 1/2/3/4天；春夏秋冬各2个重复 | 共32案例、80天/7,680个遮挡点；目标块不重叠 | 输入和答案各32份，分别保存 |
| 4 方法比较 | 对同一输入运行下列5种方法 | 方法函数拿不到答案、原值不被修改 | 160次评估、概率样本与诊断 |
| 5 验证汇总 | 总体、各长度、各季节查看指标和图形 | 不确定性与点误差分别报告 | CSV指标、PNG图、验证报告、状态执行表 |
| 6 真实缺口填补 | 用户本次明确不执行 | 原始文件哈希不变、真实NaN保留 | 没有此程序入口 |

## 为什么这样抽样

真实缺口是整天连续缺失，不能只随机删几个15分钟点。每个模拟缺口前后各14天必须原本完整，避免把“另一个真实缺口如何处理”混进方法比较。

各方法得到相同的前后已知出力，允许利用缺口之后的上下文，因为任务是离线历史重建。它不等于在缺口开始时做预测。每个案例单独拟合，隐藏答案既不参与标准化，也不参与参数估计、特征构造或抽样。只有模型输出后，评分函数才读答案。

开发期的案例目标块不重叠，背景可以重叠，因此不能当作完全独立重复或据此随意宣称统计显著。真实缺口靠近2025-05-28起点的情况没有足够前文，本轮内部缺口结果不能直接外推。

## 五种方法

| ID | 方法 | 使用信息 | 作用 |
|---|---|---|---|
| linear | 线性插值 | 缺口相邻已知点 | 简单基线，观察长缺口直线化损失 |
| pchip | PCHIP保形插值 | 可见出力及其时间位置 | 标准SciPy保形插值基线 |
| seasonal_median | 同一时刻中位数 | 上下文28个已知日的同一15分钟时刻 | 日内形状基线，不输入天气 |
| calendar_mi | 日周期贝叶斯回归MI | 时间戳、可见出力 | 趋势、3阶日周期、1阶周周期；独立残差 |
| calendar_ar1_mi | 日周期回归+AR(1) MI | 与上一方法相同 | 额外描述残差时间相关，抽取整段相关轨迹 |

两种概率方法是本项目的透明贝叶斯实现，不是MICE，不是师兄截图文章的方法复现，也不等同于任意配置的通用状态空间模型。

## 概率方法到底抽了什么

模型：`y_t = X_t beta + e_t`，`e_t = rho e_(t-1) + eta_t`，`eta_t ~ N(0, sigma^2)`。

- `rho=0`：独立残差贝叶斯回归。带AR的方法在预先列出的14个rho值上放离散均匀先验。
- 先从可见出力建立模型。缺口两侧已知点之间有时间距离，采用多步AR转移似然把缺口积分掉，不用猜测值冒充观测。
- 系数先验：`beta | sigma^2 ~ N(0, 100 sigma^2 I)`；创新方差先验：`sigma^2 ~ IG(shape=2, scale=1)`。均在可见出力标准化后使用。
- 每份补全先抽rho，再抽创新方差与整组系数，最后在左右已知端点约束下联合抽取整段缺失残差。
- 每案例保存100份样本。共用同一次系数抽样，不是给每个点独立拟合一个模型。
- 高斯模型可能产生负值。没有偷改成0，也没有设置未经核实的装机容量上限；负值比例单独报告。
- 这些是模型假设下的后验样本，不意味着模型一定正确、区间必然校准，或一定满足所有后续统计分析的相容性要求。

## 评分口径

先固定以“逐案例MAE的等权平均”作为主排序，不按结果临时换指标。同时报告RMSE、以可见上下文平均绝对出力归一化的MAE、积分偏差、包含端点的爬坡误差、90%逐点区间覆盖率与宽度、CRPS、负值比例。

概率方法统一取100份样本逐点中位数作为点估计，不能把有100个样本误认为100个独立验证案例。单位尚未核实，所有误差标为源出力单位；积分不直接称MWh。

32案例为开发期方法比较，不是最终预测测试，不保证自然缺失机制与人工遮挡相同。只给出开发期候选，不自动进入实际填补。

## 代码阅读顺序

1. `configs/power_imputation_validation_v0.json`：先看固定日期、遮挡数量、方法列表和禁止项。
2. `src/evaluation/run_power_imputation_validation.py`：从 `select_cases`、`prepare` 看样本怎么产生，从 `compare` 看先预测后读答案。
3. `src/preprocess/power_imputation_methods.py`：看 `impute_case` 的统一入口，再看 `regression_posterior` 与 `ar1_bridge` 的注释。
4. `tests/test_power_imputation_validation.py`：验证后验与稠密高斯计算一致、轨迹抽样协方差正确、输入不被改写、CRPS公式正确。

## 执行命令

在项目根目录，按顺序执行：

```powershell
python -m unittest discover -s tests -p test_power_imputation_validation.py -v
python -m src.evaluation.run_power_imputation_validation --stage prepare
python -m src.evaluation.run_power_imputation_validation --stage compare
```

依赖：Python、NumPy、pandas、SciPy、Matplotlib；无需下载天气、无需安装MICE或调用付费服务。

输入与答案在 `data_processed/power/imputation_validation_v0/`；执行表、报告、误差表、概率样本、图片在 `outputs/imputation_validation/v0_20261017/`。

## 方法依据

- SciPy PCHIP标准实现：https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.PchipInterpolator.html
- Kevin Murphy，高斯共轭后验背景：https://www.cs.ubc.ca/~murphyk/Papers/bayesGauss.pdf
- Stan时序模型说明：https://mc-stan.org/docs/stan-users-guide/time-series.html
- SciPy带状Cholesky：https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.cholesky_banded.html

上述资料支持基础算法及模型背景，不应误称为本轮自定义模型在广东出力上有效的证据；是否有效由本次遮挡验证决定。
