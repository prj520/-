# 广东新能源预测与气象选点

GitHub 版本包含项目代码、配置、测试和汇总结果。复现出力实验需自行准备经授权的原始出力数据。文中指向本地课题方案、原始数据、逐点预测和模型文件的链接供完整工作目录使用。M0 报告记录当次日期划分下的验证成绩，正式划分和最终测试成绩仍待确认。

本项目按[课题实施方案](docs/plan/EMS_广东新能源课题实施方案_V0.1.docx)第11节整理。首个无气象 LightGBM 基线已完成滚动验证，确定使用 1 天历史出力窗口。[M0 结果、配置、代码与逐点预测](docs/reports/forecasting/M0_历史窗口验证.md)

## 目录

| 目录 | 放什么 |
| --- | --- |
| `data_raw/power/` | 原始广东15分钟边界数据CSV；保留原文件名，不在这里清洗 |
| `data_raw/weather_era5/` | ERA5原始接口批次及下载进度 |
| `data_raw/weather_nwp/` | ECMWF IFS逐次历史预报原始批次及下载进度 |
| `data_raw/assets/gem/` | GEM各能源项目追踪器原始工作簿 |
| `data_raw/geography/` | 原始省界等地理资料 |
| `data_processed/power/` | 15分钟目标、完整日历与日期质量表 |
| `data_processed/geography/` | 925点外框、415点建议池等候选网格 |
| `data_processed/weather_era5/` | 全量ERA5完成后的逐小时长表与质量摘要 |
| `data_processed/weather_nwp/` | 已完成目标日的ECMWF逐小时长表与质量摘要 |
| `data_processed/pilot_2026-07/` | 2026年7月试验快照与时间对齐示例 |
| `configs/` | 数据口径与后续实验配置说明 |
| `src/preprocess/`、`src/features/`、`src/visualization/` | 下载、整理、特征对齐和可视化代码 |
| `src/site_selection/`、`src/forecasting/`、`src/evaluation/` | 后续基线与方法代码的预留位置 |
| `outputs/figures/`、`outputs/metrics/`、`outputs/selected_sites/`、`outputs/models/` | 图、指标、选点结果与模型产物 |
| `docs/` | 研究报告、数据字典、方案与数据使用说明 |
| `notebooks/` | 临时探索，不作为最终可复现流水线 |
| `tests/` | 下载与数据校验测试 |

## 当前状态

- 出力目标已按建模口径缩至2025-05-28起：完整可用443天、42,528个15分钟真实值；全量源数据仍保留。字段单位及“实际出力/预测值”口径仍待数据提供方确认。见[建模时间窗](docs/data/model_window.md)与[目标及ERA5说明](docs/data/weather_era5.md)。
- 925点ERA5全时段、ECMWF历史逐次预报均在断点续传，**不能把当前缓存称作全量数据**。实时状态分别看 [ERA5进度](data_raw/weather_era5/full/download_progress.json) 和 [ECMWF进度](data_raw/weather_nwp/ecmwf_ifs/download_progress.json)。
- ECMWF使用目标日前两日18:00 UTC起报批次，暂定在目标日前一日12:00北京时间做决策；精确历史发布时间仍需核实。见[历史预报说明](docs/data/weather_nwp.md)。ERA5仅用于机制或理想天气对照，不能替代业务日前预报。
- 研究材料从[第一轮调研清单](docs/research/第一轮调研_任务清单与阅读资料.md)、[广东能源结构报告](docs/research/广东能源结构调研_面向气象选点_初稿_2026-09-14.md)和[候选网格说明](docs/methods/candidate_grid_v0_2_review.md)进入。

## 运行入口

在本目录打开终端，先运行 `python -m unittest discover -s tests`。两条下载器分别为：

```powershell
python -m src.preprocess.download_weather_full --batch-size 5 --max-new-batches 45 --min-interval-seconds 165 --max-rate-limit-wait-seconds 3900
python -m src.preprocess.download_ecmwf_full --max-new-batches 45 --min-interval-seconds 10 --max-rate-limit-wait-seconds 3900
```

现有自动任务按北京时间每天05:30续传ECMWF、08:30续传ERA5。下载器会跳过并验证已有批次；本项目不使用多账号、代理或换IP绕过接口额度。需要仅检查缓存与路径时，将 `--max-new-batches` 设为 `0`。

项目根目录的 `node_modules` 是当前环境的依赖链接，`__pycache__` 是 Python 生成的缓存。M0 配置在 `configs/`，运行入口在 `src/forecasting/`，逐时序预测和运行清单在 `outputs/metrics/m0_lgbm_window_v1/`。

## 出力插补验证

人工遮挡与方法比较入口见[执行方案及代码导航](docs/methods/power_imputation_validation_v0.md)。这一独立任务不输入天气、不启动预测/选点实验、不填补真实缺口。顺序为单元测试、`--stage prepare`、`--stage compare`；结果保存在 `outputs/imputation_validation/v0_20261017/`。

MICE扩展见[新增两方法的执行方案与代码导航](docs/methods/power_imputation_mice_v1.md)：固定复用同32个遮挡窗口，新增线性PMM与随机森林PMM，各100份；旧结果不改写。正式入口为 `src/evaluation/run_power_mice_validation.py`，新结果在 `outputs/imputation_validation/mice_v1_20261017/`，仍不填真实缺口。

用户确认的全量重比较见[全量观测执行口径](docs/methods/power_imputation_full_v2.md)：原32个缺口不变，纳入2025-05-28至2026-08-30所有可见值（包括之前预留的日期），重跑七方法。正式入口为 `src/evaluation/run_power_full_imputation_validation.py`，新结果在 `outputs/imputation_validation/full_v2_20261017/`；只比较人工缺口，不填真实缺失，也不宣称保留原留出期独立性。

## 真实出力缺口填补

2026-10-21用户另行授权真实缺口填补，方法为日周期回归+AR(1) MI，沿用全量已知出力口径。执行表、字段和命令见[真实填补方案](docs/methods/power_real_imputation_v1.md)。新入口 `src/preprocess/fill_power_real_missing.py` 独立于旧验证器，输出至 `data_processed/power/real_imputation_v1_20261021/`，不覆盖原源表或旧实验。保留原NaN版、中位数填补版及100份完整MI；生成值明确标记，负样本原样保留，不启动气象下载、选点或预测实验。

**当前正式使用截0版**：2026-10-22用户确认只将上述保存样本在真实缺口中的负数设0，不重新拟合或更换模型。成品在 `data_processed/power/real_imputation_clipped_v2_20261022/`，见[截0执行与核验](docs/methods/power_real_imputation_clipped_v2.md)。原观测、原33个零值、原NaN副本及旧正式版本不变；后续非负约束探索代码与结果已清理。
