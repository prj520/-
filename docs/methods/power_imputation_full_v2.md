# 全量观测比较：执行口径与代码导航

## 本轮口径

用户已明确：全量是整个2025-05-28至2026-08-30的所有已观测值，除去真实缺失和当前人工挖掉的缺失。原32个缺口及答案不变。

因此包含此前预留的2026-06-01至2026-08-30。前两轮的配置和结果保留，不为迎合新口径回改历史记录。

| 步骤 | 执行内容 | 验收 |
|---|---|---|
| 1 冻结核对 | 原32个缺口、原答案、源表与两轮旧输出做指纹 | 不重选窗口、不覆盖旧结果 |
| 2 建全量输入 | 每案例44,160行，真实NaN与人工NaN分列 | 42,528个源观测减去本例96至384点，剩余全可用 |
| 3 重跑七方法 | 所有方法重新拟合或插值，不只重跑赢家 | 224组评估，四概率方法每组100份 |
| 4 同窗范围对照 | 全量与原前后14天比较 | 同一人工答案，MAE等原值尺度指标对照 |
| 5 读回审计 | 输入、样本、指标、供体及旧文件指纹 | 1,632个真实NaN未变，53,760行人工对照 |
| 6 真实缺口填补 | 不在本轮授权范围内 | 不执行，无此命令入口 |

## 全量到底如何使用

每次只隐藏当前案例，不同时隐藏全部32案例。其他案例在当前这次比较中原本已观测的值仍可用于拟合。这相当于32次逐块留出实验，而不是一个80天缺失的大实验。

源表始终是44,160个连续15分钟位置。实际缺失的1,632点保持NaN，人工缺口另有标记；不删除缺失行后拼接时间。

样本目录的`cases.csv`是原清单的逐字节副本，其中旧`context_start/context_end`仅用于追溯原局部实验，不是本轮拟合范围。本轮范围、44,160行日历与每例可见点数见同目录`case_scope.csv`。

- 线性/PCHIP：在完整时间索引上使用全部可见点；算法局部性质可能令结果与旧版相同，这是正常现象。
- 同时刻中位数：使用全时段可见日的同一15分钟位置。
- 两贝叶斯回归：全部可见位置估计参数，真实缺失在似然中积分掉，AR转移保留实际时间距离；只抽当前人工段，不生成自然缺口的补全。
- 两MICE：先在原日历构造时间特征，再仅将已观测行及人工待补行交给官方库。自然缺失行不进入模型表，也不生成其补全值；这里没有使用行间邻接作为输入。

## 本轮只改变数据范围

保留3阶日内傅里叶、1阶周内傅里叶与趋势，不加入天气、滞后出力、年内季节项或新残差模型。树参数、100份抽样、PMM设置与逐案例随机种子保留。

趋势仍以原案例缺口中点为零，以14天为数值单位；这里的14不再限制训练范围。这样可以保持原局部窗口内的设计矩阵与原先一致，避免因改居中和尺度，偷偷改变回归先验。

标准化参数使用该案例的全部可见值重新计算。这是扩大样本后的正常变化，不使用人工答案。负值样本和区间不足本轮只报告，不同时调整，以免无法区分数据范围与模型修正的影响。

主指标仍为32案例MAE等权平均。新nMAE分母是全量可见均值，旧nMAE是局部可见均值，两者不可直接比较；跨范围主要比较原值尺度MAE、RMSE、CRPS及覆盖率。

## 关于原“留出期”

留出期是此前人为预留、用于后续独立评估的日期，不是原始缺失。本轮按用户确认纳入这些观测，适用于离线历史重建方法比较。

因此，不能再称本轮拟合对那段日期完全未知。之后若开展严格独立的出力预测评估，需要按当次预测的数据分区重新拟合预处理，不能直接把用了测试期观测制作的训练标签当作无测试信息的标签。

这不妨碍当前全量插补比较，也不意味着自动开始后续预测实验。

## 代码阅读顺序

1. `configs/power_imputation_full_v2.json`：先看包含全部日期和禁止实际填补的开关。
2. `src/evaluation/run_power_full_imputation_validation.py`：`build_full_input`解释先遮挡再拟合，`compare_full`是真正224次比较，`audit_full`读回核验。
3. `src/preprocess/power_full_imputation_methods.py`：`check_full_case`区分两种缺失，`full_impute_case`是七方法入口。
4. `src/preprocess/power_mice_methods.py`：新增的`mice_impute_table`共享官方MICE调用；原局部入口仍保留原检查和原特征。
5. `tests/test_power_full_imputation_validation.py`：程序自检，包含C002旧MICE抽样的逐值复现；不是正式实验结果。

代码各逻辑块附中文注释。全量结果在`outputs/imputation_validation/full_v2_20261017/`，输入在`data_processed/power/imputation_validation_full_v2/`。

## 执行命令

```powershell
.\.venv-imputation\Scripts\python.exe -m unittest discover -s tests -p test_power_full_imputation_validation.py -v
.\.venv-imputation\Scripts\python.exe -u -m src.evaluation.run_power_full_imputation_validation --stage compare
.\.venv-imputation\Scripts\python.exe -m src.evaluation.run_power_full_imputation_validation --stage audit
```

`compare`会准备输入。中断后使用同一命令续跑逐方法缓存；缓存绑定输入、配置与代码指纹，设置发生变化时拒绝悄悄复用。

所用依赖仍为项目`.venv-imputation`与`configs/power_imputation_mice_requirements.txt`，不新增下载任务。
