# 正式出力填补：原模型样本截0

2026-10-22用户确认：继续使用既定的日周期回归+AR(1) MI，只对真实缺口生成的负值做 `max(x, 0)`。不重新拟合、不重抽样、不使用对数模型或其他探索模型，不排除原33个零值。

## 输入与输出

- 输入固定为 `configs/power_real_imputation_v1.json` 对应的正式100份保存样本。其模型、先验、随机种子、全量已知出力范围不变。
- 新成品在 `data_processed/power/real_imputation_clipped_v2_20261022/`，旧版只读保留以追溯。
- `target_original_missing_15min.csv`：与旧原NaN副本字节相同。
- `target_filled_median_15min.csv`：截0后100份的逐点中位数，保留原观测列及缺失标记。
- `target_multiple_imputations_15min.csv`：100份完整数据，只有原缺口负样本变0；原42,528个已知值在每份中均不变。

区间、样本标准差、负值概率由截0后的100份重新计算；源状态字段不修改。裁零是后处理，不是条件截断分布抽样，也不表示真实缺口的精度已得到验证。中位数只供代表性查看，不是另一个中位数插补算法。

## 执行与核验

```powershell
.venv-imputation/Scripts/python.exe -m unittest discover -s tests -p test_power_real_imputation_clipping.py -v
.venv-imputation/Scripts/python.exe -m src.preprocess.clip_power_real_imputations --stage clip
.venv-imputation/Scripts/python.exe -m src.preprocess.clip_power_real_imputations --stage audit
```

代码每个逻辑块附注释。核验记录在 `outputs/power_imputation/real_clipped_v2_20261022/`：质量汇总、逐单元格更改清单、完整性检查及输入/输出指纹。审计只读，不重拟合。两种入口均不启动下载、选点或预测实验。

清理范围仅为后续非负约束探索的专用配置、方法、入口、测试、说明及三轮结果目录；原32案例、MICE、全量比较与既定正式填补流程全部保留。
