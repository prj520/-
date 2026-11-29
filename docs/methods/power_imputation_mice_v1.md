# MICE扩展：执行方案与代码导航

## 本次任务

沿用原来32个人工缺口，在原5方法之外新增两种成熟MICE实现。先比较验证，不填任何真实缺失，也不进行天气选点或新能源预测实验。

| 步骤 | 内容 | 验收 |
|---|---|---|
| 1 冻结核验 | 原配置、32份输入/答案、源数据及旧结果全部算指纹 | 与v0原记录相同；不重新选窗 |
| 2 登记方法 | 线性PMM、随机森林PMM；每案例100份 | 参数在评分前固定 |
| 3 新增比较 | 32案例×2方法 | 64次评估；先插补，再读答案评分 |
| 4 同窗汇总 | 新2方法与旧5方法只读结果合并 | 224组指标；53,760行预测对照 |
| 5 读回审计 | 重算点误差、区间、CRPS及供体来源 | 所有人工窗口一致；原始真实NaN仍为1,632 |
| 6 真实填补 | 不执行 | 程序没有此命令 |

## 新增方法是什么

**MICE-线性PMM**使用`statsmodels.imputation.mice.MICEData`。先在可见行上拟合出力对时间特征的线性回归，再从系数近似抽样分布抽参数。对缺失行预测后，从预测均值相近的5个已观测候选中随机抽取一个供体原值。重复更新，保存100份。

**MICE-随机森林PMM**使用`miceforest.ImputationKernel`，条件模型为LightGBM的`random_forest`模式。创建100个数据集，每个数据集一轮拟合和随机供体抽样；每个模型48棵树、最大深度8、最多31叶、叶最少20个观测，其余参数完整保存在配置中。不是R包`mice`的CART或RF后端复现。

两者都不是把一条点预测复制100次。PMM的随机供体以及参数/模型变化用于生成不同补全，但不能因此保证所有时序统计推断都有效。

### 为什么这里只有一轮

只有`power`一列缺失，其他9列全是由时间戳生成的完整特征。没有第二个待补变量将上轮结果反馈给power模型。因此每次更新的模型都只用已观测出力拟合，一轮便可取得一份条件抽样；盲目再迭代几十轮不会增加新的上下文信息。

这是MICE适用于单个不完整变量的情形，不是完整的多列缺失联立实验，更不等于通用的时序依赖已经解决。不应为了让MICE显得“链式”而故意多遮一列。

### 时间信息与公平性

沿用v0局部线性趋势、3阶日内傅里叶和1阶周内傅里叶，去掉常数列后9列。线性MICE另带截距；树不需要截距。没有天气、没有从完整原值构造的出力滞后、没有其他案例答案。

两个新增方法没有显式整段AR残差桥；原AR(1)模型有，所以本次比较包含结构差异，而不是“只改库名”。这是登记好的MICE基线，不能从结果概括所有时序MICE的好坏。

遮挡、前后各14日的可见上下文、最终留出期、100份抽样、逐点中位数、逐点90%区间和评分公式均与v0相同。旧5方法只读复用，不重跑。新增方法是在已看过v0后追加的开发期探索，参数不再根据本轮结果调整。

## 应该看什么

1. 先看`outputs/imputation_validation/mice_v1_20261017/执行表.md`与`MICE对比报告.md`。
2. 参数看`configs/power_imputation_mice_v1.json`。
3. 方法代码看`src/preprocess/power_mice_methods.py`，从`build_mice_table`到`mice_impute_case`，再看`finish_result`；每个逻辑块有中文注释。
4. 正式实验看`src/evaluation/run_power_mice_validation.py`的`run_comparison`，不是测试文件。
5. `tests/test_power_mice_validation.py`只检查程序：输入隐藏、同种子复现、供体合法、已知值不变与危险配置拒绝，不代表正式实验效果。

仍按逐案例MAE等权平均排序，同时看RMSE、归一化MAE、爬坡误差、90%覆盖率、区间宽度和CRPS。PMM保留供体范围，但可能不够平滑；MICE不自动优于原方法，区间也需实际验证。真实缺口和人工缺口的缺失机制未必相同。

## 运行命令

项目已有独立环境`.venv-imputation`，不改全局Python。重新部署时：

版本固定为miceforest 6.0.5与LightGBM 4.6.0；4.7.0改变了miceforest调用的内部预测接口，本轮已用小样本检查并固定兼容版本，没有改第三方源码。

```powershell
python -m venv --system-site-packages .venv-imputation
.\.venv-imputation\Scripts\python.exe -m pip install -r configs/power_imputation_mice_requirements.txt
```

程序自检与正式比较分别是：

```powershell
.\.venv-imputation\Scripts\python.exe -m unittest discover -s tests -p test_power_mice_validation.py -v
.\.venv-imputation\Scripts\python.exe -u -m src.evaluation.run_power_mice_validation
```

旧样本、原始数据、旧结果只读使用；新报告、普通CSV、压缩样本与图均在`outputs/imputation_validation/mice_v1_20261017/`。C002的两个`example_100_*.csv`为96行×100份样本，可直接打开数值。

## 原始资料

- [MICE框架原始论文](https://www.jstatsoft.org/article/view/v045i03)。
- [statsmodels MICEData官方说明](https://www.statsmodels.org/stable/generated/statsmodels.imputation.mice.MICEData.html)。
- [miceforest ImputationKernel官方说明](https://miceforest.readthedocs.io/en/latest/ImputationKernel.html)。
- [miceforest官方源码](https://github.com/AnotherSamWilson/miceforest)。
- [R mice-CART官方说明](https://amices.org/mice/reference/mice.impute.cart.html)，用来理解CART供体法；并非本轮所运行实现。
