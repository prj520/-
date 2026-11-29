# 广东气象候选网格 v0.2：省界地图审阅稿

![广东省界上的候选网格](../../outputs/figures/candidate_grid_v0_2_guangdong_map.png)

## 建议候选池

从 [v0.1完整外框](../../data_processed/geography/candidate_grid_v0_1_envelope.csv) 的925个0.25°规则坐标中，按以下预先定义的地理规则保留415个点。此处只确定**允许选点的位置**，尚未运行气象数据下载、预测模型或选点算法。

| 类别 | 点数 | 规则 |
| --- | ---: | --- |
| 广东省界内 | 254 | 坐标落在广东省行政边界多边形内 |
| 省界相邻一圈 | 120 | 与任一省内网格点在行、列或对角方向相邻一个0.25°网格步长；不含省内点 |
| 海上风电带补点 | 41 | 以已知海上风电项目最近的网格点为中心，保留周边一圈中尚未被前两类覆盖的点 |
| **建议候选池** | **415** | 三类的并集，点位唯一 |
| 外框其余点 | 510 | 保留在审查表和底图中，不进入建议候选池 |

建议候选池文件：[candidate_grid_v0_2_recommended.csv](../../data_processed/geography/candidate_grid_v0_2_recommended.csv)。完整925点及类别：[candidate_grid_v0_2_all_with_roles.csv](../../data_processed/geography/candidate_grid_v0_2_all_with_roles.csv)。地图：[candidate_grid_v0_2_guangdong_map.png](../../outputs/figures/candidate_grid_v0_2_guangdong_map.png)。

## 覆盖核验

- 广东省会广州、深圳、阳江、湛江的代表性坐标落在广东省界内；香港代表性坐标不在该省界内。
- 对GEM中广东、当前状态为已投运、且 `Start year <= 2025` 的147条风电和184条集中式光伏记录，每条到最近建议网格点均小于20公里；最远分别约18.97公里和18.33公里。
- 用于海上补点的已知项目为35条。海上项目到建议网格点最远约16.45公里。
- GEM光伏有127条已投运记录缺少明确投运年份，未用于上述时间口径的覆盖核验。GEM不能完整代表分布式光伏，因此广东省界内网格全部保留。

## 地图边界与研究限制

省界来自 [geoBoundaries 的 gbOpen 中国 ADM1 简化版](https://www.geoboundaries.org/api/current/gbOpen/CHN/ADM1/)（该数据表示2019年的边界，许可为 Public Domain）。项目内保存了[原始GeoJSON](../../data_raw/geography/geoboundaries_china_adm1_simplified.geojson)及[提取的广东几何](../../data_processed/geography/guangdong_boundary_extracted.geojson)，便于复核。原始属性将广东误写为 `Guangzhou Province`；本稿依据该几何经纬度范围并对照城市位置识别为广东，正式论文制图前应再与权威边界数据交叉核对。地图用于**实验候选范围讨论**，不是行政测绘成果。

风电、光伏项目来自本地GEM 2026年2月工作簿。项目分期可能共用近似坐标；“目前已投运”也不自动说明它在历史样本每一天都已投运。项目坐标在本稿只用于空间覆盖检查和海上补点。若后续用容量计算能源权重，需要按预测日期建立资产版本，并处理投运年份缺失问题。

## 给师兄确认的问题

1. 主实验候选域是否采用这415点，还是海上风电带应向外再扩一圈？
2. 省界相邻一圈是否保留行、列、对角共8个方向？当前是此规则。
3. 边界和海上项目位置复核后，再冻结候选池；所有选点方法从同一份冻结清单中选K点。

本稿只更新候选网格地图与名单，天气数据尚未下载。
