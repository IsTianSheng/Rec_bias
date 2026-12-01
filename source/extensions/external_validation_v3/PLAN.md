# 新数据验证 v3：分配保持与选择改变的条件

## 研究问题与证据

在给定候选组、模型、干预层与编辑预算时，初始概率和组内规模给出的可行性条件，以及质量梯度与选择梯度之间的几何关系，能否预测实际联合干预成功？这些关系是否可迁移到未出现在已审计历史 ML-25M 用户处理表中的新用户，并在游戏评论领域复现？

保留当前 controllability_v2 的全部实验与结果。在独立版本中加入本地完整 ML-25M 原始包和 Steam AU 原始评论，串行接续运行，不下载模型或数据。不承诺正结果；所有失败、排除与负效应保留。

## 数据与划分（先于新 GPU 结果固定）

- ML-25M：从原始 162,541 名用户构建训练目录。原始事件按时间及原始行序排列，每用户最后两条留作 val/test；迭代 user/item 5-core 只在其余训练事件执行。要求 val 和 test 物品均在训练目录。排除已审计旧 ML-25M 用户处理表的所有用户，固定 hash 顺序选择 8 名 smoke、256 名 calibration、2,048 名 evaluation 用户，不补选模型结果失败的用户。
- Steam：解析本地评论，保留含完整年份的日期，用户 ID 映射复现旧处理。可用性审计发现 train-only user/item 5-core 收敛为空（原计划保留于 protocol/PLAN_before_steam_availability_amendment.md）。在任何新 GPU 结果产生前，将该域另设为 train-only user/item 3-core 的探索复现；ML-25M 主确认维持 5-core。两次持出物品仍必须在训练目录。评论是隐式交互事件，包括不推荐评论；utility 指下一评论物品的检索效果，不解释为喜欢该物品。smoke 取 8 人，calibration 为剩余可用人数的 20%（最多 256），evaluation 取其余最多 1,024 人。若 3-core 合格人数少于 64，则显式停止该域并保留可用性结论，不再降低门槛。Steam 无论样本量均标记探索性，并单独披露历史用户重用与预处理差异。
- Steam 历史用户可能重复，逐人标记历史出现情况。ML-25M 新队列是针对已审计处理表的新用户确认，不宣称基础模型预训练排除，也不把 ML1M/ML25M 当作不同领域。
- 原始交互的时间划分与模型校准/评估的用户划分是两层：评估用户的训练历史可用于训练目录和提示构造；概率预测器只在 calibration 用户拟合。
- 候选为 test 物品与 19 个均匀负例，排除用户全部已知交互；每用户 3 个固定种子排列，所有方法共享同一候选。训练流行度决定 head20、log1p(popularity) 及历史主流度；不使用 val/test 事件计算这些统计。
- 保留原提示模板和当前实验的 chat rendering / 单字母评分接口，避免与旧结果的接口变化混淆。

## 冻结方法与对照

本地 Qwen3-8B 与 Llama-3.1-8B-Instruct，bf16、SDPA、确定性执行。主层深度 0.75；编辑半径 0.05、最多 10 次更新、trust radius 0.005。每个结果均对照真实 native 前向的完整词表 logits 与实际写回向量。

校准用户运行 v2 相同剂量与预算网格；按校准成功率选择一次投影剂量和 penalty_1/penalty_10。全体评估用户运行 joint、iter_projected、校准 penalty、校准 projected one-shot、margin_feedback 五项。前三个控制与 joint 同一半径及更新上限；同时报告实际前向/反向调用与效用，较低剂量 one-shot 是单独预算策略，不称等计算量。

诊断网格仅评估 hash 顺序前 128 人；三种子随机方向、方向旋转与相同赢家组的随机分组沿用 v2，结构上无可替代分组时记不可用而不删除主实验。前 96 名评估用户在 0.5/0.9 层迁移。角色条件只以固定特征和校准拟合器评估，不按新评估结果重写规律。

## 预测与统计

BASE 为 p0、abs_margin、nhead、log_margin_cost、initial_head；AUG 增加 -log(eta)。StandardScaler+LogisticRegression(C=1) 仅在校准用户拟合，退化事件采用固定平滑常数回退。必要条件 gate 固定。额外将 v2 的 ML1M 预测器直接迁移到 ML-25M、Beauty 预测器直接迁移到 Steam，冻结源文件后不重新拟合；域内校准与跨域迁移分别报告。

主事件：改变赢家组且 abs(delta P_head)<=0.01；严格事件另外要求相反 margin>=0.25。报告 epsilon=0.005/0.02 敏感性、head 概率漂移、组选择、NDCG/Hit/Recall、历史校准、标签总概率与不受限词表输出。

全部用户的 3 次排列先聚合，再进行用户级配对推断。固定 family=20：每数据/模型的 joint 对三个校准控制（12 项），域内 BASE-AUG Brier 差（4 项），源域零重新拟合 BASE-AUG Brier 差（4 项）。每项 50,000 次 paired bootstrap，种子 401/402，Bonferroni family alpha=0.05。报告效应、区间、用户数、方差和事件数，不将零假设未拒绝解释为等价。

2,048 是预先固定的新 ML-25M 评估用户选取数，实际可定义用户/提示数单独报告，不反复扩样直到显著。Steam 探索比较仍全部报告，但不承担稳定规律的主要确认。固定分箱检查 p0、abs_margin、eta 的成功率和样本支持，不依据新结果寻找最优分箱。

## 执行、断点与验收

CPU 现在构建并核验数据；GPU 通过上层串行 stream 在 v2 完成后接续 v3。每个 prompt/site/group 的 npz 与 JSON 原子写入后最后提交哈希 commit；重启跳过完整 commit，校验漂移/损坏即停止。源代码、计划、切分、训练统计、模型文件和校准文件绑定哈希。模型始终 local_files_only。

GPU 顺序：四个独立 smoke → 生产 release → 四个 calibration → 冻结域内预测器和源域预测器 → test release → 四个 evaluation → 四个层迁移 → 完整统计报告。源域预测器依赖 v2 的 calibration release，等待该版本完成而不读取其评估来修改本协议。

验证包括时间划分与训练目录的泄漏回归、用户不重叠、旧用户排除、候选去重/正样本位置/排列集合、训练统计重建、CPU 几何与断点检查、GPU native/suffix 一致性、结局与误差分解独立重建。失败停止串行队列并留下明确错误。
