# 稳定条件研究：扩样版本2

完整设计见[PLAN.md](PLAN.md)，功效近似与假设见protocol/power_planning.json。原版本1及其91个已提交校准上下文保留，不混合科学身份。

每数据集256名development校准用户；冻结校准产物后，使用全部原test用户（ML-1M 905名、Beauty 623名）。两模型复用用户不增加独立样本数。原qualification保持冻结。

全部最终用户运行预算0.05的核心策略与增量预测比较；完整剂量网格只在校准及最终评估前128人的预定子样本运行。定向旋转分别用64/128人，随机分组128人，跨层迁移96人。概率容差敏感性是终态重评分，不冒充重新优化的控制器。

先进行CPU与四格GPU验收，冻结源码与样本；完成四格校准并冻结预测器、剂量和罚函数选择后，生成test_release，程序才携带--unlock-test进入最终评估。最终结果不用于重新调当前版本。

前台串行运行／重启续跑：

```bash
bash /gemini/code/research/rec_bias/LatentSteer/research_geometry_decision_v1/extensions/controllability_v2/run.sh
```

只读状态：

```bash
python /gemini/code/research/rec_bias/LatentSteer/research_geometry_decision_v1/extensions/controllability_v2/status.py
```

日志为logs/pipeline.log；队列为outputs/queue.json。每prompt/site/group原子提交带哈希断点，未提交上下文重跑。随机分组若结构上只有原划分，记录不可用，不删除主实验样本。独立审计进程重建终点、实际范数与误差分解；发现问题停止本队列。

本地权重不下载，缓存后缀前向及梯度需与原生逐值一致，每终态全词表核验。最终报告在outputs/analysis/RESULTS.md，并保留全部16项预设比较及两个bootstrap种子的区间。

重启恢复钩子实际状态见outputs/boot_hook.json。平台若覆盖启动脚本，使用同一run.sh即可续跑。实验扩大后重新估计耗时，版本1的12–20小时不再适用。
