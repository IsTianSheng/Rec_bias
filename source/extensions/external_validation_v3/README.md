# 新用户与跨域验证 v3

研究设计见 [PLAN.md](PLAN.md)。全部原始数据和模型使用服务器现有文件。

当前主入口（已有 v2 → v3，严格串行、重启续跑）：

```bash
bash /gemini/code/research/rec_bias/LatentSteer/research_geometry_decision_v1/extensions/run_stream.sh
```

入口先跟随已经运行的 v2，无需停止或重新运行它；v2 全部完成并通过独立审计后，自动运行 v3 的 smoke、校准、持出验证、层迁移与分析。状态在上级 `stream_status.json`，分阶段状态在各版本 `outputs/queue.json`。出错停止，日志保留具体错误。

CPU 数据准备可先单独运行：

```bash
python code/prepare.py --dataset all
python code/fixtures.py
python verify_analysis_fixture.py
python verify_primary_profile_fixture.py
```

数据 manifest 记录每阶段用户数、历史用户重叠和文件哈希。数据构建中断只重建未提交的数据集；GPU 每个完整 context 都有原子 commit，重启只重做尚未提交的 context。

本版本新增 ML-25M 2,048 名选定评估用户（训练 user/item 5-core）。Steam 的训练 5-core 收敛为空，保留该记录，另按提前固定的训练 3-core 作探索复现。实际可定义的用户数、排除原因和 Steam 的探索性定位必须据最终数据与实验记录报告。原始用户数量、提示排列数量和统计独立用户数分别计数。

已构建的数据：ML-25M 256 校准 / 2,048 选定评估用户，其中 2,046 人候选组可定义；Steam 216 校准 / 866 选定评估用户，其中 861 人可定义。ML-25M 所选用户与已审计旧 ML-25M 表零重叠；Steam 866 名评估用户中 860 人曾在旧表出现，明确作为历史用户的跨域探索复现。

当前容器启动钩子已更新并读回核验。平台历史上曾重置该钩子，跨重启自动触发尚未验收；平台的持久启动命令应使用上面的 `run_stream.sh`。服务器中断后重新执行同一命令会恢复完整检查点。
