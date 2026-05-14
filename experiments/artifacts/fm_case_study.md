# FM 甘特图案例研究记录

## 实验配置
- **实例**：`dataset/SALBP_benchmark/small data set_n=20/instance_n=20_1.alb`
- **模型**：`checkpoints/flow_matching-epoch=8202-val_loss=0.0733.ckpt`
- **运行脚本**：`experiments/fm_gantt_case_study.py`
- **生成图片**：`experiments/artifacts/fm_case_study_instance_n=20_1.png`
- **指标 JSON**：`experiments/artifacts/fm_case_study_instance_n=20_1.json`

## 关键结果
- Gurobi 基线最优工位数：3
- FM 生成解工位数：3（与基线一致，quality_gap = 0）
- 节拍时间：1000
- 工位负载：Station1=896、Station2=991、Station3=995
- 采样统计：共生成 2 个候选解，找到 1 个可行解（成功率 50%）

## 论文描述草稿
> 为直观展示模型生成解的可行性和质量，图 X（甘特图）给出了 FM 模型在 `instance_n=20_1` 上生成的调度方案。可以看到，该方案严格满足公式 (4) 定义的所有优先级约束以及公式 (3) 的周期时间限制；三条生产线工位负载依次为 896、991、995，均不超过节拍时间 1000。最终仅使用 3 个工作站，与 Gurobi 求得的最优解完全一致，质量达到最优水平。这表明 FM 模型不仅学习了历史调度策略，还能在未见过的任务实例上推广并生成新的高质量可行解。

（如需在正文中插图，请引用 `experiments/artifacts/fm_case_study_instance_n=20_1.png`。） 

