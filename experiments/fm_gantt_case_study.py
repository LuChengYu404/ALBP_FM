#!/usr/bin/env python3
"""
基于Flow Matching模型的案例研究：
1. 对给定SALBP实例求得Gurobi最优基线（最少工位数）。
2. 生成FM模型的调度方案，验证可行性，并绘制甘特图。
3. 输出实验指标JSON，便于在论文中引用具体数据。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import torch

from FM import FlowMatchingModule
from albp import ALBPInstance, ALBPSolver
from plot import plot_task_assignment
from utils import array_to_solution, process_model_output


def solve_optimal(instance_path: str) -> Tuple[ALBPInstance, ALBPSolver]:
    """使用Gurobi求解SALBP-1最优工位数，返回实例与求解器。"""
    instance = ALBPInstance(alb_file_path=instance_path)
    solver = ALBPSolver(instance)
    solver.solve(enumerate_all_solutions=False)
    if solver.optimal_obj is None:
        raise RuntimeError("Gurobi未返回最优目标值，无法建立基线。")
    return instance, solver


def sample_valid_solution(
    model: FlowMatchingModule,
    instance: ALBPInstance,
    num_steps: int,
    batch_size: int,
    max_batches: int,
) -> Tuple[Dict, Dict, Dict]:
    """循环采样模型输出，直到得到可行解或超出最大批次数。

    返回值：
        solution_dict: {'x','y'} 格式
        station_tasks: {station: [tasks]}
        stats: {
            'total_samples', 'valid_samples'
        }
    """
    total = 0
    valid = 0

    for _ in range(max_batches):
        samples = model.generate(num_samples=batch_size, num_steps=num_steps)
        for sample in samples:
            total += 1
            fixed = process_model_output(sample)
            solution = array_to_solution(fixed)
            is_valid, _ = instance.check_solution(solution)
            if not is_valid:
                continue
            valid += 1
            station_tasks = instance.get_station_tasks(solution)
            stats = {
                "total_samples": total,
                "valid_samples": valid,
                "success_rate": valid / total,
            }
            return solution, station_tasks, stats

    raise RuntimeError(
        f"在 {max_batches * batch_size} 个样本中未找到可行解，请增大批次数或检查模型。"
    )


def compute_station_loads(
    station_tasks: Dict[int, list],
    task_time: Dict[int, int],
) -> Dict[int, int]:
    """计算每个工位的总作业时间。"""
    station_loads = {}
    for station, tasks in station_tasks.items():
        station_loads[station] = sum(task_time[i] for i in tasks)
    return station_loads


def main():
    parser = argparse.ArgumentParser(description="FM模型甘特图案例研究")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/flow_matching-epoch=8202-val_loss=0.0733.ckpt",
        help="FM模型checkpoint路径",
    )
    parser.add_argument(
        "--instance",
        type=str,
        default="dataset/SALBP_benchmark/small data set_n=20/instance_n=20_1.alb",
        help="SALBP实例文件路径",
    )
    parser.add_argument(
        "--num-steps",
        type=int,
        default=300,
        help="ODE求解步数（影响生成质量与耗时）",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="每次生成的解数量",
    )
    parser.add_argument(
        "--max-batches",
        type=int,
        default=128,
        help="最多尝试的批次数",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="experiments/artifacts",
        help="图像及指标输出目录",
    )
    parser.add_argument(
        "--figure-prefix",
        type=str,
        default="fm_case_study",
        help="输出文件名前缀",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1) 求解最优基线
    instance, solver = solve_optimal(args.instance)
    optimal_stations = solver.optimal_obj
    optimal_solution = solver.get_solution(0)

    # 2) 加载FM模型并生成可行解
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FlowMatchingModule.load_from_checkpoint(args.checkpoint)
    model = model.to(device)

    fm_solution, station_tasks, sampling_stats = sample_valid_solution(
        model=model,
        instance=instance,
        num_steps=args.num_steps,
        batch_size=args.batch_size,
        max_batches=args.max_batches,
    )

    station_loads = compute_station_loads(station_tasks, instance.task_time)
    fm_station_count = sum(fm_solution["y"].values())
    quality_gap = fm_station_count - optimal_stations

    # 3) 绘制甘特图
    fig, _ = plot_task_assignment(
        station_tasks_dict=station_tasks,
        cycle_time=instance.cycle_time,
        task_time=instance.task_time,
    )
    figure_name = f"{args.figure_prefix}_{Path(args.instance).stem}.png"
    figure_path = output_dir / figure_name
    fig.savefig(figure_path, dpi=300)
    plt.close(fig)

    # 4) 保存指标
    metrics = {
        "instance": args.instance,
        "checkpoint": args.checkpoint,
        "cycle_time": instance.cycle_time,
        "num_tasks": instance.num_tasks,
        "optimal_stations": int(optimal_stations),
        "fm_stations": int(fm_station_count),
        "quality_gap": int(quality_gap),
        "is_optimal": quality_gap == 0,
        "station_loads": station_loads,
        "sampling_stats": sampling_stats,
        "figure_path": str(figure_path),
        "baseline_solution": optimal_solution,
    }
    metrics_path = output_dir / f"{args.figure_prefix}_{Path(args.instance).stem}.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print("=== 案例研究完成 ===")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

