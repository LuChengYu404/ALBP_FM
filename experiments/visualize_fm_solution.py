#!/usr/bin/env python3
"""
使用FM模型生成满足最优工位数的解并进行可视化。
"""

import argparse
import sys
import time
from pathlib import Path
from typing import Optional, Tuple

import matplotlib.pyplot as plt

from albp import ALBPInstance
from plot import plot_task_assignment
from utils import array_to_solution, process_model_output

from experiments.scalability_experiment import (
    get_checkpoint_for_size,
    get_config_for_size,
    get_instance_path,
    get_optimal_solution,
    load_fm_model,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="可视化FM模型生成的最优解")
    parser.add_argument("--n", type=int, required=True, help="任务规模 N")
    parser.add_argument("--instance", type=int, required=True, help="实例索引")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="FM模型checkpoint路径（默认自动匹配）",
    )
    parser.add_argument("--num_steps", type=int, default=200, help="ODE求解步数")
    parser.add_argument("--batch_size", type=int, default=64, help="一次采样的解数量")
    parser.add_argument(
        "--max_batches", type=int, default=256, help="最多尝试的采样批次数"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="可视化结果输出路径（默认 experiments/artifacts）",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="同时弹出窗口显示图像（默认只保存文件）",
    )
    return parser.parse_args()


def sample_optimal_solution(
    model,
    instance: ALBPInstance,
    optimal_stations: int,
    num_steps: int,
    batch_size: int,
    max_batches: int,
) -> Tuple[dict, float]:
    """
    不断采样FM解，直到找到满足最优工位数的可行解。
    """
    best_solution: Optional[dict] = None
    best_station_count = float("inf")
    start_time = time.time()

    for batch_idx in range(max_batches):
        samples = model.generate(num_samples=batch_size, num_steps=num_steps)
        for sample in samples:
            fixed = process_model_output(sample)
            solution = array_to_solution(fixed)
            is_valid, _ = instance.check_solution(solution)
            if not is_valid:
                continue

            station_count = sum(solution["y"].values())
            if station_count < best_station_count:
                best_solution = solution
                best_station_count = station_count

            if station_count == optimal_stations:
                duration_ms = (time.time() - start_time) * 1000
                return solution, duration_ms

    if best_solution is None:
        raise RuntimeError("在采样范围内未找到任何可行解")

    raise RuntimeError(
        f"未找到最优解（最佳 {best_station_count} 站，期望 {optimal_stations} 站）"
    )


def main():
    args = parse_args()

    config = get_config_for_size(args.n)
    if not config:
        sys.exit(f"未找到 N={args.n} 的配置，无法匹配FM模型结构")

    checkpoint_path = args.checkpoint
    if checkpoint_path is None:
        checkpoint_path = get_checkpoint_for_size(
            args.n,
            checkpoint_dir="checkpoints",
            model_prefix=config.get("model_prefix"),
        )
    if checkpoint_path is None:
        sys.exit("未找到可用的checkpoint，请使用 --checkpoint 指定")

    instance_path = get_instance_path(args.n, args.instance)
    if instance_path is None:
        sys.exit("找不到对应的实例文件，请检查N和instance索引")

    instance, optimal_stations = get_optimal_solution(instance_path, args.n, args.instance)

    model = load_fm_model(
        checkpoint_path,
        num_tasks=config["num_tasks"],
        num_stations=config["num_stations"],
        hidden_dim=config.get("hidden_dim", 256),
    )
    if model is None:
        sys.exit("FM模型加载失败或维度不匹配")

    print(
        f"开始采样: N={args.n}, 实例={args.instance}, "
        f"目标最优工位={optimal_stations}, checkpoint={Path(checkpoint_path).name}"
    )
    solution, inference_time_ms = sample_optimal_solution(
        model=model,
        instance=instance,
        optimal_stations=optimal_stations,
        num_steps=args.num_steps,
        batch_size=args.batch_size,
        max_batches=args.max_batches,
    )
    print(f"已找到满足最优工位数的解，用时 {inference_time_ms:.1f} ms")

    station_tasks = instance.get_station_tasks(solution)
    fig, _ = plot_task_assignment(
        station_tasks,
        cycle_time=instance.cycle_time,
        task_time=instance.task_time,
    )

    output_path = (
        Path(args.output)
        if args.output
        else Path("experiments/artifacts")
        / f"fm_optimal_n{args.n}_idx{args.instance}.png"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"可视化已保存至 {output_path}")

    if args.show:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    main()

