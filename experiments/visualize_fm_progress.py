#!/usr/bin/env python3
"""
可视化FM模型在n=20实例上的去噪过程：t=0噪声 -> t=0.5 -> t=1.0 -> process_model_output。
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
from pathlib import Path
from typing import Dict, Iterable, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch

from albp import ALBPInstance
from utils import array_to_solution, process_model_output
from experiments.scalability_experiment import (
    get_checkpoint_for_size,
    get_config_for_size,
    get_instance_path,
    get_optimal_solution,
    load_fm_model,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="绘制FM模型从噪声到最优解的过程（默认示例: n=20, instance=1）"
    )
    parser.add_argument("--n", type=int, default=20, help="任务规模N")
    parser.add_argument("--instance", type=int, default=1, help="实例编号")
    parser.add_argument("--checkpoint", type=str, default=None, help="指定FM checkpoint")
    parser.add_argument("--num_steps", type=int, default=200, help="ODE步数")
    parser.add_argument("--batch_size", type=int, default=32, help="每批采样数量")
    parser.add_argument("--max_batches", type=int, default=256, help="最多尝试批数")
    parser.add_argument(
        "--output",
        type=str,
        default="experiments/artifacts/fm_denoising_n{n}_idx{idx}.png",
        help="输出路径（可包含{n}和{idx}占位符）",
    )
    parser.add_argument("--show", action="store_true", help="是否同时展示图像")
    return parser.parse_args()


def format_output_path(template: str, n: int, idx: int) -> Path:
    path_str = template.format(n=n, idx=idx)
    path = Path(path_str)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _stations_used(solution: Dict) -> int:
    return sum(solution["y"].values())


def sample_trajectory_to_optimal(
    model,
    instance: ALBPInstance,
    optimal_stations: int,
    num_steps: int,
    batch_size: int,
    max_batches: int,
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    time_grid = torch.linspace(0.0, 1.0, num_steps + 1, device=model.device)
    best_record = None

    for batch_idx in range(max_batches):
        x0 = torch.rand(
            batch_size, model.num_tasks, model.num_stations, device=model.device
        )
        trajectories = model.solver.sample(
            x_init=x0,
            step_size=1.0 / num_steps,
            time_grid=time_grid,
            return_intermediates=True,
        )
        trajectories_np = trajectories.detach().cpu().numpy()

        for sample_idx in range(batch_size):
            state_seq = trajectories_np[:, sample_idx, :, :]
            final_state = state_seq[-1]
            fixed = process_model_output(final_state)
            solution = array_to_solution(fixed)
            is_valid, _ = instance.check_solution(solution)
            if not is_valid:
                continue

            stations = _stations_used(solution)
            record = (state_seq, fixed, solution, stations)

            if best_record is None or stations < best_record[-1]:
                best_record = record

            if stations == optimal_stations:
                return state_seq, fixed, solution

    if best_record is None:
        raise RuntimeError("在采样范围内未找到任何可行解，无法绘制轨迹")

    print(
        f"警告: 未找到最优解，仅找到 {best_record[-1]} 站的可行解，仍会绘制该轨迹"
    )
    return best_record[0], best_record[1], best_record[2]


def build_snapshots(
    state_seq: np.ndarray,
    processed: np.ndarray,
    num_steps: int,
) -> OrderedDict:
    snapshots = OrderedDict()
    snapshots["t=0 (噪声)"] = state_seq[0]
    half_idx = int(round(0.5 * num_steps))
    snapshots["t=0.5"] = state_seq[half_idx]
    snapshots["t=1.0 (连续)"] = state_seq[-1]
    snapshots["process_model_output"] = processed
    return snapshots


def plot_snapshots(
    snapshots: OrderedDict,
    output_path: Path,
    show: bool,
) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(12, 10), sharey=True)
    axes = axes.flatten()

    # 计算所有图的统一vmin和vmax
    all_values: Iterable[np.ndarray] = [arr for _, arr in snapshots.items()]
    # vmin = min(float(arr.min()) for arr in all_values)
    # vmax = max(float(arr.max()) for arr in all_values)
    vmin = 0.0
    vmax = 1.0

    im = None
    for ax, (title, matrix) in zip(axes, snapshots.items()):
        im = ax.imshow(matrix, aspect="equal", cmap="viridis", vmin=vmin, vmax=vmax)
        ax.set_title(title)
        ax.set_xlabel("Station")
        ax.set_xticks(range(matrix.shape[1]))
        ax.set_xticklabels([str(i + 1) for i in range(matrix.shape[1])], rotation=45)
        if ax in [axes[0]]:
            ax.set_ylabel("Task")
            ax.set_yticks(range(matrix.shape[0]))
            ax.set_yticklabels([str(i + 1) for i in range(matrix.shape[0])])
        else:
            ax.set_yticks([])

    # 添加统一的colorbar
    # fig.colorbar(im, ax=axes, fraction=0.046, pad=0.04)

    # fig.suptitle("FM去噪轨迹（噪声 -> 最优解）", fontsize=16, fontweight="bold")
    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"图像已保存至 {output_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)


def main():
    args = parse_args()

    config = get_config_for_size(args.n)
    if not config:
        raise SystemExit(f"未找到N={args.n}的配置，无法继续")

    checkpoint_path = (
        args.checkpoint
        if args.checkpoint
        else get_checkpoint_for_size(
            args.n, checkpoint_dir="checkpoints", model_prefix=config.get("model_prefix")
        )
    )
    if not checkpoint_path:
        raise SystemExit("未找到可用的checkpoint，请使用 --checkpoint 指定")

    instance_path = get_instance_path(args.n, args.instance)
    if not instance_path:
        raise SystemExit("找不到对应的实例文件，请检查N和instance")

    instance, optimal_stations = get_optimal_solution(
        instance_path, args.n, args.instance
    )
    model = load_fm_model(
        checkpoint_path,
        num_tasks=config["num_tasks"],
        num_stations=config["num_stations"],
        hidden_dim=config.get("hidden_dim", 256),
    )
    if model is None:
        raise SystemExit("FM模型加载失败或维度不兼容")

    print(
        f"开始采样轨迹: N={args.n}, 实例={args.instance}, "
        f"目标工位数={optimal_stations}, checkpoint={Path(checkpoint_path).name}"
    )
    state_seq, processed, solution = sample_trajectory_to_optimal(
        model=model,
        instance=instance,
        optimal_stations=optimal_stations,
        num_steps=args.num_steps,
        batch_size=args.batch_size,
        max_batches=args.max_batches,
    )
    print(
        f"已获得解: 工位数={_stations_used(solution)} "
        f"(最优={optimal_stations})，准备绘图"
    )

    snapshots = build_snapshots(state_seq, processed, args.num_steps)
    output_path = format_output_path(args.output, args.n, args.instance)
    plot_snapshots(snapshots, output_path, args.show)


if __name__ == "__main__":
    main()

