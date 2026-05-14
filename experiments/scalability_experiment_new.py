#!/usr/bin/env python3

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import re

import numpy as np
import pytorch_lightning as pl
import torch
from omegaconf import OmegaConf

import matplotlib.pyplot as plt

from FM_new import FlowMatchingModule
from albp import ALBPInstance, ALBPSolver
from ga_solver import GASolver
from utils import array_to_solution, process_model_output


_CONFIG_CACHE: Dict[int, Dict] = {}


def get_config_for_size(n: int) -> Optional[Dict]:
    """根据规模N返回模型配置（优先从YAML中读取）"""
    if n in _CONFIG_CACHE:
        return _CONFIG_CACHE[n]

    config_path = Path("configs/scalability") / f"n{n}.yaml"
    if not config_path.exists():
        print(f"警告: 未找到N={n}的配置文件 {config_path}")
        return None

    try:
        conf = OmegaConf.load(config_path)
        data = OmegaConf.to_container(conf, resolve=True) or {}
    except Exception as exc:
        print(f"警告: 无法解析配置 {config_path}: {exc}")
        return None

    required_fields = ["num_tasks", "num_stations"]
    if not all(field in data for field in required_fields):
        print(f"警告: N={n} 配置缺少必要字段 {required_fields}")
        return None

    _CONFIG_CACHE[n] = data
    return data


def load_fm_model(
    checkpoint_path: str,
    num_tasks: int,
    num_stations: int,
    base_channels: int = 64,
    time_emb_dim: int = 128,
) -> Optional[FlowMatchingModule]:
    """加载FM模型（U-Net架构），如果模型结构不匹配则返回None"""
    try:
        model = FlowMatchingModule.load_from_checkpoint(checkpoint_path)
        
        # 检查模型尺寸是否匹配
        if model.num_tasks != num_tasks or model.num_stations != num_stations:
            print(
                f"警告: 模型尺寸不匹配 (期望: {num_tasks}x{num_stations}, "
                f"实际: {model.num_tasks}x{model.num_stations})，跳过FM测试"
            )
            return None

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(device)
        model.eval()
        return model
    except Exception as e:
        print(f"加载FM模型失败: {e}，跳过FM测试")
        return None


def solve_fm(
    model: FlowMatchingModule,
    instance: ALBPInstance,
    num_steps: int = 200,
    batch_size: int = 32,
    max_batches: int = 128,
) -> Tuple[Dict, int, float]:
    """使用FM模型求解，返回解、工位数和推理时间（毫秒）"""
    start_time = time.time()

    for batch_idx in range(max_batches):
        samples = model.generate(num_samples=batch_size, num_steps=num_steps)
        for sample in samples:
            fixed = process_model_output(sample)
            solution = array_to_solution(fixed)
            is_valid, _ = instance.check_solution(solution)

            if is_valid:
                inference_time = (time.time() - start_time) * 1000
                station_count = sum(solution["y"].values())
                return solution, station_count, inference_time

    inference_time = (time.time() - start_time) * 1000
    fixed = process_model_output(samples[0])
    solution = array_to_solution(fixed)
    station_count = sum(solution["y"].values())
    return solution, station_count, inference_time


def solve_ga(instance: ALBPInstance, time_limit: Optional[float] = None) -> Tuple[Dict, int, float]:
    """使用GA求解，返回解、工位数和求解时间（毫秒）"""
    solver = GASolver(
        instance,
        population_size=100,
        max_generations=200,
        mutation_rate=0.1,
        crossover_rate=0.8,
    )
    solution, fitness, solving_time = solver.solve(time_limit=time_limit)
    solving_time_ms = solving_time * 1000
    
    # 如果fitness是无穷大，计算实际工位数
    if fitness == float("inf") or solution is None:
        # 从解中计算工位数
        station_count = sum(solution.get("y", {}).values()) if solution else instance.max_stations
    else:
        station_count = int(fitness)
    
    return solution, station_count, solving_time_ms


def get_solutions_file_path(n: int, idx: int) -> Optional[str]:
    """根据规模N和索引获取solutions文件路径（优先使用配置）"""
    candidate = None

    config = get_config_for_size(n)
    if config:
        base_path = config.get("solutions_file")
        if base_path:
            if "{idx}" in base_path or "{n}" in base_path:
                candidate = base_path.format(idx=idx, n=n)
            else:
                candidate = re.sub(r"_(\d+)(\.\w+)$", fr"_{idx}\2", base_path)

    if candidate is None:
        size_to_dir = {20: "small", 50: "medium", 100: "large", 1000: "very_large"}
        dir_name = size_to_dir.get(n)
        if dir_name:
            candidate = f"dataset/solutions/{dir_name}/instance_n={n}_{idx}.npz"

    if candidate:
        path = Path(candidate)
        if path.exists():
            return str(path)
    return None


def get_optimal_solution(instance_path: str, n: int, idx: int) -> Tuple[ALBPInstance, int]:
    """从本地solutions文件读取最优解（最优工位数）"""
    instance = ALBPInstance(alb_file_path=instance_path)
    
    # 尝试从solutions文件读取最优解
    solutions_file = get_solutions_file_path(n, idx)
    if solutions_file and Path(solutions_file).exists():
        try:
            # 从solutions文件中读取数据
            data = np.load(solutions_file)['data']
            # 计算第一个解的工位数（所有解都是最优解，工位数相同）
            solution_array = data[0]
            # 计算使用的工位数：每列（工位）是否有任务
            stations_used = np.sum(np.sum(solution_array, axis=0) > 0)
            optimal_stations = int(stations_used)
            return instance, optimal_stations
        except Exception as e:
            print(f"警告: 从solutions文件读取最优解失败 ({e})，将使用Gurobi求解")
    
    # 如果无法从文件读取，则使用Gurobi求解（向后兼容）
    solver = ALBPSolver(instance)
    solver.solve(enumerate_all_solutions=False)
    if solver.optimal_obj is None:
        raise RuntimeError(f"无法求解最优解: {instance_path}")
    return instance, solver.optimal_obj


def get_instance_path(n: int, idx: int) -> Optional[str]:
    """根据规模N和索引获取实例路径（仅支持SALBP_benchmark中的20, 50, 100）"""
    # SALBP_benchmark中可用的规模对应的目录名
    size_to_dir = {
        20: "small data set_n=20",
        50: "medium data set_n=50",
        100: "large data set_n=100",
        1000: "very large data set_n=1000",
    }
    
    if n not in size_to_dir:
        return None
    
    dir_name = size_to_dir[n]
    path = f"dataset/SALBP_benchmark/{dir_name}/instance_n={n}_{idx}.alb"
    
    if Path(path).exists():
        return path
    return None


def get_checkpoint_for_size(
    n: int,
    checkpoint_dir: str = "checkpoints",
    model_prefix: Optional[str] = None,
) -> Optional[str]:
    """根据规模N获取对应的checkpoint路径（优先查找unet模型）"""
    import glob

    # 优先查找unet模型
    prefix = model_prefix or f"fm_n{n}"
    patterns = [
        f"{checkpoint_dir}/{prefix}-unet-*.ckpt",  # 新模型格式
        f"{checkpoint_dir}/{prefix}-*.ckpt",  # 旧模型格式（向后兼容）
    ]

    checkpoints = []
    for pattern in patterns:
        checkpoints.extend(glob.glob(pattern))
    
    if not checkpoints:
        return None

    best_checkpoint = None
    best_loss = float("inf")

    for ckpt in checkpoints:
        match = re.search(r"val_loss=([\d.]+)", ckpt)
        if match:
            loss_str = match.group(1).rstrip(".")
            loss = float(loss_str)
            if loss < best_loss:
                best_loss = loss
                best_checkpoint = ckpt

    return best_checkpoint or checkpoints[0]


def run_experiment_for_size(
    n: int,
    instance_indices: List[int],
    checkpoint_dir: Optional[str],
    output_dir: Path,
    num_steps: int = 200,
    ga_time_limit: Optional[float] = None,
    base_channels: int = 64,
    time_emb_dim: int = 128,
) -> Dict:
    """对特定规模N运行实验（使用U-Net架构的FM模型）"""

    results = {
        "n": n,
        "fm_times": [],
        "fm_qualities": [],
        "ga_times": [],
        "ga_qualities": [],
        "optimal_qualities": [],
    }

    config = get_config_for_size(n)
    if not config:
        print(f"\n警告: 未能加载N={n}的配置，将仅运行GA并跳过FM")

    # 为当前规模获取对应的checkpoint
    checkpoint_path = None
    if checkpoint_dir:
        checkpoint_path = get_checkpoint_for_size(
            n,
            checkpoint_dir,
            model_prefix=config.get("model_prefix") if config else None,
        )
        if checkpoint_path:
            print(f"\n[FM模型 (U-Net)] 为N={n}找到checkpoint: {Path(checkpoint_path).name}")
        else:
            print(f"\n[FM模型 (U-Net)] 为N={n}未找到checkpoint，将跳过FM测试")

    for idx in instance_indices:
        instance_path = get_instance_path(n, idx)
        if instance_path is None or not Path(instance_path).exists():
            print(f"跳过 N={n}, instance_{idx} (文件不存在)")
            continue

        print(f"\n处理 N={n}, instance_{idx}")

        instance, optimal_stations = get_optimal_solution(instance_path, n, idx)
        results["optimal_qualities"].append(int(optimal_stations))

        # 尝试加载FM模型（仅当checkpoint存在且维度匹配时）
        if checkpoint_path and Path(checkpoint_path).exists() and config:
            try:
                model = load_fm_model(
                    checkpoint_path,
                    config["num_tasks"],
                    config["num_stations"],
                    base_channels=base_channels,
                    time_emb_dim=time_emb_dim,
                )
                if model is not None:
                    try:
                        fm_solution, fm_stations, fm_time = solve_fm(
                            model, instance, num_steps=num_steps
                        )
                        results["fm_times"].append(fm_time)
                        results["fm_qualities"].append(fm_stations)
                        print(f"  FM (U-Net): {fm_stations}站, {fm_time:.2f}ms")
                    except Exception as e:
                        print(f"  FM (U-Net): 生成失败 ({str(e)[:50]})，跳过")
                else:
                    print(f"  FM (U-Net): 模型不兼容，跳过")
            except Exception as e:
                print(f"  FM (U-Net): 加载失败 ({str(e)[:50]})，跳过")

        ga_solution, ga_stations, ga_time = solve_ga(instance, time_limit=ga_time_limit)
        results["ga_times"].append(ga_time)
        results["ga_qualities"].append(ga_stations)
        print(f"  GA: {ga_stations}站, {ga_time:.2f}ms")
        print(f"  最优: {optimal_stations}站")

    return results


def plot_results(all_results: List[Dict], output_path: Path):
    """绘制柱状图"""
    ns = [r["n"] for r in all_results]
    fm_avg_times = [
        np.mean(r["fm_times"]) if r["fm_times"] else 0 for r in all_results
    ]
    fm_std_times = [
        np.std(r["fm_times"]) if r["fm_times"] else 0 for r in all_results
    ]
    ga_avg_times = [np.mean(r["ga_times"]) for r in all_results]
    ga_std_times = [np.std(r["ga_times"]) for r in all_results]

    fm_avg_qualities = [
        np.mean(r["fm_qualities"]) if r["fm_qualities"] else 0 for r in all_results
    ]
    fm_std_qualities = [
        np.std(r["fm_qualities"]) if r["fm_qualities"] else 0 for r in all_results
    ]
    ga_avg_qualities = [np.mean(r["ga_qualities"]) for r in all_results]
    ga_std_qualities = [np.std(r["ga_qualities"]) for r in all_results]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    x = np.arange(len(ns))
    width = 0.35

    ax1.bar(
        x - width / 2,
        fm_avg_times,
        width,
        yerr=fm_std_times,
        label="FM (U-Net)",
        color="#2E86AB",
        alpha=0.8,
    )
    ax1.bar(
        x + width / 2,
        ga_avg_times,
        width,
        yerr=ga_std_times,
        label="GA",
        color="#F18F01",
        alpha=0.8,
    )
    ax1.set_xlabel("Number of Tasks $N$", fontsize=12)
    ax1.set_ylabel("Solving Time (ms)", fontsize=12)
    ax1.set_title("Solving Time at Different Scales (U-Net)", fontsize=14, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"$N={n}$" for n in ns])
    ax1.legend()
    ax1.grid(alpha=0.3, axis="y")

    ax2.bar(
        x - width / 2,
        fm_avg_qualities,
        width,
        yerr=fm_std_qualities,
        label="FM (U-Net)",
        color="#2E86AB",
        alpha=0.8,
    )
    ax2.bar(
        x + width / 2,
        ga_avg_qualities,
        width,
        yerr=ga_std_qualities,
        label="GA",
        color="#F18F01",
        alpha=0.8,
    )
    ax2.set_xlabel("Number of Tasks $N$", fontsize=12)
    ax2.set_ylabel("Number of Stations", fontsize=12)
    ax2.set_title("Solution Quality at Different Scales (U-Net)", fontsize=14, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"$N={n}$" for n in ns])
    ax2.legend()
    ax2.grid(alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"\n[结果] 图像已保存至 {output_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="扩展性实验（U-Net架构）")
    parser.add_argument(
        "--ns",
        type=int,
        nargs="+",
        default=[20, 50, 100],
        help="任务数量列表（已支持SALBP_benchmark的20, 50, 100, 1000）",
    )
    parser.add_argument(
        "--instances-per-size",
        type=int,
        default=5,
        help="每个规模测试的实例数量",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default="scalability_ckpt",
        help="FM模型checkpoint目录（将自动为每个规模查找对应的模型）",
    )
    parser.add_argument(
        "--num-steps",
        type=int,
        default=10,
        help="FM模型ODE求解步数",
    )
    parser.add_argument(
        "--ga-time-limit",
        type=float,
        default=None,
        help="GA求解时间限制（秒）",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="experiments/artifacts",
        help="输出目录",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=100,
        help="随机种子",
    )
    parser.add_argument(
        "--base-channels",
        type=int,
        default=8,
        help="U-Net基础通道数",
    )
    parser.add_argument(
        "--time-emb-dim",
        type=int,
        default=64,
        help="时间嵌入维度",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    pl.seed_everything(args.seed, workers=True)
    np.random.seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_results = []

    for n in args.ns:
        instance_indices = list(range(1, args.instances_per_size + 1))
        results = run_experiment_for_size(
            n=n,
            instance_indices=instance_indices,
            checkpoint_dir=args.checkpoint_dir,
            output_dir=output_dir,
            num_steps=args.num_steps,
            ga_time_limit=args.ga_time_limit,
            base_channels=args.base_channels,
            time_emb_dim=args.time_emb_dim,
        )
        all_results.append(results)

    plot_results(all_results, output_dir / "scalability_results_unet.png")

    summary = {
        "ns": [r["n"] for r in all_results],
        "fm_avg_times": [
            float(np.mean(r["fm_times"])) if r["fm_times"] else 0.0
            for r in all_results
        ],
        "fm_std_times": [
            float(np.std(r["fm_times"])) if r["fm_times"] else 0.0 for r in all_results
        ],
        "fm_avg_qualities": [
            float(np.mean(r["fm_qualities"])) if r["fm_qualities"] else 0.0
            for r in all_results
        ],
        "fm_std_qualities": [
            float(np.std(r["fm_qualities"])) if r["fm_qualities"] else 0.0
            for r in all_results
        ],
        "ga_avg_times": [float(np.mean(r["ga_times"])) for r in all_results],
        "ga_std_times": [float(np.std(r["ga_times"])) for r in all_results],
        "ga_avg_qualities": [float(np.mean(r["ga_qualities"])) for r in all_results],
        "ga_std_qualities": [float(np.std(r["ga_qualities"])) for r in all_results],
        "optimal_avg_qualities": [
            float(np.mean(r["optimal_qualities"])) for r in all_results
        ],
    }

    with open(output_dir / "scalability_results_unet.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n[完成] 实验完成，结果已保存")


if __name__ == "__main__":
    main()

