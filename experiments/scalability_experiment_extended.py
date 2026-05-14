#!/usr/bin/env python3
"""
可扩展性实验（扩展版）
对比FM、GA、GA-Sko和PSO-Sko四种方法在不同规模下的性能
"""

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

from FM import FlowMatchingModule
from albp import ALBPInstance, ALBPSolver
from ga_solver_sko import GASkoptSolver
from pso_solver_sko import PSOSkoptSolver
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
    checkpoint_path: str, num_tasks: int, num_stations: int, hidden_dim: int = 128
) -> Optional[FlowMatchingModule]:
    """加载FM模型，如果模型结构不匹配则返回None"""
    try:
        model = FlowMatchingModule.load_from_checkpoint(checkpoint_path)
        input_dim = num_tasks * num_stations
        expected_input_dim = model.model.net[0].in_features - 1

        if input_dim != expected_input_dim:
            print(
                f"警告: 模型输入维度不匹配 (期望: {expected_input_dim}, 实际: {input_dim})，跳过FM测试"
            )
            return None

        model.num_tasks = num_tasks
        model.num_stations = num_stations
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


def solve_ga_sko(
    instance: ALBPInstance,
    population_size: int = 100,
    max_generations: int = 200,
    mutation_rate: float = 0.1,
) -> Tuple[Dict, int, float]:
    """使用GA-Sko求解，返回解、工位数和求解时间（毫秒）"""
    solver = GASkoptSolver(
        instance,
        population_size=population_size,
        max_generations=max_generations,
        mutation_rate=mutation_rate,
    )
    solution, fitness, solving_time = solver.solve()
    solving_time_ms = solving_time * 1000
    
    if fitness == float("inf") or solution is None:
        station_count = instance.max_stations
    else:
        station_count = int(fitness)
    
    return solution, station_count, solving_time_ms


def solve_pso_sko(
    instance: ALBPInstance,
    population_size: int = 100,
    max_iterations: int = 200,
) -> Tuple[Dict, int, float]:
    """使用PSO-Sko求解，返回解、工位数和求解时间（毫秒）"""
    solver = PSOSkoptSolver(
        instance,
        population_size=population_size,
        max_iterations=max_iterations,
    )
    solution, fitness, solving_time = solver.solve()
    solving_time_ms = solving_time * 1000
    
    if fitness == float("inf") or solution is None:
        station_count = instance.max_stations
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
    
    solutions_file = get_solutions_file_path(n, idx)
    if solutions_file and Path(solutions_file).exists():
        try:
            data = np.load(solutions_file)['data']
            solution_array = data[0]
            stations_used = np.sum(np.sum(solution_array, axis=0) > 0)
            optimal_stations = int(stations_used)
            return instance, optimal_stations
        except Exception as e:
            print(f"警告: 从solutions文件读取最优解失败 ({e})，将使用Gurobi求解")
    
    solver = ALBPSolver(instance)
    solver.solve(enumerate_all_solutions=False)
    if solver.optimal_obj is None:
        raise RuntimeError(f"无法求解最优解: {instance_path}")
    return instance, solver.optimal_obj


def get_instance_path(n: int, idx: int) -> Optional[str]:
    """根据规模N和索引获取实例路径"""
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
    """根据规模N获取对应的checkpoint路径"""
    import glob

    prefix = model_prefix or f"fm_n{n}"
    pattern = f"{checkpoint_dir}/{prefix}-*.ckpt"

    checkpoints = glob.glob(pattern)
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
    population_size: int = 100,
    max_iterations: int = 200,
    mutation_rate: float = 0.1,
) -> Dict:
    """对特定规模N运行实验"""

    results = {
        "n": n,
        "fm_times": [],
        "fm_qualities": [],
        "ga_sko_times": [],
        "ga_sko_qualities": [],
        "pso_sko_times": [],
        "pso_sko_qualities": [],
        "optimal_qualities": [],
    }

    config = get_config_for_size(n)
    if not config:
        print(f"\n警告: 未能加载N={n}的配置，将仅运行启发式算法并跳过FM")

    # 为当前规模获取对应的checkpoint
    checkpoint_path = None
    if checkpoint_dir:
        checkpoint_path = get_checkpoint_for_size(
            n,
            checkpoint_dir,
            model_prefix=config.get("model_prefix") if config else None,
        )
        if checkpoint_path:
            print(f"\n[FM模型] 为N={n}找到checkpoint: {Path(checkpoint_path).name}")
        else:
            print(f"\n[FM模型] 为N={n}未找到checkpoint，将跳过FM测试")

    for idx in instance_indices:
        instance_path = get_instance_path(n, idx)
        if instance_path is None or not Path(instance_path).exists():
            print(f"跳过 N={n}, instance_{idx} (文件不存在)")
            continue

        print(f"\n处理 N={n}, instance_{idx}")

        instance, optimal_stations = get_optimal_solution(instance_path, n, idx)
        results["optimal_qualities"].append(int(optimal_stations))

        # FM模型求解
        if checkpoint_path and Path(checkpoint_path).exists() and config:
            try:
                model = load_fm_model(
                    checkpoint_path, 
                    config["num_tasks"], 
                    config["num_stations"],
                    hidden_dim=config.get("hidden_dim", 256)
                )
                if model is not None:
                    try:
                        fm_solution, fm_stations, fm_time = solve_fm(
                            model, instance, num_steps=num_steps
                        )
                        results["fm_times"].append(fm_time)
                        results["fm_qualities"].append(fm_stations)
                        print(f"  FM: {fm_stations}站, {fm_time:.2f}ms")
                    except Exception as e:
                        print(f"  FM: 生成失败 ({str(e)[:50]})，跳过")
                else:
                    print(f"  FM: 模型不兼容，跳过")
            except Exception as e:
                print(f"  FM: 加载失败 ({str(e)[:50]})，跳过")

        # GA-Sko求解
        try:
            ga_sko_solution, ga_sko_stations, ga_sko_time = solve_ga_sko(
                instance, population_size, max_iterations, mutation_rate
            )
            results["ga_sko_times"].append(ga_sko_time)
            results["ga_sko_qualities"].append(ga_sko_stations)
            print(f"  GA-Sko: {ga_sko_stations}站, {ga_sko_time:.2f}ms")
        except Exception as e:
            print(f"  GA-Sko: 求解失败 ({e})")

        # PSO-Sko求解
        try:
            pso_sko_solution, pso_sko_stations, pso_sko_time = solve_pso_sko(
                instance, population_size, max_iterations
            )
            results["pso_sko_times"].append(pso_sko_time)
            results["pso_sko_qualities"].append(pso_sko_stations)
            print(f"  PSO-Sko: {pso_sko_stations}站, {pso_sko_time:.2f}ms")
        except Exception as e:
            print(f"  PSO-Sko: 求解失败 ({e})")

        print(f"  最优: {optimal_stations}站")

    return results


def plot_results(all_results: List[Dict], output_path: Path):
    """绘制对比图（三种方法）"""
    ns = [r["n"] for r in all_results]
    
    # 求解时间数据
    fm_avg_times = [np.mean(r["fm_times"]) if r["fm_times"] else 0 for r in all_results]
    fm_std_times = [np.std(r["fm_times"]) if r["fm_times"] else 0 for r in all_results]
    ga_sko_avg_times = [np.mean(r["ga_sko_times"]) if r["ga_sko_times"] else 0 for r in all_results]
    ga_sko_std_times = [np.std(r["ga_sko_times"]) if r["ga_sko_times"] else 0 for r in all_results]
    pso_sko_avg_times = [np.mean(r["pso_sko_times"]) if r["pso_sko_times"] else 0 for r in all_results]
    pso_sko_std_times = [np.std(r["pso_sko_times"]) if r["pso_sko_times"] else 0 for r in all_results]

    # 解质量数据
    fm_avg_qualities = [np.mean(r["fm_qualities"]) if r["fm_qualities"] else 0 for r in all_results]
    fm_std_qualities = [np.std(r["fm_qualities"]) if r["fm_qualities"] else 0 for r in all_results]
    ga_sko_avg_qualities = [np.mean(r["ga_sko_qualities"]) if r["ga_sko_qualities"] else 0 for r in all_results]
    ga_sko_std_qualities = [np.std(r["ga_sko_qualities"]) if r["ga_sko_qualities"] else 0 for r in all_results]
    pso_sko_avg_qualities = [np.mean(r["pso_sko_qualities"]) if r["pso_sko_qualities"] else 0 for r in all_results]
    pso_sko_std_qualities = [np.std(r["pso_sko_qualities"]) if r["pso_sko_qualities"] else 0 for r in all_results]

    x = np.arange(len(ns))
    width = 0.25

    # 绘制求解时间图
    fig1, ax1 = plt.subplots(1, 1, figsize=(6, 5))
    ax1.bar(x - width, fm_avg_times, width, yerr=fm_std_times, 
            label="FM", color="#2E86AB", alpha=0.8)
    ax1.bar(x, ga_sko_avg_times, width, yerr=ga_sko_std_times, 
            label="GA", color="#F18F01", alpha=0.8)
    ax1.bar(x + width, pso_sko_avg_times, width, yerr=pso_sko_std_times, 
            label="PSO", color="#C73E1D", alpha=0.8)
    
    ax1.set_xlabel("Number of Tasks $N$", fontsize=12)
    ax1.set_ylabel("Solving Time (ms)", fontsize=12)
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"$N={n}$" for n in ns])
    ax1.legend()
    ax1.grid(alpha=0.3, axis="y")
    plt.tight_layout()
    time_path = output_path.parent / f"{output_path.stem}_time{output_path.suffix}"
    plt.savefig(time_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"\n[结果] 求解时间图已保存至 {time_path}")

    # 绘制解质量图
    fig2, ax2 = plt.subplots(1, 1, figsize=(6, 5))
    ax2.bar(x - width, fm_avg_qualities, width, yerr=fm_std_qualities, 
            label="FM", color="#2E86AB", alpha=0.8)
    ax2.bar(x, ga_sko_avg_qualities, width, yerr=ga_sko_std_qualities, 
            label="GA", color="#A23B72", alpha=0.8)
    ax2.bar(x + width, pso_sko_avg_qualities, width, yerr=pso_sko_std_qualities, 
            label="PSO", color="#C73E1D", alpha=0.8)
    
    ax2.set_xlabel("Number of Tasks $N$", fontsize=12)
    ax2.set_ylabel("Number of Stations", fontsize=12)
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"$N={n}$" for n in ns])
    ax2.legend()
    ax2.grid(alpha=0.3, axis="y")
    plt.tight_layout()
    quality_path = output_path.parent / f"{output_path.stem}_quality{output_path.suffix}"
    plt.savefig(quality_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[结果] 解质量图已保存至 {quality_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="可扩展性实验（扩展版：FM + GA-Sko + PSO-Sko）")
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
        default=5,
        help="FM模型ODE求解步数",
    )
    parser.add_argument(
        "--population-size",
        type=int,
        default=100,
        help="种群/粒子群大小",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=200,
        help="最大迭代/代数",
    )
    parser.add_argument(
        "--mutation-rate",
        type=float,
        default=0.1,
        help="GA变异率",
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
    return parser.parse_args()


def main():
    args = parse_args()
    pl.seed_everything(args.seed, workers=True)
    np.random.seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_results = []

    for n in args.ns:
        offset = 10
        instance_indices = list(range(1+offset, args.instances_per_size + 1 + offset))
        results = run_experiment_for_size(
            n=n,
            instance_indices=instance_indices,
            checkpoint_dir=args.checkpoint_dir,
            output_dir=output_dir,
            num_steps=args.num_steps,
            population_size=args.population_size,
            max_iterations=args.max_iterations,
            mutation_rate=args.mutation_rate,
        )
        all_results.append(results)

    # 绘制结果图
    plot_results(all_results, output_dir / "scalability_extended_results.png")

    # 保存JSON结果
    summary = {
        "ns": [r["n"] for r in all_results],
        "fm_avg_times": [float(np.mean(r["fm_times"])) if r["fm_times"] else 0.0 for r in all_results],
        "fm_std_times": [float(np.std(r["fm_times"])) if r["fm_times"] else 0.0 for r in all_results],
        "fm_avg_qualities": [float(np.mean(r["fm_qualities"])) if r["fm_qualities"] else 0.0 for r in all_results],
        "fm_std_qualities": [float(np.std(r["fm_qualities"])) if r["fm_qualities"] else 0.0 for r in all_results],
        "ga_sko_avg_times": [float(np.mean(r["ga_sko_times"])) if r["ga_sko_times"] else 0.0 for r in all_results],
        "ga_sko_std_times": [float(np.std(r["ga_sko_times"])) if r["ga_sko_times"] else 0.0 for r in all_results],
        "ga_sko_avg_qualities": [float(np.mean(r["ga_sko_qualities"])) if r["ga_sko_qualities"] else 0.0 for r in all_results],
        "ga_sko_std_qualities": [float(np.std(r["ga_sko_qualities"])) if r["ga_sko_qualities"] else 0.0 for r in all_results],
        "pso_sko_avg_times": [float(np.mean(r["pso_sko_times"])) if r["pso_sko_times"] else 0.0 for r in all_results],
        "pso_sko_std_times": [float(np.std(r["pso_sko_times"])) if r["pso_sko_times"] else 0.0 for r in all_results],
        "pso_sko_avg_qualities": [float(np.mean(r["pso_sko_qualities"])) if r["pso_sko_qualities"] else 0.0 for r in all_results],
        "pso_sko_std_qualities": [float(np.std(r["pso_sko_qualities"])) if r["pso_sko_qualities"] else 0.0 for r in all_results],
        "optimal_avg_qualities": [float(np.mean(r["optimal_qualities"])) for r in all_results],
    }

    with open(output_dir / "scalability_extended_results.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n[完成] 实验完成，结果已保存")


if __name__ == "__main__":
    main()

