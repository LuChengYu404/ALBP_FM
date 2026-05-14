#!/usr/bin/env python3
"""
验证FM生成的解是否满足前序约束
"""

import sys
from pathlib import Path

from albp import ALBPInstance
from experiments.scalability_experiment import (
    get_checkpoint_for_size,
    get_config_for_size,
    get_instance_path,
    get_optimal_solution,
    load_fm_model,
)
from utils import array_to_solution, process_model_output
import torch


def check_precedence_constraints(instance: ALBPInstance, solution: dict):
    """详细检查前序约束"""
    print("\n=== 前序约束检查 ===")
    violations = []
    
    for (i, j) in instance.precedences:
        # 获取任务i和任务j所在的工位
        station_i = sum(k * solution['x'].get((i, k), 0) for k in instance.stations)
        station_j = sum(k * solution['x'].get((j, k), 0) for k in instance.stations)
        
        if station_i > station_j:
            violations.append((i, j, station_i, station_j))
            print(f"❌ 违反: 任务 {i} (工位 {station_i}) 必须在任务 {j} (工位 {station_j}) 之前")
    
    if not violations:
        print("✅ 所有前序约束都满足")
    else:
        print(f"\n共发现 {len(violations)} 个前序约束违反")
    
    return violations


def main():
    n = 20
    idx = 2
    
    # 加载实例
    instance_path = get_instance_path(n, idx)
    if instance_path is None:
        sys.exit(f"找不到实例文件: N={n}, idx={idx}")
    
    instance, optimal_stations = get_optimal_solution(instance_path, n, idx)
    
    # 加载FM模型
    config = get_config_for_size(n)
    if not config:
        sys.exit(f"未找到 N={n} 的配置")
    
    checkpoint_path = get_checkpoint_for_size(
        n,
        checkpoint_dir="checkpoints",
        model_prefix=config.get("model_prefix"),
    )
    
    if checkpoint_path is None:
        sys.exit("未找到可用的checkpoint")
    
    model = load_fm_model(
        checkpoint_path,
        num_tasks=config["num_tasks"],
        num_stations=config["num_stations"],
        hidden_dim=config.get("hidden_dim", 256),
    )
    
    if model is None:
        sys.exit("FM模型加载失败")
    
    print(f"实例: N={n}, idx={idx}")
    print(f"最优工位数: {optimal_stations}")
    print(f"前序关系数: {len(instance.precedences)}")
    print(f"\n前序关系列表:")
    for i, j in instance.precedences:
        print(f"  任务 {i} -> 任务 {j}")
    
    # 生成解
    print(f"\n开始采样解...")
    max_batches = 256
    batch_size = 64
    num_steps = 200
    
    found = False
    for batch_idx in range(max_batches):
        samples = model.generate(num_samples=batch_size, num_steps=num_steps)
        for sample in samples:
            fixed = process_model_output(sample)
            solution = array_to_solution(fixed)
            is_valid, errors = instance.check_solution(solution)
            
            if is_valid:
                station_count = sum(solution["y"].values())
                if station_count == optimal_stations:
                    print(f"\n找到满足最优工位数的解 (工位数: {station_count})")
                    
                    # 显示任务分配
                    station_tasks = instance.get_station_tasks(solution)
                    print("\n=== 任务分配 ===")
                    for k in sorted(station_tasks.keys()):
                        tasks = station_tasks[k]
                        total_time = sum(instance.task_time[t] for t in tasks)
                        print(f"工位 {k}: 任务 {tasks} | 总时间: {total_time}/{instance.cycle_time}")
                    
                    # 检查前序约束
                    violations = check_precedence_constraints(instance, solution)
                    found = True
                    break
        
        if found:
            break
    
    if not found:
        print("\n未找到满足最优工位数的解")
        # 检查最后一个解
        print("\n检查最后一个生成的解...")
        fixed = process_model_output(samples[0])
        solution = array_to_solution(fixed)
        is_valid, errors = instance.check_solution(solution)
        print(f"解是否有效: {is_valid}")
        if not is_valid:
            print("错误信息:")
            for error in errors:
                print(f"  - {error}")
        
        station_tasks = instance.get_station_tasks(solution)
        print("\n=== 任务分配 ===")
        for k in sorted(station_tasks.keys()):
            tasks = station_tasks[k]
            total_time = sum(instance.task_time[t] for t in tasks)
            print(f"工位 {k}: 任务 {tasks} | 总时间: {total_time}/{instance.cycle_time}")
        
        violations = check_precedence_constraints(instance, solution)


if __name__ == "__main__":
    main()



