#!/usr/bin/env python3
"""
测试脚本：验证Flow Matching模型生成的解是否符合ALBP约束要求

该脚本会：
1. 加载训练好的模型
2. 生成多个解样本
3. 验证每个解是否满足所有约束条件
4. 统计成功率并输出详细报告
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple
import torch
import numpy as np

from FM_new import FlowMatchingModule
from albp import ALBPInstance
from utils import process_model_output, array_to_solution
from omegaconf import OmegaConf


def load_hyperparameters_from_checkpoint(checkpoint_path: str) -> Dict:
    """从checkpoint中读取超参数和训练信息"""
    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        result = {}
        
        if "hyper_parameters" in checkpoint:
            hparams = checkpoint["hyper_parameters"]
            result.update({
                "num_tasks": hparams.get("num_tasks"),
                "num_stations": hparams.get("num_stations"),
                "base_channels": hparams.get("base_channels"),
                "time_emb_dim": hparams.get("time_emb_dim"),
            })
        
        # 读取训练信息
        if "epoch" in checkpoint:
            result["epoch"] = checkpoint["epoch"]
        if "global_step" in checkpoint:
            result["global_step"] = checkpoint["global_step"]
        if "callbacks" in checkpoint:
            callbacks = checkpoint["callbacks"]
            if "ModelCheckpoint" in callbacks:
                mc = callbacks["ModelCheckpoint"]
                if "best_model_score" in mc:
                    result["best_val_loss"] = mc["best_model_score"]
                if "current_score" in mc:
                    result["current_val_loss"] = mc["current_score"]
        
        return result
    except Exception as e:
        print(f"警告: 无法从checkpoint读取信息: {e}")
    return {}


def load_model_from_checkpoint(
    checkpoint_path: str,
    num_tasks: int = None,
    num_stations: int = None,
    base_channels: int = None,
    time_emb_dim: int = None,
) -> Tuple[FlowMatchingModule, Dict]:
    """加载训练好的模型，自动从checkpoint读取超参数"""
    # 首先尝试从checkpoint读取超参数
    checkpoint_info = load_hyperparameters_from_checkpoint(checkpoint_path)
    
    # 使用checkpoint中的超参数，如果未提供的话
    num_tasks = num_tasks or checkpoint_info.get("num_tasks")
    num_stations = num_stations or checkpoint_info.get("num_stations")
    base_channels = base_channels or checkpoint_info.get("base_channels", 24)
    time_emb_dim = time_emb_dim or checkpoint_info.get("time_emb_dim", 64)
    
    # 显示训练信息
    if checkpoint_info:
        print(f"\nCheckpoint训练信息:")
        if "epoch" in checkpoint_info:
            print(f"  训练轮数: {checkpoint_info['epoch']}")
        if "best_val_loss" in checkpoint_info:
            print(f"  最佳验证损失: {checkpoint_info['best_val_loss']:.6f}")
        elif "current_val_loss" in checkpoint_info:
            print(f"  当前验证损失: {checkpoint_info['current_val_loss']:.6f}")
        if "global_step" in checkpoint_info:
            print(f"  全局步数: {checkpoint_info['global_step']}")
    
    if not num_tasks or not num_stations:
        raise ValueError(
            f"无法确定模型参数。请提供 --num-tasks 和 --num-stations，"
            f"或使用 --config 指定配置文件。"
        )
    
    try:
        model = FlowMatchingModule.load_from_checkpoint(
            checkpoint_path,
            num_tasks=num_tasks,
            num_stations=num_stations,
            base_channels=base_channels,
            time_emb_dim=time_emb_dim,
        )
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(device)
        model.eval()
        print(f"✓ 模型加载成功: {checkpoint_path}")
        print(f"  设备: {device}")
        
        # 返回模型和实际使用的超参数
        hparams = {
            "num_tasks": num_tasks,
            "num_stations": num_stations,
            "base_channels": base_channels,
            "time_emb_dim": time_emb_dim,
        }
        return model, hparams
    except Exception as e:
        print(f"✗ 模型加载失败: {e}")
        sys.exit(1)


def validate_solution(
    instance: ALBPInstance, solution: Dict
) -> Tuple[bool, List[str], Dict]:
    """验证解是否满足所有约束，返回详细统计信息"""
    is_valid, errors = instance.check_solution(solution)
    
    # 统计信息
    stats = {
        "num_stations_used": sum(solution["y"].values()),
        "task_assignment_errors": 0,
        "cycle_time_violations": 0,
        "precedence_violations": 0,
    }
    
    # 统计各类错误
    for error in errors:
        if "被分配了" in error:
            stats["task_assignment_errors"] += 1
        elif "超过节拍时间" in error:
            stats["cycle_time_violations"] += 1
        elif "优先序违反" in error:
            stats["precedence_violations"] += 1
    
    return is_valid, errors, stats


def test_model(
    model: FlowMatchingModule,
    instance: ALBPInstance,
    num_samples: int = 1000,
    num_steps: int = 200,
    batch_size: int = 32,
    verbose: bool = False,
) -> Dict:
    """测试模型生成解的质量"""
    print(f"\n开始生成 {num_samples} 个解样本...")
    print(f"  采样步数: {num_steps}")
    print(f"  批次大小: {batch_size}")
    
    all_stats = {
        "total_samples": 0,
        "valid_samples": 0,
        "invalid_samples": 0,
        "task_assignment_errors": 0,
        "cycle_time_violations": 0,
        "precedence_violations": 0,
        "station_counts": [],
        "error_details": [],
    }
    
    num_batches = (num_samples + batch_size - 1) // batch_size
    
    for batch_idx in range(num_batches):
        current_batch_size = min(batch_size, num_samples - all_stats["total_samples"])
        
        # 生成样本
        with torch.no_grad():
            outputs = model.generate(
                num_samples=current_batch_size, num_steps=num_steps
            )
        
        # 验证每个样本
        for i, output in enumerate(outputs):
            sample_idx = all_stats["total_samples"]
            all_stats["total_samples"] += 1
            
            # 处理模型输出
            fixed_output = process_model_output(output)
            
            # 如果模型生成的工位数大于实例的最大工位数，只使用前max_stations个工位
            if fixed_output.shape[1] > instance.max_stations:
                fixed_output = fixed_output[:, :instance.max_stations]
            
            solution = array_to_solution(fixed_output)
            
            # 验证解
            is_valid, errors, stats = validate_solution(instance, solution)
            
            if is_valid:
                all_stats["valid_samples"] += 1
                all_stats["station_counts"].append(stats["num_stations_used"])
                if verbose:
                    print(f"✓ 样本 {sample_idx}: 有效解 (工位数: {stats['num_stations_used']})")
            else:
                all_stats["invalid_samples"] += 1
                all_stats["task_assignment_errors"] += stats["task_assignment_errors"]
                all_stats["cycle_time_violations"] += stats["cycle_time_violations"]
                all_stats["precedence_violations"] += stats["precedence_violations"]
                
                if verbose and sample_idx < 10:  # 只显示前10个无效样本的详细信息
                    print(f"✗ 样本 {sample_idx}: 无效解")
                    for error in errors[:3]:  # 只显示前3个错误
                        print(f"    - {error}")
        
        # 显示进度
        if (batch_idx + 1) % 10 == 0 or batch_idx == num_batches - 1:
            success_rate = (
                all_stats["valid_samples"] / all_stats["total_samples"] * 100
                if all_stats["total_samples"] > 0
                else 0
            )
            print(
                f"  进度: {all_stats['total_samples']}/{num_samples} "
                f"(成功率: {success_rate:.2f}%)"
            )
    
    return all_stats


def print_summary(instance: ALBPInstance, stats: Dict):
    """打印测试结果摘要"""
    print("\n" + "=" * 60)
    print("测试结果摘要")
    print("=" * 60)
    
    print(f"\n总样本数: {stats['total_samples']}")
    print(f"有效解数: {stats['valid_samples']}")
    print(f"无效解数: {stats['invalid_samples']}")
    
    if stats["total_samples"] > 0:
        success_rate = stats["valid_samples"] / stats["total_samples"] * 100
        print(f"\n成功率: {success_rate:.2f}%")
    
    if stats["valid_samples"] > 0:
        station_counts = stats["station_counts"]
        print(f"\n有效解的工位数统计:")
        print(f"  平均工位数: {np.mean(station_counts):.2f}")
        print(f"  最小工位数: {min(station_counts)}")
        print(f"  最大工位数: {max(station_counts)}")
        print(f"  中位数: {np.median(station_counts):.2f}")
    
    if stats["invalid_samples"] > 0:
        print(f"\n无效解的错误统计:")
        print(f"  任务分配错误: {stats['task_assignment_errors']}")
        print(f"  节拍时间违反: {stats['cycle_time_violations']}")
        print(f"  优先序违反: {stats['precedence_violations']}")
        
        # 计算平均每个无效解的错误数
        avg_errors_per_invalid = (
            stats['task_assignment_errors'] + 
            stats['cycle_time_violations'] + 
            stats['precedence_violations']
        ) / stats['invalid_samples']
        print(f"\n  平均每个无效解的错误数: {avg_errors_per_invalid:.2f}")
        
        # 错误分布
        if stats['precedence_violations'] > 0:
            prec_rate = stats['precedence_violations'] / stats['invalid_samples']
            print(f"  优先序违反率: {prec_rate:.2f} 个/无效解")
        if stats['cycle_time_violations'] > 0:
            cycle_rate = stats['cycle_time_violations'] / stats['invalid_samples']
            print(f"  节拍时间违反率: {cycle_rate:.2f} 个/无效解")
        
    
    print("\n" + "=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="测试Flow Matching模型生成的解是否符合约束要求"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        # required=True,
        default="scalability_ckpt/last.ckpt",
        help="模型checkpoint路径",
    )
    parser.add_argument(
        "--instance",
        type=str,
        # required=True,
        default="dataset/SALBP_benchmark/small data set_n=20/instance_n=20_1.alb",
        help="ALBP实例文件路径 (.alb文件)",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=1000,
        help="要生成的样本数量 (默认: 1000)",
    )
    parser.add_argument(
        "--num-steps",
        type=int,
        default=10,
        help="采样步数 (默认: 200，建议: 500-1000 以提高解质量)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="批次大小 (默认: 32)",
    )
    parser.add_argument(
        "--num-tasks",
        type=int,
        help="任务数量 (如果不提供，将从配置文件或实例中推断)",
    )
    parser.add_argument(
        "--num-stations",
        type=int,
        help="工位数量 (如果不提供，将从配置文件或实例中推断)",
    )
    parser.add_argument(
        "--base-channels",
        type=int,
        default=8,
        help="U-Net基础通道数 (默认: 24)",
    )
    parser.add_argument(
        "--time-emb-dim",
        type=int,
        default=64,
        help="时间嵌入维度 (默认: 64)",
    )
    parser.add_argument(
        "--config",
        type=str,
        help="配置文件路径 (YAML格式，用于获取num_tasks和num_stations)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="显示详细输出",
    )
    
    args = parser.parse_args()
    
    # 加载实例
    print(f"加载ALBP实例: {args.instance}")
    try:
        instance = ALBPInstance(alb_file_path=args.instance)
        instance.print_summary()
    except Exception as e:
        print(f"✗ 实例加载失败: {e}")
        sys.exit(1)
    
    # 确定模型参数（优先级：命令行参数 > 配置文件 > checkpoint > 实例）
    num_tasks = args.num_tasks
    num_stations = args.num_stations
    base_channels = args.base_channels if args.base_channels != 24 else None
    time_emb_dim = args.time_emb_dim if args.time_emb_dim != 64 else None
    
    # 从配置文件读取
    if (not num_tasks or not num_stations) and args.config:
        config = OmegaConf.load(args.config)
        num_tasks = num_tasks or config.get("num_tasks")
        num_stations = num_stations or config.get("num_stations")
    
    # 加载模型（会自动从checkpoint读取超参数作为后备）
    print(f"\n加载模型并读取超参数...")
    model, model_hparams = load_model_from_checkpoint(
        args.checkpoint,
        num_tasks=num_tasks,
        num_stations=num_stations,
        base_channels=base_channels,
        time_emb_dim=time_emb_dim,
    )
    
    print(f"\n使用的模型参数:")
    print(f"  任务数: {model_hparams['num_tasks']}")
    print(f"  工位数: {model_hparams['num_stations']}")
    print(f"  基础通道数: {model_hparams['base_channels']}")
    print(f"  时间嵌入维度: {model_hparams['time_emb_dim']}")
     
    # 运行测试
    stats = test_model(
        model=model,
        instance=instance,
        num_samples=args.num_samples,
        num_steps=args.num_steps,
        batch_size=args.batch_size,
        verbose=args.verbose,
    )
    
    # 打印摘要
    print_summary(instance, stats)


if __name__ == "__main__":
    main()

