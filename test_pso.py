#!/usr/bin/env python3
"""
测试 PSO 求解器
"""

from albp import ALBPInstance
from pso_solver_sko import PSOSkoptSolver


def test_pso():
    # 使用本地实例文件
    alb_file = "dataset/SALBP_benchmark/small data set_n=20/instance_n=20_1.alb"
    
    print(f"加载实例文件: {alb_file}")
    instance = ALBPInstance(alb_file_path=alb_file)
    
    print("测试实例:")
    print(f"任务数: {instance.num_tasks}")
    print(f"节拍时间: {instance.cycle_time}")
    print(f"最大工位数: {instance.max_stations}")
    print(f"优先级约束数量: {len(instance.precedences)}")
    print()
    
    # 创建求解器
    solver = PSOSkoptSolver(instance, population_size=50, max_iterations=100, seed=42)
    
    # 求解
    print("开始求解...")
    solution, fitness, solving_time = solver.solve()
    
    print(f"求解完成!")
    print(f"最优工位数: {fitness}")
    print(f"求解时间: {solving_time:.2f} 秒")
    print(f"解: {solution}")
    
    # 验证解的有效性
    is_valid, errors = instance.check_solution(solution)
    print(f"\n解是否有效: {is_valid}")
    if not is_valid:
        print(f"错误: {errors}")


if __name__ == "__main__":
    test_pso()

