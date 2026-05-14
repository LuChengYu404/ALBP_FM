#!/usr/bin/env python3
"""
使用 scikit-opt 库实现的粒子群优化算法求解器
用于ALBP问题求解
"""

import time
from typing import Dict, Tuple, Optional

import numpy as np
from sko.PSO import PSO

from albp import ALBPInstance


class PSOSkoptSolver:
    """使用 scikit-opt 库的粒子群优化算法求解ALBP问题"""

    def __init__(
        self,
        instance: ALBPInstance,
        population_size: int = 100,
        max_iterations: int = 200,
        seed: Optional[int] = None,
    ):
        """
        参数:
        - instance: ALBPInstance对象
        - population_size: 粒子群大小
        - max_iterations: 最大迭代次数
        - seed: 随机种子
        """
        self.instance = instance
        self.population_size = population_size
        self.max_iterations = max_iterations
        
        if seed is not None:
            np.random.seed(seed)
        
        self.num_tasks = instance.num_tasks
        self.max_stations = instance.max_stations
        self.best_solution = None
        self.best_fitness = float("inf")

    def _repair(self, encoding: np.ndarray) -> np.ndarray:
        """修复违反约束的解"""
        # 确保 encoding 是一维数组
        encoding = np.atleast_1d(encoding).flatten()
        
        # 如果长度不对，返回一个有效的默认解
        if len(encoding) != self.num_tasks:
            encoding = np.zeros(self.num_tasks)
        
        repaired = np.round(encoding).astype(int)
        repaired = np.clip(repaired, 0, self.max_stations - 1)
        
        # 修复优先级约束
        for (i, j) in self.instance.precedences:
            task_i_idx = i - 1
            task_j_idx = j - 1
            station_i = repaired[task_i_idx]
            station_j = repaired[task_j_idx]
            
            if station_i > station_j:
                repaired[task_j_idx] = station_i
        
        return repaired

    def _decode(self, encoding: np.ndarray) -> Dict:
        """将数组解码为解字典"""
        solution = {"x": {}, "y": {}}
        used_stations = set()
        
        for i, station_idx in enumerate(encoding):
            task = i + 1
            station = int(station_idx) + 1
            solution["x"][(task, station)] = 1
            used_stations.add(station)
        
        for k in range(1, self.max_stations + 1):
            solution["y"][k] = 1 if k in used_stations else 0
        
        return solution

    def _fitness_function(self, encoding: np.ndarray) -> float:
        """适应度函数（最小化工位数）"""
        repaired = self._repair(encoding)
        solution = self._decode(repaired)
        is_valid, errors = self.instance.check_solution(solution)
        
        station_count = sum(solution["y"].values())
        
        if not is_valid:
            # 计算违反约束的程度作为惩罚
            penalty = 0
            
            # 检查节拍时间约束
            for k in self.instance.stations:
                station_time = sum(
                    self.instance.task_time[i] * solution["x"].get((i, k), 0)
                    for i in self.instance.tasks
                )
                if station_time > self.instance.cycle_time:
                    penalty += (station_time - self.instance.cycle_time) / self.instance.cycle_time
            
            return float(station_count + penalty * 10)
        
        return float(station_count)

    def solve(self, time_limit: Optional[float] = None) -> Tuple[Dict, float, float]:
        """
        求解ALBP问题
        
        返回:
        - best_solution: 最佳解
        - best_fitness: 最佳适应度（工位数）
        - solving_time: 求解时间（秒）
        """
        start_time = time.time()
        
        # 创建PSO实例
        pso = PSO(
            func=self._fitness_function,
            n_dim=self.num_tasks,
            pop=self.population_size,
            max_iter=self.max_iterations,
            lb=[0] * self.num_tasks,
            ub=[self.max_stations - 1] * self.num_tasks
        )
        
        # 运行粒子群优化算法
        pso.run()
        
        solving_time = time.time() - start_time
        
        # 从PSO对象获取最优解
        best_encoding = pso.gbest_x  # 全局最优位置
        best_fitness = float(pso.gbest_y)  # 全局最优适应度
        
        # 解码最优解
        best_encoding = np.round(best_encoding).astype(int)
        repaired = self._repair(best_encoding)
        self.best_solution = self._decode(repaired)
        self.best_fitness = best_fitness
        
        return self.best_solution, self.best_fitness, solving_time

