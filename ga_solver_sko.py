#!/usr/bin/env python3
"""
使用 scikit-opt 库实现的遗传算法求解器
用于ALBP问题求解
"""

import time
from typing import Dict, Tuple, Optional

import numpy as np
from sko.GA import GA

from albp import ALBPInstance


class GASkoptSolver:
    """使用 scikit-opt 库求解ALBP问题"""

    def __init__(
        self,
        instance: ALBPInstance,
        population_size: int = 100,
        max_generations: int = 200,
        mutation_rate: float = 0.1,
        seed: Optional[int] = None,
    ):
        """
        参数:
        - instance: ALBPInstance对象
        - population_size: 种群大小
        - max_generations: 最大代数
        - mutation_rate: 变异概率
        - seed: 随机种子
        """
        self.instance = instance
        self.population_size = population_size
        self.max_generations = max_generations
        self.mutation_rate = mutation_rate
        
        if seed is not None:
            np.random.seed(seed)
        
        self.num_tasks = instance.num_tasks
        self.max_stations = instance.max_stations
        self.best_solution = None
        self.best_fitness = float("inf")

    def _repair(self, encoding: np.ndarray) -> np.ndarray:
        """修复违反约束的解"""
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
        
        if not is_valid:
            return float("inf")
        
        station_count = sum(solution["y"].values())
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
        
        # 创建GA实例
        ga = GA(
            func=self._fitness_function,
            n_dim=self.num_tasks,
            size_pop=self.population_size,
            max_iter=self.max_generations,
            prob_mut=self.mutation_rate,
            lb=[0] * self.num_tasks,
            ub=[self.max_stations - 1] * self.num_tasks,
            precision=1
        )
        
        # 运行遗传算法
        best_encoding, best_fitness_array = ga.run()
        
        solving_time = time.time() - start_time
        
        # 处理返回值（可能是数组）
        if isinstance(best_fitness_array, np.ndarray):
            best_fitness = float(best_fitness_array[0])
        else:
            best_fitness = float(best_fitness_array)
        
        # 解码最优解
        best_encoding = np.round(best_encoding).astype(int)
        repaired = self._repair(best_encoding)
        self.best_solution = self._decode(repaired)
        self.best_fitness = best_fitness
        
        return self.best_solution, self.best_fitness, solving_time

