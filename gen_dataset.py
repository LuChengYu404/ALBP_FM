from albp import ALBPInstance, ALBPSolver
from utils import solutions_to_array
import numpy as np

if __name__ == '__main__':
    for i in range(525):
        # 文件路径
        alb_file_path = f'dataset/SALBP_benchmark/very large data set_n=1000/instance_n=1000_{i+1}.alb'
        # alb_file_path = f'dataset/SALBP_benchmark/large data set_n=100/instance_n=100_{i+1}.alb'
        # alb_file_path = f'dataset/SALBP_benchmark/medium data set_n=50/instance_n=50_{i+1}.alb'
        # alb_file_path = f'dataset/SALBP_benchmark/small data set_n=20/instance_n=20_{i+1}.alb'
        
        # 创建ALBP实例和求解器
        instance = ALBPInstance(alb_file_path=alb_file_path)
        solver = ALBPSolver(instance)
        
        # 求解
        solutions = solver.solve(enumerate_all_solutions=True)
        if not solutions:
            continue
        
        # 转换为数组并保存
        max_stations = 200
        array = solutions_to_array(solutions, instance.num_tasks, instance.max_stations, max_stations)
        np.save(f'dataset/solutions/very_large/instance_n=1000_{i+1}.npy', array)
        # np.savez(f'dataset/solutions/large/instance_n=100_{i+1}.npz', data=array)
        # np.savez(f'dataset/solutions/medium/instance_n=50_{i+1}.npz', data=array)
        # np.savez(f'dataset/solutions/small/instance_n=20_{i+1}.npz', data=array)