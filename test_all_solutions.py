"""演示如何获取所有最优解的示例脚本"""

from albp_hrc import HRCALBPInstance, HRCALBPSolver

# 读取问题实例
instance = HRCALBPInstance(alb_file_path="dataset/ALBP_HRC_benchmark/1.alb")

# 创建求解器
solver = HRCALBPSolver(instance)

print("开始求解...")
print("\n方法1：获取单个最优解")
print("=" * 60)

# 方法1：获取单个最优解（默认）
if solver.solve(time_limit=300, find_all_solutions=False):
    solver.print_solution()
else:
    print("未找到解")

# 重新创建求解器以获取所有解
print("\n\n方法2：获取所有最优解")
print("=" * 60)

solver2 = HRCALBPSolver(instance)
if solver2.solve(time_limit=3000, find_all_solutions=True, max_solutions=1000):
    solver2.print_all_solutions()
    print(f"\n总共找到 {len(solver2.all_solutions)} 个最优解")
else:
    print("未找到解")

