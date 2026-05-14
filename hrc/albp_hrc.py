import gurobipy as gp
from gurobipy import GRB
import re


def parse_alb_hrc(alb_file_name):
    """解析HRC场景的.alb文件
    
    参数:
    - alb_file_name: .alb文件路径
    
    返回:
    - 包含问题数据的字典
    """
    parse_dict = {}
    with open(alb_file_name, 'r') as f:
        alb_file = f.read()
    
    # 获取任务数量
    num_tasks = re.search(r"<number of tasks>\n(\d+)", alb_file)
    parse_dict["num_tasks"] = int(num_tasks.group(1))
    
    # 获取工作站数量
    num_stations = re.search(r"<number of stations>\n(\d+)", alb_file)
    parse_dict["num_stations"] = int(num_stations.group(1))
    
    # 获取人类资源数量
    num_human = re.search(r"<number of human resources>\n(\d+)", alb_file)
    parse_dict["num_human"] = int(num_human.group(1))
    
    # 获取机器人资源数量
    num_robot = re.search(r"<number of robot resources>\n(\d+)", alb_file)
    parse_dict["num_robot"] = int(num_robot.group(1))
    
    # 解析任务时间（格式：任务ID 人类时间 机器人时间 联合任务时间）
    task_times_match = re.search(r"<task times>(.|\n)+?<", alb_file)
    task_times_lines = task_times_match.group(0).split("\n")[1:-2]
    
    task_times_human = {}
    task_times_robot = {}
    task_times_joint = {}
    
    for line in task_times_lines:
        parts = line.split()
        task_id = int(parts[0])
        
        # 人类时间
        th = None if parts[1] == 'nan' else float(parts[1])
        task_times_human[task_id] = th
        
        # 机器人时间
        tr = None if parts[2] == 'nan' else float(parts[2])
        task_times_robot[task_id] = tr
        
        # 联合任务时间
        tj = None if parts[3] == 'nan' else float(parts[3])
        task_times_joint[task_id] = tj
    
    parse_dict["task_times_human"] = task_times_human
    parse_dict["task_times_robot"] = task_times_robot
    parse_dict["task_times_joint"] = task_times_joint
    
    # 解析优先关系
    precedence_relations = re.search(r"<precedence relations>(.|\n)+", alb_file)
    if precedence_relations:
        precedence_lines = precedence_relations.group(0).split("\n")[1:]
        precedence_lines = [line.strip() for line in precedence_lines if line.strip()]
        precedence_relations = [tuple(map(int, line.split())) for line in precedence_lines]
    else:
        precedence_relations = []
    
    parse_dict["precedence_relations"] = precedence_relations
    
    return parse_dict


class HRCALBPInstance:
    """HRC-ALBP问题实例
    
    封装了HRC-ALBP问题的所有数据，包括：
    - 任务数、工作站数、人类和机器人资源数
    - 任务时间（人类、机器人、联合）
    - 优先关系
    """
    
    def __init__(self, alb_file_path=None, instance_data=None):
        """初始化HRC-ALBP实例
        
        参数:
        - alb_file_path: .alb文件路径
        - instance_data: 字典格式的实例数据
        """
        if alb_file_path:
            instance_data = parse_alb_hrc(alb_file_path)
        
        if not instance_data:
            raise ValueError("必须提供alb_file_path或instance_data")
        
        # 基本数据
        self.num_tasks = instance_data["num_tasks"]
        self.num_stations = instance_data["num_stations"]
        self.num_human = instance_data["num_human"]
        self.num_robot = instance_data["num_robot"]
        
        # 任务和工作站列表
        self.tasks = list(range(1, self.num_tasks + 1))
        self.stations = list(range(1, self.num_stations + 1))
        
        # 任务时间
        self.task_times_human = instance_data["task_times_human"]
        self.task_times_robot = instance_data["task_times_robot"]
        self.task_times_joint = instance_data["task_times_joint"]
        
        # 优先关系 (后继任务, 前驱任务)
        self.precedences = instance_data["precedence_relations"]
    
    def can_human_do(self, task):
        """判断人类是否能完成任务"""
        return self.task_times_human[task] is not None
    
    def can_robot_do(self, task):
        """判断机器人是否能完成任务"""
        return self.task_times_robot[task] is not None
    
    def can_joint_do(self, task):
        """判断是否可以联合完成任务"""
        return self.task_times_joint[task] is not None
    
    def print_summary(self):
        """打印问题摘要"""
        print(f"任务数量: {self.num_tasks}")
        print(f"工作站数量: {self.num_stations}")
        print(f"人类资源数: {self.num_human}")
        print(f"机器人资源数: {self.num_robot}")
        print(f"优先关系数: {len(self.precedences)}")


class HRCALBPSolver:
    """简化的HRC-ALBP求解器
    
    假设：每个工作站最多只有一个人类和一个机器人
    """
    
    def __init__(self, instance, cycle_time_limit=None):
        """初始化求解器
        
        参数:
        - instance: HRCALBPInstance对象
        - cycle_time_limit: 循环时间上限（如果为None，自动计算）
        """
        self.instance = instance
        
        # 计算循环时间上限
        if cycle_time_limit is None:
            max_times = []
            for i in self.instance.tasks:
                times = []
                if self.instance.can_human_do(i):
                    times.append(self.instance.task_times_human[i])
                if self.instance.can_robot_do(i):
                    times.append(self.instance.task_times_robot[i])
                if self.instance.can_joint_do(i):
                    times.append(self.instance.task_times_joint[i])
                if times:
                    max_times.append(max(times))
            self.cycle_time_limit = sum(max_times)
        else:
            self.cycle_time_limit = cycle_time_limit
        
        self.model = None
        self.x = None  # x[i,j]: 任务i由工作站j的人类完成
        self.y = None  # y[i,j]: 任务i由工作站j的机器人完成
        self.z = None  # z[i,j]: 任务i由工作站j的人类和机器人联合完成
        self.ct = None  # 循环时间
        self.solution = None
        self.all_solutions = []  # 存储所有解
    
    def build_model(self):
        """构建Gurobi优化模型"""
        self.model = gp.Model("HRC-ALBP")
        self.model.setParam('OutputFlag', 0)  # 关闭输出
        
        # 决策变量
        # x[i,j]: 任务i由工作站j的人类独立完成
        self.x = self.model.addVars(
            self.instance.tasks, self.instance.stations,
            vtype=GRB.BINARY, name="x"
        )
        
        # y[i,j]: 任务i由工作站j的机器人独立完成
        self.y = self.model.addVars(
            self.instance.tasks, self.instance.stations,
            vtype=GRB.BINARY, name="y"
        )
        
        # z[i,j]: 任务i由工作站j的人类和机器人联合完成
        self.z = self.model.addVars(
            self.instance.tasks, self.instance.stations,
            vtype=GRB.BINARY, name="z"
        )
        
        # ct: 循环时间
        self.ct = self.model.addVar(vtype=GRB.CONTINUOUS, name="ct")
        
        # 目标函数：最小化循环时间
        self.model.setObjective(self.ct, GRB.MINIMIZE)
        
        # 约束1：每个任务必须被分配且只能以一种方式完成
        for i in self.instance.tasks:
            self.model.addConstr(
                gp.quicksum(self.x[i, j] for j in self.instance.stations) +
                gp.quicksum(self.y[i, j] for j in self.instance.stations) +
                gp.quicksum(self.z[i, j] for j in self.instance.stations) == 1,
                name=f"Assignment_{i}"
            )
        
        # 约束2：任务只能被有能力的资源完成
        for i in self.instance.tasks:
            for j in self.instance.stations:
                # 人类不能完成的任务
                if not self.instance.can_human_do(i):
                    self.model.addConstr(self.x[i, j] == 0)
                
                # 机器人不能完成的任务
                if not self.instance.can_robot_do(i):
                    self.model.addConstr(self.y[i, j] == 0)
                
                # 不能联合完成的任务
                if not self.instance.can_joint_do(i):
                    self.model.addConstr(self.z[i, j] == 0)
        
        # 约束3：循环时间约束（每个工作站的时间不超过循环时间）
        for j in self.instance.stations:
            # 计算工作站j的总时间
            station_time = gp.LinExpr()
            
            for i in self.instance.tasks:
                # 人类独立完成的任务时间
                if self.instance.can_human_do(i):
                    station_time += self.instance.task_times_human[i] * self.x[i, j]
                
                # 机器人独立完成的任务时间
                if self.instance.can_robot_do(i):
                    station_time += self.instance.task_times_robot[i] * self.y[i, j]
                
                # 联合完成的任务时间
                if self.instance.can_joint_do(i):
                    station_time += self.instance.task_times_joint[i] * self.z[i, j]
            
            self.model.addConstr(station_time <= self.ct, name=f"CycleTime_{j}")
        
        # 约束4：优先关系约束
        for (succ, pred) in self.instance.precedences:
            # 前驱任务必须在后继任务之前或在同一工作站
            self.model.addConstr(
                gp.quicksum(j * (self.x[pred, j] + self.y[pred, j] + self.z[pred, j]) 
                           for j in self.instance.stations) <=
                gp.quicksum(j * (self.x[succ, j] + self.y[succ, j] + self.z[succ, j]) 
                           for j in self.instance.stations),
                name=f"Precedence_{pred}_{succ}"
            )
    
    def solve(self, time_limit=300, find_all_solutions=False, max_solutions=100):
        """求解模型
        
        参数:
        - time_limit: 时间限制（秒）
        - find_all_solutions: 是否查找所有最优解
        - max_solutions: 最多保存的解数量（仅在find_all_solutions=True时有效）
        
        返回:
        - True如果找到解，否则False
        """
        if self.model is None:
            self.build_model()
        
        self.model.setParam('TimeLimit', time_limit)
        
        # 如果需要查找所有解，配置解池参数
        if find_all_solutions:
            self.model.setParam('PoolSearchMode', 2)  # 寻找n个最优解
            self.model.setParam('PoolSolutions', max_solutions)  # 最多保存的解数量
            self.model.setParam('PoolGap', 0.0)  # 只保存最优解（gap=0）
        
        self.model.optimize()
        
        if self.model.status == GRB.OPTIMAL or self.model.status == GRB.TIME_LIMIT:
            if self.model.SolCount > 0:
                if find_all_solutions:
                    self.extract_all_solutions()
                else:
                    self.extract_solution()
                return True
        
        return False
    
    def extract_solution(self):
        """提取求解结果"""
        self.solution = {
            'cycle_time': self.ct.X,
            'stations': {}
        }
        
        for j in self.instance.stations:
            station_data = {
                'human_tasks': [],
                'robot_tasks': [],
                'joint_tasks': [],
                'total_time': 0
            }
            
            for i in self.instance.tasks:
                if self.x[i, j].X > 0.5:
                    station_data['human_tasks'].append(i)
                    station_data['total_time'] += self.instance.task_times_human[i]
                
                if self.y[i, j].X > 0.5:
                    station_data['robot_tasks'].append(i)
                    station_data['total_time'] += self.instance.task_times_robot[i]
                
                if self.z[i, j].X > 0.5:
                    station_data['joint_tasks'].append(i)
                    station_data['total_time'] += self.instance.task_times_joint[i]
            
            # 只保存有任务的工作站
            if station_data['human_tasks'] or station_data['robot_tasks'] or station_data['joint_tasks']:
                self.solution['stations'][j] = station_data
    
    def extract_all_solutions(self):
        """提取所有解"""
        self.all_solutions = []
        
        # 遍历解池中的所有解
        for sol_idx in range(self.model.SolCount):
            # 设置当前解
            self.model.setParam('SolutionNumber', sol_idx)
            
            solution = {
                'solution_id': sol_idx + 1,
                'cycle_time': self.model.PoolObjVal,
                'stations': {}
            }
            
            for j in self.instance.stations:
                station_data = {
                    'human_tasks': [],
                    'robot_tasks': [],
                    'joint_tasks': [],
                    'total_time': 0
                }
                
                for i in self.instance.tasks:
                    if self.x[i, j].Xn > 0.5:
                        station_data['human_tasks'].append(i)
                        station_data['total_time'] += self.instance.task_times_human[i]
                    
                    if self.y[i, j].Xn > 0.5:
                        station_data['robot_tasks'].append(i)
                        station_data['total_time'] += self.instance.task_times_robot[i]
                    
                    if self.z[i, j].Xn > 0.5:
                        station_data['joint_tasks'].append(i)
                        station_data['total_time'] += self.instance.task_times_joint[i]
                
                # 只保存有任务的工作站
                if station_data['human_tasks'] or station_data['robot_tasks'] or station_data['joint_tasks']:
                    solution['stations'][j] = station_data
            
            self.all_solutions.append(solution)
        
        # 也保存第一个解到self.solution以保持兼容性
        if self.all_solutions:
            self.solution = self.all_solutions[0]
    
    def print_solution(self):
        """打印解的详细信息"""
        if self.solution is None:
            print("未找到解")
            return
        
        print(f"\n循环时间: {self.solution['cycle_time']:.2f}")
        print(f"使用工作站数: {len(self.solution['stations'])}")
        print("\n任务分配方案：")
        
        for j in sorted(self.solution['stations'].keys()):
            station = self.solution['stations'][j]
            print(f"\n工作站 {j} (总时间: {station['total_time']:.2f}):")
            
            if station['human_tasks']:
                print(f"  人类独立完成: {station['human_tasks']}")
            
            if station['robot_tasks']:
                print(f"  机器人独立完成: {station['robot_tasks']}")
            
            if station['joint_tasks']:
                print(f"  联合完成: {station['joint_tasks']}")
    
    def print_all_solutions(self):
        """打印所有解的详细信息"""
        if not self.all_solutions:
            print("未找到多个解")
            return
        
        print(f"\n找到 {len(self.all_solutions)} 个最优解\n")
        print("=" * 60)
        
        for solution in self.all_solutions:
            print(f"\n解 {solution['solution_id']}:")
            print(f"循环时间: {solution['cycle_time']:.2f}")
            print(f"使用工作站数: {len(solution['stations'])}")
            print("\n任务分配方案：")
            
            for j in sorted(solution['stations'].keys()):
                station = solution['stations'][j]
                print(f"\n  工作站 {j} (总时间: {station['total_time']:.2f}):")
                
                if station['human_tasks']:
                    print(f"    人类独立完成: {station['human_tasks']}")
                
                if station['robot_tasks']:
                    print(f"    机器人独立完成: {station['robot_tasks']}")
                
                if station['joint_tasks']:
                    print(f"    联合完成: {station['joint_tasks']}")
            
            print("\n" + "-" * 60)
    
    def print_summary(self):
        """打印求解摘要"""
        self.instance.print_summary()
        if self.model and self.model.SolCount > 0:
            print(f"\n最优循环时间: {self.ct.X:.2f}")
            print(f"求解状态: {'最优解' if self.model.status == GRB.OPTIMAL else '可行解'}")
            if self.all_solutions:
                print(f"找到的最优解数量: {len(self.all_solutions)}")

