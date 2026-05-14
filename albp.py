import gurobipy as gp
from gurobipy import GRB
from reading_functions import parse_alb
from collections import defaultdict, deque


class ALBPInstance:
    """ALBP问题实例 - 纯数据结构
    
    封装了ALBP问题的所有数据，包括：
    - 任务数、节拍时间、任务时间
    - 优先关系
    - 工位数量
    """
    
    def __init__(self, alb_file_path=None, instance_data=None):
        """初始化ALBP实例
        
        参数:
        - alb_file_path: .alb文件路径
        - instance_data: 字典格式的实例数据
        """
        if alb_file_path:
            instance_data = parse_alb(alb_file_path)
        
        if not instance_data:
            raise ValueError("必须提供alb_file_path或instance_data")
        
        # 基本数据
        self.num_tasks = instance_data["num_tasks"]
        self.cycle_time = instance_data["cycle_time"]
        task_times_dict = instance_data["task_times"]
        precedence_relations = instance_data["precedence_relations"]
        
        # 任务时间字典
        self.task_time = {int(k): v for k, v in task_times_dict.items()}
        self.tasks = list(range(1, self.num_tasks + 1))
        
        # 优先关系
        self.precedences = [(int(p[0]), int(p[1])) for p in precedence_relations]
        self._successors = self._build_successor_graph()
        self._topo_rank = self._compute_topological_rank()
        
        # 计算最大工位数
        total_work_time = sum(self.task_time.values())
        self.max_stations = (total_work_time + self.cycle_time - 1) // self.cycle_time
        self.stations = list(range(1, self.max_stations + 1))
    
    def check_solution(self, solution):
        """验证解是否满足所有约束
        
        参数:
        - solution: 字典，包含 'x' 和 'y' 键
        
        返回:
        - (is_valid, errors): 是否有效及错误列表
        """
        errors = []
        
        # 约束1: 每个任务必须分配到恰好一个工位
        for i in self.tasks:
            assigned = sum(solution['x'].get((i, k), 0) for k in self.stations)
            if assigned != 1:
                errors.append(f"任务 {i} 被分配了 {assigned} 次（应为1次）")
        
        # 约束2: 每个工位的总时间不能超过节拍时间
        for k in self.stations:
            if solution['y'].get(k, 0) == 1:
                total_time = sum(self.task_time[i] * solution['x'].get((i, k), 0) for i in self.tasks)
                if total_time > self.cycle_time:
                    errors.append(f"工位 {k} 总时间 {total_time} 超过节拍时间 {self.cycle_time}")
        
        # 约束3: 优先序关系
        for (i, j) in self.precedences:
            station_i = sum(k * solution['x'].get((i, k), 0) for k in self.stations)
            station_j = sum(k * solution['x'].get((j, k), 0) for k in self.stations)
            if station_i > station_j:
                errors.append(f"优先序违反: 任务 {i} (工位 {station_i}) 必须在任务 {j} (工位 {station_j}) 之前")
        
        # 约束4: 工位使用顺序
        # for idx in range(len(self.stations) - 1):
        #     if solution['y'].get(self.stations[idx + 1], 0) > solution['y'].get(self.stations[idx], 0):
        #         errors.append(f"工位顺序违反: 工位 {self.stations[idx + 1]} 被使用但工位 {self.stations[idx]} 未使用")
        
        return len(errors) == 0, errors
    
    def get_station_tasks(self, solution):
        """从解中提取各工位的任务分配
        
        参数:
        - solution: 包含'x'键的解字典
        
        返回:
        - {工位: [任务列表]} 字典
        """
        station_tasks = {}
        for k in self.stations:
            tasks_in_station = []
            for i in self.tasks:
                if solution['x'].get((i, k), 0) > 0.5:
                    tasks_in_station.append(i)
            if tasks_in_station and self._topo_rank:
                tasks_in_station.sort(key=lambda t: self._topo_rank.get(t, 0))
            if tasks_in_station:
                station_tasks[k] = tasks_in_station
        return station_tasks

    def _build_successor_graph(self):
        successors = defaultdict(list)
        for i, j in self.precedences:
            successors[i].append(j)
        return successors

    def _compute_topological_rank(self):
        indegree = {task: 0 for task in self.tasks}
        for _, j in self.precedences:
            indegree[j] += 1

        queue = deque(sorted([task for task, deg in indegree.items() if deg == 0]))
        order = []
        while queue:
            node = queue.popleft()
            order.append(node)
            for succ in self._successors.get(node, []):
                indegree[succ] -= 1
                if indegree[succ] == 0:
                    queue.append(succ)

        if len(order) != len(self.tasks):
            return {}

        return {task: idx for idx, task in enumerate(order)}
    
    def print_summary(self):
        """打印问题摘要"""
        print(f"任务数量: {self.num_tasks}")
        print(f"周期时间: {self.cycle_time}")
        print(f"最大工位数: {self.max_stations}")
        print(f"优先关系数: {len(self.precedences)}")


class SolutionCollector:
    """解收集器类，用于收集所有最优解"""
    def __init__(self, x, y, tasks, stations, task_time, progress_handler=None):
        self.x = x
        self.y = y
        self.tasks = tasks
        self.stations = stations
        self.task_time = task_time
        self.solutions = []
        self.solution_count = 0
        self.progress_handler = progress_handler
    
    def __call__(self, model, where):
        if where == GRB.Callback.MIPSOL:
            solution = {}
            solution['x'] = {}
            solution['y'] = {}
            
            for i in self.tasks:
                for k in self.stations:
                    val = model.cbGetSolution(self.x[i, k])
                    solution['x'][(i, k)] = 1 if val > 0.5 else 0
            
            for k in self.stations:
                val = model.cbGetSolution(self.y[k])
                solution['y'][k] = 1 if val > 0.5 else 0
            
            self.solutions.append(solution)
            self.solution_count += 1
            
            if self.progress_handler:
                try:
                    self.progress_handler(self.solution_count)
                except Exception:
                    pass


class ALBPSolver:
    """ALBP求解器 - 使用Gurobi求解ALBP问题"""
    
    def __init__(self, instance):
        """初始化求解器
        
        参数:
        - instance: ALBPInstance对象
        """
        self.instance = instance
        self.model = None
        self.x = None
        self.y = None
        self.collector = None
        self.optimal_obj = None
        self.solutions = []
        self._max_solutions = 0
    
    def build_model(self):
        """构建Gurobi优化模型"""
        self.model = gp.Model("SALBP-1")
        
        # 创建变量
        self.x = self.model.addVars(self.instance.tasks, self.instance.stations, 
                                     vtype=GRB.BINARY, name="x")
        self.y = self.model.addVars(self.instance.stations, vtype=GRB.BINARY, name="y")
        
        # 目标函数：最小化工位数
        self.model.setObjective(
            gp.quicksum(self.y[k] for k in self.instance.stations), 
            GRB.MINIMIZE
        )
        
        # 约束1：每个任务必须分配到一个工位
        self.model.addConstrs(
            (gp.quicksum(self.x[i, k] for k in self.instance.stations) == 1 
             for i in self.instance.tasks), 
            name="Assignment"
        )
        
        # 约束2：每个工位的总时间不超过节拍时间
        self.model.addConstrs(
            (gp.quicksum(self.instance.task_time[i] * self.x[i, k] for i in self.instance.tasks) 
             <= self.instance.cycle_time * self.y[k] 
             for k in self.instance.stations), 
            name="CycleTime"
        )
        
        # 约束3：优先序关系
        for (i, j) in self.instance.precedences:
            self.model.addConstr(
                gp.quicksum(k * self.x[i, k] for k in self.instance.stations) <= 
                gp.quicksum(k * self.x[j, k] for k in self.instance.stations), 
                name=f"Precedence_{i}_{j}"
            )
        
        # 约束4：工位使用顺序
        for idx in range(len(self.instance.stations) - 1):
            self.model.addConstr(
                self.y[self.instance.stations[idx]] >= self.y[self.instance.stations[idx + 1]], 
                name=f"Station_Order_{self.instance.stations[idx]}"
            )
    
    def solve(self, enumerate_all_solutions=True, max_solutions=10000):
        """求解模型
        
        参数:
        - enumerate_all_solutions: 是否枚举所有最优解
        - max_solutions: 最大解数量
        
        返回:
        - solutions列表或False
        """
        if self.model is None:
            self.build_model()
        
        # 第一次求解：找到最优值
        self.model.optimize()
        
        if self.model.status == GRB.OPTIMAL:
            self.optimal_obj = int(self.model.objVal)
            
            if enumerate_all_solutions:
                # 使用第一次求得的最优解作为 MIP Start，加速后续枚举
                # vars_start, vals_start = [], []
                # for (i, k), var in self.x.items():
                #     vars_start.append(var)
                #     vals_start.append(int(round(var.X)))
                # for k, var in self.y.items():
                #     vars_start.append(var)
                #     vals_start.append(int(round(var.X)))
                # self.model.addMIPStart(vars_start, vals_start, name="OptimalStart")
                
                # 固定目标值，枚举所有解
                self.model.addConstr(
                    gp.quicksum(self.y[k] for k in self.instance.stations) == self.optimal_obj, 
                    name="FixObjective"
                )
                
                # 设置参数以枚举所有解
                self.model.setParam(GRB.Param.PoolSearchMode, 2)
                self.model.setParam(GRB.Param.PoolSolutions, max_solutions)
                self.model.setParam(GRB.Param.SolutionLimit, max_solutions)
                self._max_solutions = max_solutions
                
                # 创建解收集器
                self.collector = SolutionCollector(
                    self.x, self.y, self.instance.tasks, 
                    self.instance.stations, self.instance.task_time,
                    progress_handler=self._on_new_solution
                )
                
                # 重新求解并收集所有解
                self.model.optimize(self.collector)
                self.solutions = self.collector.solutions
            
            return self.solutions
        else:
            return False
    
    def _on_new_solution(self, count):
        """回调：实时输出当前已找到的解数量"""
        if self._max_solutions:
            print(f"已找到 {count}/{self._max_solutions} 个最优解", flush=True)
        else:
            print(f"已找到 {count} 个最优解", flush=True)
    
    def get_solution_count(self):
        """获取解的数量"""
        if self.model is None:
            return 0
        return self.model.SolCount if hasattr(self.model, 'SolCount') else len(self.solutions)
    
    def get_solution(self, solution_index=0):
        """获取指定索引的解
        
        参数:
        - solution_index: 解的索引（从0开始）
        
        返回:
        - {工位编号: [任务列表]} 字典
        """
        if self.model is None or self.model.status != GRB.OPTIMAL:
            return None
        
        solution_count = self.get_solution_count()
        if solution_index >= solution_count:
            return None
        
        # 设置要获取的解编号
        self.model.setParam(GRB.Param.SolutionNumber, solution_index)
        
        # 提取工位分配
        station_tasks = {}
        for k in self.instance.stations:
            tasks_in_station = []
            for i in self.instance.tasks:
                if self.x[i, k].Xn > 0.5:
                    tasks_in_station.append(i)
            if tasks_in_station:
                station_tasks[k] = tasks_in_station
        
        return station_tasks
    
    def print_summary(self):
        """打印求解摘要"""
        self.instance.print_summary()
        if self.optimal_obj is not None:
            print(f"最优目标值（最少工位数）: {self.optimal_obj}")
            print(f"找到 {self.get_solution_count()} 个最优解\n")
    
    def print_solutions(self, max_display=5):
        """打印解的详细信息
        
        参数:
        - max_display: 最多显示的解数量
        """
        if self.model is None or self.model.status != GRB.OPTIMAL:
            print("未找到最优解")
            return
        
        solution_count = self.get_solution_count()
        max_display = min(max_display, solution_count)
        
        for sol_idx in range(max_display):
            station_tasks = self.get_solution(sol_idx)
            if station_tasks:
                print(f"--- 解 {sol_idx + 1} ---")
                print("任务分配方案：")
                for k in sorted(station_tasks.keys()):
                    tasks = station_tasks[k]
                    total_time = sum(self.instance.task_time[i] for i in tasks)
                    print(f"工位 {k}: 任务 {tasks} | 总时间: {total_time} (节拍: {self.instance.cycle_time})")
                print()
        
        if solution_count > max_display:
            print(f"... 还有 {solution_count - max_display} 个解未显示")

