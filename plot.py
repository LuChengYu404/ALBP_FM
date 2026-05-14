import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import numpy as np

def plot_task_assignment(station_tasks_dict, cycle_time, task_time=None):
    """
    可视化任务分配方案
    
    参数:
    - station_tasks_dict: 字典，格式为 {工位编号: [任务列表]}
    - cycle_time: 节拍时间
    - task_time: 字典，格式为 {任务编号: 任务时间}，可选
    """
    stations = sorted(station_tasks_dict.keys())
    num_stations = len(stations)
    
    fig, ax = plt.subplots(figsize=(12, max(6, num_stations * 0.8)))
    
    # 基于任务时长构建颜色映射（viridis）
    cmap = cm.get_cmap('viridis')
    norm = None
    if task_time:
        all_tasks = [t for tasks in station_tasks_dict.values() for t in tasks]
        durations = [task_time.get(t, 1) for t in all_tasks] if all_tasks else [1]
        vmin = float(min(durations)) if durations else 0.0
        vmax = float(max(durations)) if durations else 1.0
        if vmin == vmax:
            vmax = vmin + 1.0
        norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
    else:
        # 若无时长信息，使用统一的标准化避免错误
        norm = mcolors.Normalize(vmin=0.0, vmax=1.0)
    y_pos = 0
    
    for station in stations:
        tasks = station_tasks_dict[station]
        if not tasks:
            continue
            
        # 计算总时间
        if task_time:
            total_time = sum(task_time.get(task, 0) for task in tasks)
        else:
            total_time = len(tasks)  # 如果没有提供时间，用任务数量
        
        # 绘制节拍时间线
        ax.barh(
            y_pos,
            cycle_time,
            height=0.6,
            color='lightgray',
            alpha=0.3,
            label='Cycle time limit' if y_pos == 0 else ''
        )
        
        # 绘制任务时间条
        x_start = 0
        for i, task in enumerate(tasks):
            task_duration = task_time.get(task, 1) if task_time else 1
            color = cmap(norm(task_duration))
            ax.barh(
                y_pos,
                task_duration,
                left=x_start,
                height=0.5,
                color=color,
                edgecolor='black',
                linewidth=1,
            )
            # 添加任务标签
            ax.text(x_start + task_duration/2, y_pos, f'T{task}', 
                   ha='center', va='center', fontsize=9, fontweight='bold')
            x_start += task_duration
        
        # 添加工位标签和总时间
        ax.text(-cycle_time*0.05, y_pos, f'Station {station}\n({total_time}/{cycle_time})', 
               ha='right', va='center', fontsize=10, fontweight='bold')
        
        y_pos += 1
    
    ax.set_xlim(-cycle_time*0.2, cycle_time*1.1)
    ax.set_ylim(-0.5, num_stations - 0.5)
    ax.set_xlabel('Time', fontsize=12)
    ax.set_ylabel('Station', fontsize=12)
    ax.set_title('Task Assignment Gantt', fontsize=14, fontweight='bold')
    ax.set_yticks([])
    ax.grid(axis='x', alpha=0.3, linestyle='--')
    
    # 添加图例和颜色条
    gray_patch = mpatches.Patch(color='lightgray', alpha=0.3, label='Cycle time limit')
    legend = ax.legend(handles=[gray_patch], loc='upper right')
    # 颜色条用于展示时长和颜色的映射
    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    # cbar = plt.colorbar(sm, ax=ax, pad=0.02)
    # cbar.set_label('Task time')
    
    plt.tight_layout()
    return fig, ax

def plot_from_solution(x, tasks, stations, task_time, cycle_time):
    """
    从Gurobi解中提取任务分配并可视化
    
    参数:
    - x: Gurobi变量字典 x[i, k]
    - tasks: 任务列表
    - stations: 工位列表
    - task_time: 任务时间字典
    - cycle_time: 节拍时间
    """
    station_tasks_dict = {}
    for k in stations:
        station_tasks = [i for i in tasks if x[i, k].Xn > 0.5]
        if station_tasks:
            station_tasks_dict[k] = station_tasks
    
    return plot_task_assignment(station_tasks_dict, cycle_time, task_time)

# 示例使用
if __name__ == '__main__':
    # 示例数据
    station_tasks = {
        1: [1, 2, 3],
        2: [4, 5, 6],
        3: [7, 8]
    }
    task_times = {1: 6, 2: 2, 3: 4, 4: 3, 5: 5, 6: 8, 7: 7, 8: 6}
    cycle_time = 10
    
    plot_task_assignment(station_tasks, cycle_time, task_times)
    plt.show()