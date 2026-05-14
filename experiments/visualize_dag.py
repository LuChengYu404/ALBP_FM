#!/usr/bin/env python3
"""
绘制任务流程DAG图
参考图片样式：橙色节点表示 Cobots and Human，白色节点表示 Only Human
"""

import matplotlib.pyplot as plt
import networkx as nx
from pathlib import Path
import sys

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from reading_functions import parse_alb


def visualize_dag(alb_file_path, task_types=None, output_path=None, show=False):
    """
    绘制任务流程DAG图
    
    参数:
    - alb_file_path: .alb文件路径
    - task_types: 字典，格式为 {任务编号: 'cobots_human' 或 'only_human'}，如果为None则所有任务为白色
    - output_path: 输出图片路径
    - show: 是否显示图片
    """
    # 解析.alb文件
    data = parse_alb(alb_file_path)
    
    num_tasks = data["num_tasks"]
    precedence_relations = data["precedence_relations"]
    
    # 创建有向图
    G = nx.DiGraph()
    
    # 添加节点
    for task in range(1, num_tasks + 1):
        G.add_node(task)
    
    # 添加边（优先关系：前驱 -> 后继）
    for relation in precedence_relations:
        predecessor = int(relation[0])
        successor = int(relation[1])
        G.add_edge(predecessor, successor)
    
    # 设置图形大小
    plt.figure(figsize=(16, 12))
    
    # 使用层次布局
    pos = nx.spring_layout(G, k=2, iterations=50, seed=42)
    # 或者使用分层布局
    try:
        pos = nx.nx_agraph.graphviz_layout(G, prog='dot')
    except:
        # 如果没有graphviz，使用层次布局
        pos = nx.spring_layout(G, k=3, iterations=100, seed=42)
    
    # 确定节点颜色
    node_colors = []
    for task in range(1, num_tasks + 1):
        if task_types and task_types.get(task) == 'cobots_human':
            node_colors.append('#FF8C00')  # 橙色
        else:
            node_colors.append('white')  # 白色
    
    # 绘制边
    nx.draw_networkx_edges(
        G, pos,
        edge_color='gray',
        arrows=True,
        arrowsize=20,
        arrowstyle='->',
        width=1.5,
        alpha=0.6
    )
    
    # 绘制节点
    nx.draw_networkx_nodes(
        G, pos,
        node_color=node_colors,
        node_size=1500,
        edgecolors='black',
        linewidths=2
    )
    
    # 绘制标签
    nx.draw_networkx_labels(
        G, pos,
        font_size=10,
        font_weight='bold',
        font_color='black'
    )
    
    # 添加图例
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#FF8C00', edgecolor='black', label='Cobots and Human'),
        Patch(facecolor='white', edgecolor='black', label='Only Human')
    ]
    plt.legend(handles=legend_elements, loc='lower right', fontsize=12, framealpha=0.9)
    
    plt.title(f'任务流程图 (n={num_tasks}, instance 1)', fontsize=16, fontweight='bold', pad=20)
    plt.axis('off')
    plt.tight_layout()
    
    # 保存图片
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"图片已保存至: {output_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


if __name__ == "__main__":
    # 默认使用 n=20, instance 1
    alb_file = Path(__file__).parent.parent / "dataset" / "SALBP_benchmark" / "small data set_n=20" / "instance_n=20_1.alb"
    
    # 如果没有提供任务类型，所有任务默认为白色（Only Human）
    # 如果需要指定任务类型，可以这样设置：
    # task_types = {
    #     7: 'cobots_human',
    #     8: 'cobots_human',
    #     11: 'cobots_human',
    #     # ... 其他任务
    # }
    
    output_path = Path(__file__).parent / "artifacts" / "dag_n20_idx1.png"
    
    visualize_dag(
        alb_file_path=str(alb_file),
        task_types=None,  # 可以传入任务类型字典
        output_path=str(output_path),
        show=True
    )

