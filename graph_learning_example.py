"""
Graph Learning Example: label propagation on a toy two-community graph with SVG visualization.
图学习示例：在两个社群的玩具图上使用标签传播算法，并输出SVG可视化。
"""
import math
from typing import List, Optional

# ------------------------------
# Data Preparation 数据准备
# ------------------------------
# 构造一个包含两个社群的无向图（0-4 属于社群A，5-9 属于社群B）
# Build a small undirected graph with two communities (0-4 in community A, 5-9 in community B)
NUM_NODES = 10
COMMUNITY_A = list(range(5))
COMMUNITY_B = list(range(5, 10))

# 较稠密的社群内部连边 + 少量跨社群连边
# Dense intra-community connections + a few inter-community links
EDGES = [
    # 社群A内部 / Intra-community A
    (0, 1), (0, 2), (1, 2), (2, 3), (3, 4), (1, 4),
    # 社群B内部 / Intra-community B
    (5, 6), (5, 7), (6, 7), (7, 8), (8, 9), (6, 9),
    # 跨社群弱连接 / Weak inter-community ties
    (2, 5), (4, 7), (3, 8),
]

# 构建邻接列表
# Build adjacency list
adj_list: List[List[int]] = [[] for _ in range(NUM_NODES)]
for u, v in EDGES:
    adj_list[u].append(v)
    adj_list[v].append(u)

# 标签：0=社群A，1=社群B，None=未标注
# Labels: 0 = community A, 1 = community B, None = unlabeled
labels: List[Optional[int]] = [0, 0, None, None, None, 1, 1, None, None, None]

# ------------------------------
# Label Propagation 标签传播
# ------------------------------

NUM_CLASSES = 2

# 初始化分数矩阵，每个节点两个分数（属于类别0/1的置信度）
# Initialize score matrix: two scores per node (confidence for class 0/1)
scores = [[0.0, 0.0] for _ in range(NUM_NODES)]
for idx, lbl in enumerate(labels):
    if lbl is not None:
        scores[idx][lbl] = 1.0

# 迭代传播：未标注节点的分数是邻居平均值；标注节点保持一热编码
# Iterative propagation: unlabeled node scores = neighbor average; labeled nodes stay one-hot
for step in range(40):
    new_scores = [[0.0, 0.0] for _ in range(NUM_NODES)]
    for node in range(NUM_NODES):
        if labels[node] is not None:
            # 固定标注 / keep labeled nodes fixed
            one_hot = [0.0, 0.0]
            one_hot[labels[node]] = 1.0
            new_scores[node] = one_hot
            continue
        if not adj_list[node]:
            continue
        # 平均邻居分数 / average neighbor scores
        sum0 = sum(scores[n][0] for n in adj_list[node])
        sum1 = sum(scores[n][1] for n in adj_list[node])
        deg = len(adj_list[node])
        new_scores[node][0] = sum0 / deg
        new_scores[node][1] = sum1 / deg
    scores = new_scores

# 预测标签
# Predict labels
pred_labels = [0 if s[0] >= s[1] else 1 for s in scores]

# 计算整体准确率（仅对真实标签已知的节点和标签传播结果进行比较）
# Compute accuracy on all nodes, using ground-truth labels (two communities)
ground_truth = [0] * len(COMMUNITY_A) + [1] * len(COMMUNITY_B)
correct = sum(int(p == t) for p, t in zip(pred_labels, ground_truth))
accuracy = correct / NUM_NODES
print(f"Label propagation accuracy: {accuracy:.2f}")

# ------------------------------
# Visualization 可视化（纯SVG，无第三方库）
# ------------------------------

# 颜色映射：预测正确 -> 深色（蓝/橙），预测错误 -> 红色
# Color map: correct predictions -> dark blue/orange, incorrect -> red
color_map = []
for i in range(NUM_NODES):
    if pred_labels[i] == ground_truth[i]:
        color_map.append('#1f77b4' if pred_labels[i] == 0 else '#ff7f0e')
    else:
        color_map.append('#d62728')

# 手写SVG可视化，避免额外依赖
# Hand-written SVG visualization to avoid extra dependencies

def circle_layout(n, radius=200, center=(220, 220)):
    """
    在圆周上均匀放置节点，便于展示。
    Place nodes evenly on a circle for display.
    """
    cx, cy = center
    coords = {}
    for i in range(n):
        angle = 2 * math.pi * i / n
        coords[i] = (cx + radius * math.cos(angle), cy + radius * math.sin(angle))
    return coords


def save_svg(node_positions, node_colors, highlight_nodes, path):
    highlight_set = set(highlight_nodes)
    width = height = 440
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<style>text{font-family: Arial, sans-serif; font-size: 10px;}</style>',
    ]

    # 绘制边
    # Draw edges
    for u, v in EDGES:
        x1, y1 = node_positions[u]
        x2, y2 = node_positions[v]
        lines.append(
            f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#b0b0b0" stroke-width="1.2" opacity="0.65" />'
        )

    # 绘制节点
    # Draw nodes
    for node in range(NUM_NODES):
        x, y = node_positions[node]
        fill = node_colors[node]
        stroke = '#32cd32' if node in highlight_set else '#111111'
        stroke_width = 2.5 if node in highlight_set else 1.2
        lines.append(
            f'<circle cx="{x}" cy="{y}" r="12" fill="{fill}" stroke="{stroke}" stroke-width="{stroke_width}" />'
        )
        lines.append(f'<text x="{x + 14}" y="{y + 4}" fill="#333333">{node}</text>')

    # 标题
    # Titles
    lines.append('<text x="15" y="20" fill="#000000" font-size="12">'
                 'Label propagation on toy graph (blue/orange=correct, red=wrong; '
                 'lime outline=labeled seeds)'
                 '</text>')
    lines.append('<text x="15" y="36" fill="#000000" font-size="12">'
                 '标签传播示例：玩具图（蓝/橙=预测正确，红=预测错误；绿边框=已标注种子）'
                 '</text>')

    lines.append('</svg>')

    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))


positions = circle_layout(NUM_NODES)
save_svg(positions, color_map, [i for i, lbl in enumerate(labels) if lbl is not None], "graph_label_propagation.svg")
print("Visualization saved to graph_label_propagation.svg")

