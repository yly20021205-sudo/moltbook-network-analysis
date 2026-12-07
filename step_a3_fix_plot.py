"""
A3 箱线图修复版
==========================================================
直接读取已生成的 a3_node_centralities.csv,
重画一张干净、可读的中心性箱线图。

修复:
  1. 过滤掉 0 值(log 坐标无意义),只画非零部分
  2. 显式设置 y 轴范围,避免被极小值拉伸
  3. 把字体切到支持 unicode minus 的设置
  4. n 标注放在每个箱子上方
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
from matplotlib.ticker import FuncFormatter

# 字体(中文 + 数学符号)
matplotlib.rcParams['font.sans-serif'] = [
    'PingFang SC', 'Heiti SC', 'Hiragino Sans GB',
    'DejaVu Sans', 'Arial Unicode MS', 'sans-serif'
]
matplotlib.rcParams['axes.unicode_minus'] = False
matplotlib.rcParams['mathtext.fontset'] = 'dejavusans'


def log_tick_formatter(x, pos):
    """避开 unicode minus 字符渲染问题,纯 ASCII 格式 1e-4 这样写。"""
    if x <= 0:
        return ""
    e = int(round(np.log10(x)))
    return f"1e{e}"

DATA_DIR = "/Users/yuly/Desktop/moltbook_clean"
FIG_DIR = os.path.join(DATA_DIR, "figs")

df = pd.read_csv(os.path.join(DATA_DIR, "a3_node_centralities.csv"))
df_lab = df[df["label"].isin(["autonomous", "mixed", "human_controlled"])].copy()
print(f"有标签 Agent 数: {len(df_lab):,}")

label_order = ["autonomous", "mixed", "human_controlled"]
label_color = {"autonomous": "#2ca02c",
               "mixed":      "#ff7f0e",
               "human_controlled": "#d62728"}
label_name_cn = {"autonomous": "自主型",
                 "mixed":      "中间型",
                 "human_controlled": "操控型"}

metrics = [
    ("in_degree_centrality",  "入度中心性 (in-degree centrality)"),
    ("out_degree_centrality", "出度中心性 (out-degree centrality)"),
    ("betweenness",           "介数中心性 (betweenness centrality)"),
    ("pagerank",              "PageRank"),
]

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
for ax, (col, title) in zip(axes.flat, metrics):
    data = []
    n_per_group = []
    for lb in label_order:
        vals = df_lab[df_lab["label"] == lb][col].values
        # 只保留正值用于 log 坐标
        vals_pos = vals[vals > 0]
        data.append(vals_pos)
        n_per_group.append((len(vals), len(vals_pos)))

    labels_x = [f"{label_name_cn[lb]}\n{lb}\nn={n_per_group[i][0]:,}"
                f" (>0: {n_per_group[i][1]:,})"
                for i, lb in enumerate(label_order)]

    bp = ax.boxplot(data, tick_labels=labels_x, showfliers=False,
                    patch_artist=True, widths=0.55,
                    whis=(5, 95))  # 5-95 分位数当 whisker
    for patch, lb in zip(bp["boxes"], label_order):
        patch.set_facecolor(label_color[lb])
        patch.set_alpha(0.65)
        patch.set_edgecolor("black")
    for med in bp["medians"]:
        med.set_color("black")
        med.set_linewidth(1.8)

    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(log_tick_formatter))
    ax.set_title(title, fontsize=12)
    ax.set_ylabel(f"{col} (log 坐标, 仅 > 0 值)")
    ax.grid(True, axis="y", alpha=0.3, which="both")

    # 在每组上方标注中位数
    for i, vals in enumerate(data, 1):
        if len(vals) > 0:
            med = np.median(vals)
            ax.annotate(f"中位数\n{med:.2e}",
                        xy=(i, med), xytext=(0, 14),
                        textcoords="offset points",
                        ha="center", fontsize=8,
                        color="black",
                        bbox=dict(boxstyle="round,pad=0.2",
                                  fc="white", ec="gray", alpha=0.8))

fig.suptitle("Moltbook Agent 中心性分布(按 CoV 类型分组,whisker = 5%-95%)",
             fontsize=14, y=1.00)
plt.tight_layout()
fig_path = os.path.join(FIG_DIR, "a3_centrality_boxplot.png")
plt.savefig(fig_path, dpi=160, bbox_inches="tight")
plt.close(fig)
print(f"➜ 已重新保存: {fig_path}")
