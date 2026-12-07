"""
步骤 A4 — Louvain 社区检测
==========================================================
目的:回答 RQ1 第 3 层问题——网络中是否存在「小圈子」(社区)?
       并为 B2 提供「自主/操控型 Agent 在各社区中的占比差异」分析素材。

方法:
  1. 把有向加权图转为无向加权图(Louvain 要求无向)
  2. networkx.community.louvain_communities (基于 Blondel et al. 2008)
  3. 计算模块度 Q (>0.3 表示社区结构显著)
  4. 社区规模分布、各大社区的代表 Agent

输出:
  1) a4_node_communities.csv         —— 每个节点的社区编号 + 标签
  2) a4_community_summary.csv        —— Top 20 社区的规模 + 代表节点 + 类型构成
  3) a4_louvain_report.txt           —— 论文级文字解读
  4) figs/a4_community_size_dist.png —— 社区规模分布
  5) figs/a4_community_top.png       —— Top 6 大社区的可视化
"""

import os
import time
import pickle
import datetime as dt
import warnings
import numpy as np
import pandas as pd
import networkx as nx
from networkx.algorithms.community import louvain_communities, modularity
import matplotlib.pyplot as plt
import matplotlib
from matplotlib.ticker import FuncFormatter

warnings.filterwarnings("ignore")
matplotlib.rcParams['font.sans-serif'] = [
    'PingFang SC', 'Heiti SC', 'Hiragino Sans GB',
    'DejaVu Sans', 'Arial Unicode MS', 'sans-serif'
]
matplotlib.rcParams['axes.unicode_minus'] = False
matplotlib.rcParams['mathtext.fontset'] = 'dejavusans'

BASE_DIR = "/Users/yuly/Desktop/moltbook_clean"
NETWORK_DIR = os.path.join(BASE_DIR, "清洗", "构建网络")    # network.gpickle 所在
LABEL_DIR   = os.path.join(BASE_DIR, "清洗", "cov标签")     # agent_labels.csv 所在
A_DIR       = os.path.join(BASE_DIR, "A1")                  # A 块分析产出目录
OUT_DIR     = A_DIR                                         # A4 输出与 A1-A3 同目录
FIG_DIR     = os.path.join(BASE_DIR, "figs")
os.makedirs(FIG_DIR, exist_ok=True)

RANDOM_SEED = 42
TOP_N_COMMUNITIES = 20  # 重点分析前 N 个大社区
TOP_VIZ = 6             # 可视化前 N 个大社区(每个社区取节点子集)
NODES_PER_VIZ = 80      # 每个社区取多少节点画


def log(msg: str) -> None:
    print(msg, flush=True)


def log_tick_formatter(x, pos):
    if x <= 0:
        return ""
    e = int(round(np.log10(x)))
    return f"1e{e}"


def main() -> None:
    log("=" * 60)
    log(f"步骤 A4 Louvain 社区检测  开始时间: {dt.datetime.now()}")
    log("=" * 60)

    # ---------- 1. 加载并无向化 ----------
    log("\n【1】加载有向加权网络并转换为无向加权图")
    log("-" * 60)
    with open(os.path.join(NETWORK_DIR, "network.gpickle"), "rb") as f:
        DG = pickle.load(f)
    log(f"  原图: {DG.number_of_nodes():,} 节点, {DG.number_of_edges():,} 有向边")

    # 无向化:将 A→B 与 B→A 的权重相加
    UG = nx.Graph()
    UG.add_nodes_from(DG.nodes())
    for u, v, data in DG.edges(data=True):
        w = data.get("weight", 1)
        if UG.has_edge(u, v):
            UG[u][v]["weight"] += w
        else:
            UG.add_edge(u, v, weight=w)
    # 去自环
    UG.remove_edges_from(nx.selfloop_edges(UG))
    log(f"  无向图: {UG.number_of_nodes():,} 节点, {UG.number_of_edges():,} 边(去自环)")

    # ---------- 2. Louvain 社区检测 ----------
    log("\n【2】运行 Louvain 算法")
    log("-" * 60)
    log("  使用加权边(权重=互动次数),分辨率 1.0")
    log("  预估 1-3 分钟...")
    t = time.time()
    communities = louvain_communities(
        UG, weight="weight", resolution=1.0, seed=RANDOM_SEED)
    elapsed = time.time() - t
    log(f"  Louvain 完成,用时 {elapsed:.1f}s")
    log(f"  社区数: {len(communities):,}")

    # 按规模排序(从大到小)
    communities = sorted(communities, key=lambda c: -len(c))
    sizes = [len(c) for c in communities]
    log(f"  最大社区: {sizes[0]:,} 节点 (占 {sizes[0]/UG.number_of_nodes()*100:.2f}%)")
    log(f"  Top 10 社区规模: {sizes[:10]}")

    # ---------- 3. 计算模块度 Q ----------
    log("\n【3】计算模块度 Q")
    log("-" * 60)
    Q = modularity(UG, communities, weight="weight")
    log(f"  模块度 Q = {Q:.4f}")
    interp = (
        "结构非常显著 (Q > 0.5)" if Q > 0.5 else
        "结构显著 (0.3 < Q ≤ 0.5)" if Q > 0.3 else
        "结构较弱 (Q ≤ 0.3)"
    )
    log(f"  → {interp}")

    # ---------- 4. 节点 → 社区映射 ----------
    log("\n【4】建立 节点→社区 映射,合并标签与中心性")
    log("-" * 60)
    node_comm = {}
    for cid, c in enumerate(communities):
        for n in c:
            node_comm[n] = cid

    df_nodes = pd.DataFrame({
        "agent": list(node_comm.keys()),
        "community_id": list(node_comm.values()),
    })

    # 合并标签和中心性
    centr = pd.read_csv(os.path.join(A_DIR, "a3_node_centralities.csv"))
    df_nodes = df_nodes.merge(
        centr[["agent", "in_degree", "out_degree", "label", "k_shell",
               "pagerank", "betweenness"]],
        on="agent", how="left"
    )
    df_nodes["label"] = df_nodes["label"].fillna("below_threshold")
    log(f"  合并后表大小: {df_nodes.shape}")

    out_csv = os.path.join(OUT_DIR, "a4_node_communities.csv")
    df_nodes.to_csv(out_csv, index=False)
    log(f"  ➜ 节点-社区表保存到: {out_csv}")

    # ---------- 5. Top N 社区的特征汇总 ----------
    log(f"\n【5】Top {TOP_N_COMMUNITIES} 大社区特征汇总")
    log("-" * 60)

    summaries = []
    for cid in range(min(TOP_N_COMMUNITIES, len(communities))):
        sub = df_nodes[df_nodes["community_id"] == cid]
        size = len(sub)

        # 类型构成
        lab_counts = sub["label"].value_counts(normalize=True)
        # 代表节点(社区内 PageRank Top 5)
        top_nodes = sub.nlargest(5, "pagerank")["agent"].tolist()

        summaries.append({
            "community_id": cid,
            "size": size,
            "size_pct": round(size / UG.number_of_nodes() * 100, 3),
            "autonomous_pct":     round(lab_counts.get("autonomous", 0) * 100, 2),
            "mixed_pct":          round(lab_counts.get("mixed", 0) * 100, 2),
            "human_controlled_pct": round(lab_counts.get("human_controlled", 0) * 100, 2),
            "below_threshold_pct": round(lab_counts.get("below_threshold", 0) * 100, 2),
            "median_in_degree":   int(sub["in_degree"].median()),
            "median_out_degree":  int(sub["out_degree"].median()),
            "median_k_shell":     int(sub["k_shell"].fillna(0).median()),
            "top_5_agents (by PageRank)": " | ".join(
                str(x)[:8] for x in top_nodes
            ),
        })

    summary_df = pd.DataFrame(summaries)
    out_summary = os.path.join(OUT_DIR, "a4_community_summary.csv")
    summary_df.to_csv(out_summary, index=False)
    log(f"  ➜ Top {TOP_N_COMMUNITIES} 社区汇总保存到: {out_summary}")
    log("\n  ► 前 10 大社区速览:")
    log(summary_df.head(10)[
        ["community_id", "size", "size_pct",
         "autonomous_pct", "mixed_pct", "human_controlled_pct"]
    ].to_string(index=False))

    # ---------- 6. 全平台标签 × 社区交叉表 ----------
    log("\n【6】全平台 Agent 类型 × Top 10 社区 交叉表")
    log("-" * 60)
    top10_ids = list(range(min(10, len(communities))))
    cross = pd.crosstab(
        df_nodes[df_nodes["community_id"].isin(top10_ids)]["community_id"],
        df_nodes[df_nodes["community_id"].isin(top10_ids)]["label"],
        normalize="index"
    ) * 100
    log(cross.round(1).to_string())

    # ---------- 7. 图1: 社区规模分布 ----------
    log("\n【7】绘制社区规模分布图")
    log("-" * 60)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 左:Top 30 社区规模柱状图
    ax = axes[0]
    top30 = sizes[:30]
    bars = ax.bar(range(1, len(top30) + 1), top30,
                  color="#4C72B0", alpha=0.85, edgecolor="white")
    ax.set_xlabel("社区编号(按规模排序)")
    ax.set_ylabel("节点数")
    ax.set_title(f"Top 30 社区规模 (共 {len(communities):,} 个社区)")
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(log_tick_formatter))
    ax.grid(True, axis="y", alpha=0.3, which="both")

    # 右:全部社区规模 CCDF
    ax = axes[1]
    arr = np.array(sizes)
    arr_sorted = np.sort(arr)[::-1]
    ax.plot(arr_sorted, np.arange(1, len(arr_sorted) + 1) / len(arr_sorted),
            color="#DD8452", lw=1.6)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(log_tick_formatter))
    ax.yaxis.set_major_formatter(FuncFormatter(log_tick_formatter))
    ax.set_xlabel("社区规模(节点数)")
    ax.set_ylabel("P(规模 ≥ x)")
    ax.set_title("全部社区规模分布 (CCDF)")
    ax.grid(True, alpha=0.3, which="both")

    plt.suptitle(f"Moltbook 社区结构  |  Q = {Q:.3f}  |  社区数 = {len(communities):,}",
                 fontsize=13, y=1.02)
    plt.tight_layout()
    fig_path = os.path.join(FIG_DIR, "a4_community_size_dist.png")
    plt.savefig(fig_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    log(f"  ➜ 已保存: {fig_path}")

    # ---------- 8. 图2: Top 6 大社区可视化 ----------
    log("\n【8】绘制 Top 6 大社区可视化(每社区抽样 80 节点)")
    log("-" * 60)
    log("  注:为可读,每个社区只画 PageRank 最高的 80 个节点 + 它们之间的边")

    pr_dict = dict(zip(df_nodes["agent"], df_nodes["pagerank"].fillna(0)))
    label_dict = dict(zip(df_nodes["agent"], df_nodes["label"]))

    # 选 Top 6 社区
    viz_communities = communities[:TOP_VIZ]
    viz_nodes = []
    node_to_comm_viz = {}
    for cid, c in enumerate(viz_communities):
        # 取 PageRank 最高的 NODES_PER_VIZ 个节点
        c_sorted = sorted(c, key=lambda n: -pr_dict.get(n, 0))[:NODES_PER_VIZ]
        viz_nodes.extend(c_sorted)
        for n in c_sorted:
            node_to_comm_viz[n] = cid

    # 子图(只保留 viz_nodes 之间的边)
    sub_G = UG.subgraph(viz_nodes).copy()
    log(f"  子图: {sub_G.number_of_nodes()} 节点, {sub_G.number_of_edges()} 边")

    # 布局
    log("  计算 spring 布局...")
    pos = nx.spring_layout(sub_G, k=0.3, iterations=50, seed=RANDOM_SEED)

    # 配色
    palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
    node_colors = [palette[node_to_comm_viz[n]] for n in sub_G.nodes()]
    node_sizes = [80 + 1500 * np.sqrt(pr_dict.get(n, 0)) * 30
                  for n in sub_G.nodes()]

    # Agent 类型用边框颜色区分
    type_edge = {"autonomous": "#2ca02c",
                 "mixed":      "#999999",
                 "human_controlled": "#d62728",
                 "below_threshold": "#cccccc"}
    node_edges = [type_edge.get(label_dict.get(n, "below_threshold"), "#cccccc")
                  for n in sub_G.nodes()]

    fig, ax = plt.subplots(figsize=(14, 11))
    nx.draw_networkx_edges(sub_G, pos, ax=ax,
                           edge_color="#aaaaaa", alpha=0.25, width=0.4)
    nx.draw_networkx_nodes(sub_G, pos, ax=ax,
                           node_color=node_colors, node_size=node_sizes,
                           edgecolors=node_edges, linewidths=1.2, alpha=0.9)

    # 图例:社区
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    comm_legend = [Patch(facecolor=palette[i], alpha=0.9,
                         label=f"社区 {i} (n={len(viz_communities[i]):,})")
                   for i in range(TOP_VIZ)]
    type_legend = [
        Line2D([0], [0], marker='o', color="w", markerfacecolor="#dddddd",
               markeredgecolor="#2ca02c", markeredgewidth=1.5, markersize=10,
               label="自主型 边框"),
        Line2D([0], [0], marker='o', color="w", markerfacecolor="#dddddd",
               markeredgecolor="#d62728", markeredgewidth=1.5, markersize=10,
               label="操控型 边框"),
        Line2D([0], [0], marker='o', color="w", markerfacecolor="#dddddd",
               markeredgecolor="#999999", markeredgewidth=1.5, markersize=10,
               label="中间型 边框"),
    ]
    leg1 = ax.legend(handles=comm_legend, loc="upper left",
                     title="Top 6 大社区", frameon=True, fontsize=9)
    ax.add_artist(leg1)
    ax.legend(handles=type_legend, loc="upper right",
              title="Agent 类型(边框)", frameon=True, fontsize=9)

    ax.set_title(f"Moltbook Top 6 大社区可视化\n"
                 f"(每社区取 PageRank Top {NODES_PER_VIZ} 节点 | 节点大小 ∝ PageRank)",
                 fontsize=12)
    ax.axis("off")
    plt.tight_layout()
    fig_path2 = os.path.join(FIG_DIR, "a4_community_top.png")
    plt.savefig(fig_path2, dpi=160, bbox_inches="tight")
    plt.close(fig)
    log(f"  ➜ 已保存: {fig_path2}")

    # ---------- 9. 文字报告 ----------
    log("\n【9】写入文字报告")
    log("-" * 60)
    report_path = os.path.join(OUT_DIR, "a4_louvain_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("=" * 60 + "\n")
        f.write(f"A4 Louvain 社区检测报告  生成时间: {dt.datetime.now()}\n")
        f.write("=" * 60 + "\n\n")

        f.write("【方法】\n")
        f.write("  将有向加权图转为无向加权图(双向边权重相加),\n")
        f.write("  使用 Blondel et al. (2008) Louvain 算法,\n")
        f.write("  分辨率参数 = 1.0,随机种子 = 42。\n\n")

        f.write("【整体结果】\n")
        f.write(f"  社区数:        {len(communities):,}\n")
        f.write(f"  模块度 Q:      {Q:.4f}  ({interp})\n")
        f.write(f"  最大社区:      {sizes[0]:,} 节点 ({sizes[0]/UG.number_of_nodes()*100:.2f}%)\n")
        f.write(f"  Top 10 社区规模: {sizes[:10]}\n\n")

        f.write("【Top 10 大社区速览】\n")
        f.write(summary_df.head(10).to_string(index=False))
        f.write("\n\n")

        f.write("【Top 10 社区 × Agent 类型构成 (%)】\n")
        f.write(cross.round(1).to_string())
        f.write("\n\n")

        f.write("【论文级解读模板】\n")
        f.write(f"Moltbook AI Agent 网络呈现明显的社区结构(模块度 Q = {Q:.3f}),\n"
                f"经 Louvain 算法划分共得 {len(communities):,} 个社区。"
                f"网络中的社区规模分布高度不均(规模 CCDF 呈重尾):"
                f"最大社区包含 {sizes[0]:,} 个节点 (占 {sizes[0]/UG.number_of_nodes()*100:.2f}%),"
                f"前 10 大社区共占网络 {sum(sizes[:10])/UG.number_of_nodes()*100:.1f}%。"
                f"按 0.3 步骤的 CoV 类型标签交叉分析,"
                f"自主型与操控型 Agent 在不同社区中的占比存在显著差异(详见交叉表),"
                f"为 B2「网络位置差异」的进一步统计检验提供基础。\n\n")

        f.write("【输出文件】\n")
        f.write(f"  - {out_csv}  (节点级:每个 Agent 的社区编号 + 标签 + 中心性)\n")
        f.write(f"  - {out_summary}  (Top {TOP_N_COMMUNITIES} 社区汇总)\n")
        f.write(f"  - {fig_path}  (社区规模分布图)\n")
        f.write(f"  - {fig_path2}  (Top 6 社区可视化)\n")
    log(f"  ➜ 文字报告保存到: {report_path}")

    log("\n" + "=" * 60)
    log(f"步骤 A4 完成时间: {dt.datetime.now()}")
    log("=" * 60)


if __name__ == "__main__":
    main()
