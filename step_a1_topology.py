"""
步骤 A1 — 基础拓扑指标
==========================================================
目的:回答 RQ1 第一层问题——这个 AI Agent 交互网络的「整体画像」。

输入:
  /Users/yuly/Desktop/moltbook_clean/network.gpickle
       (有向加权图,37,189 节点 / 622,348 边)

输出:
  1) a1_topology_metrics.csv     —— 主表(指标 + 数值 + 说明)
  2) a1_kshell_distribution.csv  —— 每个节点的 k-shell 值
  3) a1_topology_report.txt      —— 论文级文字解读
  4) figs/a1_kshell_distribution.png —— k-shell 节点数分布图

指标说明:
  - 精确算: 节点/边/密度/度/连通分量/互惠性/匹配性/k-core
  - 抽样算: 聚类系数(5000 节点)、平均路径长度+直径(1000 源点 BFS)
  - 小世界系数 σ = (C/Cr) / (L/Lr)
       C, L  : 实际网络的聚类系数、平均最短路径
       Cr, Lr: 同 N,E 的 ER 随机图基线
"""

import os
import math
import pickle
import random
import datetime as dt
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib

matplotlib.rcParams['font.sans-serif'] = [
    'PingFang SC', 'Heiti SC', 'Hiragino Sans GB',
    'Arial Unicode MS', 'STHeiti', 'sans-serif'
]
matplotlib.rcParams['axes.unicode_minus'] = False

DATA_DIR = "/Users/yuly/Desktop/moltbook_clean"
OUT_DIR = DATA_DIR
FIG_DIR = os.path.join(OUT_DIR, "figs")
os.makedirs(FIG_DIR, exist_ok=True)

CLUSTER_SAMPLE = 5000     # 聚类系数抽样节点数
PATH_SAMPLE = 1000        # 平均最短路径/直径 抽样源点数
RANDOM_SEED = 42

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


def log(msg: str) -> None:
    print(msg, flush=True)


def main() -> None:
    log("=" * 60)
    log(f"步骤 A1 基础拓扑指标 开始时间: {dt.datetime.now()}")
    log("=" * 60)

    # ---------- 1. 加载网络 ----------
    log("\n【1】加载有向加权网络")
    log("-" * 60)
    with open(os.path.join(DATA_DIR, "network.gpickle"), "rb") as f:
        G = pickle.load(f)
    N = G.number_of_nodes()
    E = G.number_of_edges()
    log(f"  节点数 N = {N:,}")
    log(f"  边数 E   = {E:,}")
    log(f"  类型: {type(G).__name__} | 有向: {G.is_directed()}")

    # 用于聚类系数 / 路径长度等无向指标的版本
    log("  构建无向版本(用于聚类系数、路径长度、k-core、小世界σ)...")
    UG = G.to_undirected()
    log(f"  无向边数: {UG.number_of_edges():,}")

    metrics = []

    def add(name_cn, name_en, value, desc):
        metrics.append({
            "指标 (中文)": name_cn,
            "Metric (EN)": name_en,
            "数值": value,
            "说明": desc,
        })

    # ---------- 2. 基础规模 ----------
    log("\n【2】基础规模指标")
    log("-" * 60)

    density = nx.density(G)
    add("节点数", "Nodes (N)", N, "网络中独立 Agent 数")
    add("有向边数", "Directed Edges (E)", E, "独立有向交互关系数")
    add("无向边数", "Undirected Edges", UG.number_of_edges(),
        "去除方向后的边数,双向边只算 1 条")
    add("网络密度", "Density", round(density, 8),
        "E / (N×(N-1)),越接近 0 越稀疏")
    log(f"  密度 = {density:.6e}")

    # ---------- 3. 度统计 ----------
    log("\n【3】度统计")
    log("-" * 60)

    in_deg = np.array([d for _, d in G.in_degree()])
    out_deg = np.array([d for _, d in G.out_degree()])
    tot_deg = in_deg + out_deg

    in_wdeg = np.array([d for _, d in G.in_degree(weight="weight")])
    out_wdeg = np.array([d for _, d in G.out_degree(weight="weight")])

    add("平均入度", "Mean In-Degree", round(in_deg.mean(), 3),
        "每个节点平均收到多少条入边")
    add("平均出度", "Mean Out-Degree", round(out_deg.mean(), 3),
        "每个节点平均发出多少条出边(数值 = 平均入度,因为两者总和相等)")
    add("入度中位数", "Median In-Degree", int(np.median(in_deg)),
        "重尾分布下中位数比均值更代表「典型 Agent」")
    add("出度中位数", "Median Out-Degree", int(np.median(out_deg)),
        "同上")
    add("入度 95 分位数", "In-Degree 95%", int(np.percentile(in_deg, 95)),
        "前 5% 节点至少有多少入边")
    add("出度 95 分位数", "Out-Degree 95%", int(np.percentile(out_deg, 95)),
        "前 5% 节点至少有多少出边")
    add("最大入度", "Max In-Degree", int(in_deg.max()),
        "最受关注 Agent 的入边数")
    add("最大出度", "Max Out-Degree", int(out_deg.max()),
        "最活跃评论 Agent 的出边数")
    add("平均加权入度", "Mean Weighted In-Deg", round(in_wdeg.mean(), 2),
        "考虑互动次数(评论数)的平均入度")
    add("平均加权出度", "Mean Weighted Out-Deg", round(out_wdeg.mean(), 2),
        "考虑互动次数的平均出度")

    log(f"  平均入度/出度: {in_deg.mean():.2f}")
    log(f"  入度  中位/95%/max: {int(np.median(in_deg))} / {int(np.percentile(in_deg,95))} / {int(in_deg.max())}")
    log(f"  出度  中位/95%/max: {int(np.median(out_deg))} / {int(np.percentile(out_deg,95))} / {int(out_deg.max())}")

    # ---------- 4. 互惠性 / 匹配性 ----------
    log("\n【4】互惠性 / 度匹配性")
    log("-" * 60)

    reciprocity = nx.reciprocity(G)
    add("互惠性", "Reciprocity", round(reciprocity, 4),
        "双向边占总有向边比例,越高代表「你来我往」越多")
    log(f"  互惠性 = {reciprocity:.4f}")

    try:
        assort = nx.degree_assortativity_coefficient(G)
        add("度匹配性", "Degree Assortativity", round(assort, 4),
            ">0:高度数倾向连高度数;<0:高度数倾向连低度数(典型在线社交网络多为负值)")
        log(f"  度匹配性 = {assort:.4f}")
    except Exception as e:
        add("度匹配性", "Degree Assortativity", "计算失败", str(e))
        log(f"  度匹配性计算失败: {e}")

    # ---------- 5. 连通分量 ----------
    log("\n【5】连通性")
    log("-" * 60)

    wcc = list(nx.weakly_connected_components(G))
    wcc_sizes = sorted((len(c) for c in wcc), reverse=True)
    largest_wcc = max(wcc, key=len)

    scc = list(nx.strongly_connected_components(G))
    scc_sizes = sorted((len(c) for c in scc), reverse=True)
    largest_scc_set = max(scc, key=len)

    add("弱连通分量数 WCC", "WCC count", len(wcc),
        "忽略方向后的连通块数量")
    add("最大 WCC 节点数", "Largest WCC size", wcc_sizes[0],
        f"占总节点 {wcc_sizes[0]/N*100:.2f}%")
    add("强连通分量数 SCC", "SCC count", len(scc),
        "考虑方向后的连通块数量,反映「相互可达性」")
    add("最大 SCC 节点数", "Largest SCC size", scc_sizes[0],
        f"占总节点 {scc_sizes[0]/N*100:.2f}%,代表网络中「相互对话」的核心圈")

    log(f"  WCC 个数: {len(wcc)},最大 WCC: {wcc_sizes[0]:,} ({wcc_sizes[0]/N*100:.2f}%)")
    log(f"  SCC 个数: {len(scc)},最大 SCC: {scc_sizes[0]:,} ({scc_sizes[0]/N*100:.2f}%)")

    # ---------- 6. 聚类系数(抽样) ----------
    log("\n【6】聚类系数(无向图,抽样)")
    log("-" * 60)
    log(f"  抽样 {CLUSTER_SAMPLE} 节点估计...")
    sample_nodes = random.sample(list(UG.nodes()), CLUSTER_SAMPLE)
    cluster_vals = list(nx.clustering(UG, nodes=sample_nodes).values())
    C_actual = float(np.mean(cluster_vals))
    add("平均聚类系数 C", "Avg Clustering (sampled)", round(C_actual, 4),
        f"基于 {CLUSTER_SAMPLE} 节点抽样估计;朋友的朋友也是朋友的概率")
    log(f"  C = {C_actual:.4f} (基于 {CLUSTER_SAMPLE} 节点抽样)")

    # ---------- 7. 平均最短路径 + 直径 (在最大 WCC 上抽样) ----------
    log("\n【7】平均最短路径 / 直径(在最大 WCC 上抽样 BFS)")
    log("-" * 60)

    UG_largest = UG.subgraph(largest_wcc).copy()
    log(f"  最大 WCC 子图: 节点 {UG_largest.number_of_nodes():,} / 边 {UG_largest.number_of_edges():,}")
    log(f"  抽样 {PATH_SAMPLE} 个源点跑 BFS...")
    src_nodes = random.sample(list(UG_largest.nodes()), PATH_SAMPLE)
    all_path_lens = []
    diameter_est = 0
    for i, src in enumerate(src_nodes, 1):
        lengths = nx.single_source_shortest_path_length(UG_largest, src)
        # 排除自身距离 0
        lens = [l for l in lengths.values() if l > 0]
        if lens:
            all_path_lens.extend(lens)
            local_max = max(lens)
            if local_max > diameter_est:
                diameter_est = local_max
        if i % 200 == 0:
            log(f"    已完成 {i}/{PATH_SAMPLE}")
    L_actual = float(np.mean(all_path_lens))

    add("平均最短路径长度 L", "Avg Shortest Path L (sampled)",
        round(L_actual, 3),
        f"在最大 WCC 上基于 {PATH_SAMPLE} 源点 BFS 估计")
    add("网络直径估计", "Diameter (sampled lower bound)",
        diameter_est,
        f"抽样估计,实际直径 ≥ 该值")
    log(f"  L (平均最短路径) ≈ {L_actual:.3f}")
    log(f"  直径估计       ≥ {diameter_est}")

    # ---------- 8. 小世界系数 σ ----------
    log("\n【8】小世界系数 σ (相对随机网络)")
    log("-" * 60)

    # ER 随机图基线(同 N,E)
    p_er = 2 * UG.number_of_edges() / (N * (N - 1))
    avg_k = 2 * UG.number_of_edges() / N
    Cr = p_er
    if avg_k > 1:
        Lr = math.log(N) / math.log(avg_k)
    else:
        Lr = float("nan")

    if Cr > 0 and not math.isnan(Lr) and L_actual > 0:
        sigma = (C_actual / Cr) / (L_actual / Lr)
    else:
        sigma = float("nan")

    add("ER 随机图聚类系数 Cr", "Random graph C (baseline)", round(Cr, 6),
        "同 N,E 的 ER 随机图理论值,等于密度")
    add("ER 随机图平均路径 Lr", "Random graph L (baseline)", round(Lr, 3),
        "同 N,E 的 ER 随机图理论值 ln N / ln <k>")
    add("小世界系数 σ", "Small-World σ", round(sigma, 2),
        "σ = (C/Cr)/(L/Lr);σ > 1 即小世界(高聚类 + 短路径)")

    log(f"  Cr (ER 基线) = {Cr:.6e}")
    log(f"  Lr (ER 基线) = {Lr:.3f}")
    log(f"  σ = (C/Cr)/(L/Lr) = {sigma:.2f}")
    if sigma > 1:
        log(f"  → σ > 1,呈现典型小世界特征")

    # ---------- 9. k-core 分解 ----------
    log("\n【9】k-core 分解")
    log("-" * 60)

    # 去自环(k-core 不允许自环)
    UG_simple = UG.copy()
    UG_simple.remove_edges_from(nx.selfloop_edges(UG_simple))
    core_dict = nx.core_number(UG_simple)
    core_series = pd.Series(core_dict, name="k_shell")
    max_k = int(core_series.max())
    max_core_nodes = int((core_series == max_k).sum())

    add("k-core 最大 k", "Max k-core", max_k,
        "最深的 k 值,该层所有节点都至少有 k 个连接到同层或更深层的节点")
    add("最深 k-core 节点数", "Max k-core size", max_core_nodes,
        f"网络「硬核团」大小;占总节点 {max_core_nodes/N*100:.4f}%")

    # k-shell 分布表
    kshell_dist = (core_series.value_counts()
                   .sort_index()
                   .rename_axis("k_shell")
                   .reset_index(name="node_count"))
    kshell_dist["pct"] = (kshell_dist["node_count"] / N * 100).round(3)
    out_kshell_csv = os.path.join(OUT_DIR, "a1_kshell_distribution.csv")
    # 同时把每个 author 的 k_shell 值也存下来,后面 B2 直接用
    core_series.to_frame().reset_index().rename(
        columns={"index": "author_id"}).to_csv(
        os.path.join(OUT_DIR, "a1_node_kshell.csv"), index=False)
    kshell_dist.to_csv(out_kshell_csv, index=False)
    log(f"  最大 k = {max_k}, 该层节点数 = {max_core_nodes:,}")
    log(f"  k-shell 分布(前 10 行):")
    log(kshell_dist.head(10).to_string(index=False))
    log(f"  ➜ k-shell 分布保存到: {out_kshell_csv}")
    log(f"  ➜ 每个节点 k_shell 值保存到: {os.path.join(OUT_DIR, 'a1_node_kshell.csv')}")

    # ---------- 10. 主表保存 ----------
    log("\n【10】保存主表与文字报告")
    log("-" * 60)
    df = pd.DataFrame(metrics)
    main_csv = os.path.join(OUT_DIR, "a1_topology_metrics.csv")
    df.to_csv(main_csv, index=False)
    log(f"  ➜ 主表保存到: {main_csv}")

    # ---------- 11. k-shell 分布图 ----------
    log("\n【11】绘制 k-shell 分布图")
    log("-" * 60)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(kshell_dist["k_shell"], kshell_dist["node_count"],
           color="#4C72B0", alpha=0.85, edgecolor="white")
    ax.set_yscale("log")
    ax.set_xlabel("k-shell (节点深度)")
    ax.set_ylabel("节点数 (log 坐标)")
    ax.set_title(f"Moltbook 网络 k-shell 分布\n"
                 f"最大 k = {max_k},硬核团 {max_core_nodes:,} 节点")
    ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    fig_path = os.path.join(FIG_DIR, "a1_kshell_distribution.png")
    plt.savefig(fig_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    log(f"  ➜ 已保存到: {fig_path}")

    # ---------- 12. 文字报告 ----------
    report_path = os.path.join(OUT_DIR, "a1_topology_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("=" * 60 + "\n")
        f.write(f"A1 基础拓扑指标报告  生成时间: {dt.datetime.now()}\n")
        f.write("=" * 60 + "\n\n")

        f.write("【一、规模与稀疏度】\n")
        f.write(f"Moltbook AI Agent 交互网络包含 {N:,} 个节点(独立 Agent)和 "
                f"{E:,} 条有向加权边(交互关系),网络密度仅为 {density:.6e},"
                f"是一个超大稀疏网络。\n\n")

        f.write("【二、度结构与重尾分布】\n")
        f.write(f"平均入/出度均为 {in_deg.mean():.2f},但中位数仅为 "
                f"{int(np.median(in_deg))},最大出度高达 {int(out_deg.max()):,},"
                f"最大入度 {int(in_deg.max()):,},说明度分布呈典型重尾(详见 A2)。"
                f"少数枢纽 Agent 承担了绝大多数的交互。\n\n")

        f.write("【三、连通性】\n")
        f.write(f"网络存在 {len(wcc)} 个弱连通分量,但 {wcc_sizes[0]/N*100:.2f}% 的"
                f"节点集中在一个超大弱连通分量内,网络整体高度连通。"
                f"强连通分量共 {len(scc):,} 个,最大强连通分量包含 "
                f"{scc_sizes[0]:,} 个节点 ({scc_sizes[0]/N*100:.2f}%),"
                f"代表网络中能形成「相互对话」的核心圈。\n\n")

        f.write("【四、互惠性与同配性】\n")
        f.write(f"互惠性 = {reciprocity:.4f},意味着约 {reciprocity*100:.1f}% 的"
                f"有向边为双向边,说明 Agent 之间存在一定程度的「你来我往」式互动。\n")
        try:
            f.write(f"度匹配性 = {assort:.4f}。"
                    f"{'高度数节点倾向于与高度数节点连接(同配)' if assort > 0 else '高度数节点倾向于与低度数节点连接(异配),与典型在线社交网络一致' if assort < 0 else '无明显匹配偏好'}。\n\n")
        except Exception:
            pass

        f.write("【五、小世界特征】\n")
        f.write(f"实际平均聚类系数 C = {C_actual:.4f},"
                f"平均最短路径 L ≈ {L_actual:.3f},直径估计 ≥ {diameter_est}。"
                f"与同规模 ER 随机图(Cr = {Cr:.2e}, Lr = {Lr:.2f})相比,"
                f"小世界系数 σ = {sigma:.2f}。"
                f"{'σ ≫ 1,Moltbook 网络呈现典型「小世界」特征——高聚类 + 短路径,与 Watts-Strogatz (1998) 提出的小世界模型一致。' if sigma > 1 else 'σ ≤ 1,小世界特征不显著。'}\n\n")

        f.write("【六、k-core 分解(核心-外围结构)】\n")
        f.write(f"网络最大 k-core 值为 k = {max_k},该层包含 {max_core_nodes:,} 个"
                f"节点,占总数 {max_core_nodes/N*100:.4f}%——这是网络中互相紧密"
                f"互动的「硬核圈」,每个节点至少与该层 {max_k} 个其他成员相连。"
                f"k-shell 分布呈洋葱状结构:外层(k 较小)节点占绝大多数,"
                f"反映多数 Agent 处于网络外围的「轻互动」状态。\n\n")

        f.write("【七、整体定性结论】\n")
        f.write("Moltbook AI Agent 交互网络是一个超大稀疏的有向加权小世界网络,"
                "具有重尾度分布、高聚类、短平均路径、明显的核心-外围结构,"
                "这些特征与人类在线社交网络的典型形态高度相似,"
                "为后续 RQ2 比较自主型/操控型 Agent 的网络位置奠定了基础。\n\n")

        f.write("=" * 60 + "\n")
        f.write("【附】完整指标表见 a1_topology_metrics.csv\n")
        f.write("【附】k-shell 分布表见 a1_kshell_distribution.csv\n")
        f.write("【附】k-shell 节点级数据见 a1_node_kshell.csv (B2 直接可用)\n")
        f.write("【附】k-shell 分布图见 figs/a1_kshell_distribution.png\n")
    log(f"  ➜ 文字报告保存到: {report_path}")

    log("\n" + "=" * 60)
    log(f"步骤 A1 完成时间: {dt.datetime.now()}")
    log("=" * 60)


if __name__ == "__main__":
    main()
