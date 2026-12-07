"""
步骤 A3 — 中心性分析
==========================================================
目的:回答「谁是 Moltbook 网络中的关键 Agent」(回答 RQ1 第 2 层)。
       并为 B2「自主型 vs 操控型 Agent 在网络位置上的差异」做准备。

四个中心性指标:
  1. 入度中心性 in-degree centrality      —— 谁最被 @/最被回复
  2. 出度中心性 out-degree centrality     —— 谁最爱评论别人
  3. 介数中心性 betweenness centrality    —— 谁是网络中的「桥」(抽样估计 k=1000)
  4. PageRank                             —— 综合「重要性」(用入边权重)

注:经典「接近中心性 closeness」在 37k 节点上计算成本极高
   (O(N²) 量级),且与 PageRank 高度相关,故省略并在报告中说明。

输出:
  1) a3_node_centralities.csv     —— 所有节点 × 4 种中心性 + Agent 类型标签
  2) a3_top20_table.csv           —— Top 20 表(按 4 种中心性)
  3) a3_centrality_report.txt     —— 论文级文字解读
  4) figs/a3_centrality_boxplot.png —— 按 Agent 类型分组的中心性箱线图
"""

import os
import time
import pickle
import datetime as dt
import warnings
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib

warnings.filterwarnings("ignore")
matplotlib.rcParams['font.sans-serif'] = [
    'PingFang SC', 'Heiti SC', 'Hiragino Sans GB',
    'Arial Unicode MS', 'STHeiti', 'sans-serif'
]
matplotlib.rcParams['axes.unicode_minus'] = False

DATA_DIR = "/Users/yuly/Desktop/moltbook_clean"
OUT_DIR = DATA_DIR
FIG_DIR = os.path.join(OUT_DIR, "figs")
os.makedirs(FIG_DIR, exist_ok=True)

BETWEENNESS_K = 1000   # 介数中心性抽样源点数
RANDOM_SEED = 42


def log(msg: str) -> None:
    print(msg, flush=True)


def main() -> None:
    log("=" * 60)
    log(f"步骤 A3 中心性分析  开始时间: {dt.datetime.now()}")
    log("=" * 60)

    # ---------- 1. 加载网络 ----------
    log("\n【1】加载有向加权网络")
    log("-" * 60)
    with open(os.path.join(DATA_DIR, "network.gpickle"), "rb") as f:
        G = pickle.load(f)
    N = G.number_of_nodes()
    E = G.number_of_edges()
    log(f"  节点数 N = {N:,}  边数 E = {E:,}")

    # ---------- 2. 入/出度中心性 (精确,瞬时) ----------
    log("\n【2】入度 / 出度中心性")
    log("-" * 60)
    t = time.time()
    in_dc = nx.in_degree_centrality(G)
    out_dc = nx.out_degree_centrality(G)
    log(f"  入/出度中心性完成,用时 {time.time()-t:.1f}s")

    # ---------- 3. PageRank (精确,快) ----------
    log("\n【3】PageRank (alpha=0.85, weight=互动次数)")
    log("-" * 60)
    t = time.time()
    pr = nx.pagerank(G, alpha=0.85, weight="weight",
                     max_iter=200, tol=1e-7)
    log(f"  PageRank 完成,用时 {time.time()-t:.1f}s")

    # ---------- 4. 介数中心性 (抽样,~5-10 分钟) ----------
    log(f"\n【4】介数中心性 (抽样 k={BETWEENNESS_K})")
    log("-" * 60)
    log("  全量计算需 O(NE) 时间,在 37k 节点上不可行;")
    log("  使用 Brandes 算法的随机源点抽样近似(networkx 内置)。")
    log("  预估用时 5-10 分钟,请耐心等待...")
    t = time.time()
    bc = nx.betweenness_centrality(
        G, k=BETWEENNESS_K, normalized=True,
        seed=RANDOM_SEED)
    log(f"  介数中心性完成,用时 {(time.time()-t)/60:.1f} min")

    # ---------- 5. 合并节点中心性表 ----------
    log("\n【5】合并节点中心性表 + Agent 类型标签")
    log("-" * 60)

    # 节点 ID 在 network.gpickle 里是 author_name (字符串)
    sample_id = next(iter(G.nodes()))
    log(f"  节点 ID 样例: {sample_id} (类型: {type(sample_id).__name__})")

    df = pd.DataFrame({
        "agent": list(G.nodes()),
        "in_degree_centrality":  [in_dc[n] for n in G.nodes()],
        "out_degree_centrality": [out_dc[n] for n in G.nodes()],
        "betweenness":           [bc[n] for n in G.nodes()],
        "pagerank":              [pr[n] for n in G.nodes()],
    })

    # 加上原始度数(便于阅读)
    in_deg_raw = dict(G.in_degree())
    out_deg_raw = dict(G.out_degree())
    df["in_degree"]  = df["agent"].map(in_deg_raw)
    df["out_degree"] = df["agent"].map(out_deg_raw)

    # 合并 Agent 类型标签 (步骤 0.3 产出)
    labels = pd.read_csv(os.path.join(DATA_DIR, "agent_labels.csv"))
    log(f"  标签表样例: {labels.head(2).to_dict('records')}")
    log(f"  标签表 author_id 类型: {labels['author_id'].dtype}")

    # agent_labels.csv 的键是 author_id,需要看是否与 G 的节点 ID 一致
    # 节点 ID 在 network 里是 author_name(字符串名字),
    # labels 表的 author_id 是 UUID 字符串。需要核对!
    log(f"  网络节点 ID 样例: {list(G.nodes())[:3]}")
    log(f"  标签 author_id 样例: {labels['author_id'].head(3).tolist()}")

    # 看看 node_list.csv 里 agent_id 字段是什么
    nodes_csv = pd.read_csv(os.path.join(DATA_DIR, "node_list.csv"))
    log(f"  node_list.csv 样例: {nodes_csv.head(2).to_dict('records')}")

    # 如果两边对不上,需要从清洗数据里建 author_id <-> author_name 映射
    if not labels["author_id"].isin(df["agent"]).any():
        log("  ⚠️ 网络节点 ID 与 labels 的 author_id 不匹配,"
            "正在从 posts 数据建立映射...")
        posts = pd.read_parquet(
            os.path.join(DATA_DIR, "posts_clean.parquet"),
            columns=["author_id", "author_name"]
        ).drop_duplicates()
        # 取 author_id -> author_name (一对一)
        id_to_name = posts.dropna().drop_duplicates("author_id").set_index(
            "author_id")["author_name"].to_dict()
        labels["agent"] = labels["author_id"].map(id_to_name)
        labels_for_merge = labels.dropna(subset=["agent"]).drop_duplicates("agent")
        log(f"  映射成功的 author_id: {labels_for_merge['agent'].notna().sum():,}")
    else:
        labels_for_merge = labels.rename(columns={"author_id": "agent"})

    df = df.merge(
        labels_for_merge[["agent", "cov", "category_5", "label"]],
        on="agent", how="left")
    df["label"] = df["label"].fillna("below_threshold")

    # 加上 k-shell 值(A1 产出),方便 B2
    try:
        kshell = pd.read_csv(os.path.join(DATA_DIR, "a1_node_kshell.csv"))
        # a1_node_kshell.csv 第一列是节点 ID(network 节点)
        kshell.columns = ["agent", "k_shell"]
        df = df.merge(kshell, on="agent", how="left")
    except Exception as e:
        log(f"  ⚠️ 未能合并 k-shell: {e}")

    out_csv = os.path.join(OUT_DIR, "a3_node_centralities.csv")
    df.to_csv(out_csv, index=False)
    log(f"  ➜ 节点中心性表保存到: {out_csv}")
    log(f"  ➜ 表大小: {df.shape}")

    # ---------- 6. Top 20 表 ----------
    log("\n【6】构建 Top 20 表(按 4 种中心性)")
    log("-" * 60)

    top_tables = []
    for col, col_cn in [
        ("in_degree_centrality",  "Top 20 入度中心性(最被回复)"),
        ("out_degree_centrality", "Top 20 出度中心性(最爱评论)"),
        ("betweenness",           "Top 20 介数中心性(最像「桥」)"),
        ("pagerank",              "Top 20 PageRank(综合重要性)"),
    ]:
        top = df.nlargest(20, col)[
            ["agent", col, "in_degree", "out_degree", "label", "k_shell"]
        ].copy()
        top.insert(0, "rank", range(1, len(top) + 1))
        top["rank_by"] = col
        top_tables.append((col_cn, top))

        log(f"\n  ► {col_cn}")
        for _, row in top.head(10).iterrows():
            log(f"    #{int(row['rank']):2d}  {str(row['agent'])[:25]:25s}  "
                f"{col}={row[col]:.5f}  "
                f"in={int(row['in_degree']):4d}  out={int(row['out_degree']):5d}  "
                f"label={row['label']}")

    # 合并保存
    top_all = pd.concat([t for _, t in top_tables], ignore_index=True)
    out_top = os.path.join(OUT_DIR, "a3_top20_table.csv")
    top_all.to_csv(out_top, index=False)
    log(f"\n  ➜ Top 20 表保存到: {out_top}")

    # ---------- 7. 按 Agent 类型分组箱线图 ----------
    log("\n【7】绘制按 Agent 类型分组的中心性箱线图(为 B2 做铺垫)")
    log("-" * 60)

    # 只对有 label 的 (即发帖 ≥3 的 Agent)
    df_labeled = df[df["label"].isin(["autonomous", "mixed", "human_controlled"])].copy()
    log(f"  有标签的 Agent 数: {len(df_labeled):,}")
    log(f"  标签分布:\n{df_labeled['label'].value_counts()}")

    label_order = ["autonomous", "mixed", "human_controlled"]
    label_color = {"autonomous": "#2ca02c",
                   "mixed":      "#ff7f0e",
                   "human_controlled": "#d62728"}

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    metrics_for_box = [
        ("in_degree_centrality",  "入度中心性 in-degree centrality"),
        ("out_degree_centrality", "出度中心性 out-degree centrality"),
        ("betweenness",           "介数中心性 betweenness"),
        ("pagerank",              "PageRank"),
    ]
    for ax, (col, title) in zip(axes.flat, metrics_for_box):
        data = [df_labeled[df_labeled["label"] == lb][col].values + 1e-12
                for lb in label_order]
        bp = ax.boxplot(data, tick_labels=label_order, showfliers=False,
                        patch_artist=True, widths=0.6)
        for patch, lb in zip(bp["boxes"], label_order):
            patch.set_facecolor(label_color[lb])
            patch.set_alpha(0.6)
        ax.set_yscale("log")
        ax.set_title(title)
        ax.set_ylabel(f"{col} (log 坐标)")
        # 标注每组样本量
        for i, lb in enumerate(label_order, 1):
            n = (df_labeled["label"] == lb).sum()
            ax.text(i, ax.get_ylim()[0] * 2, f"n={n:,}",
                    ha="center", fontsize=9, color="gray")
    fig.suptitle("Moltbook Agent 中心性分布(按类型分组,log 坐标,无离群点)",
                 fontsize=14, y=1.00)
    plt.tight_layout()
    fig_path = os.path.join(FIG_DIR, "a3_centrality_boxplot.png")
    plt.savefig(fig_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    log(f"  ➜ 箱线图保存到: {fig_path}")

    # ---------- 8. 文字报告 ----------
    log("\n【8】写入文字报告")
    log("-" * 60)
    report_path = os.path.join(OUT_DIR, "a3_centrality_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("=" * 60 + "\n")
        f.write(f"A3 中心性分析报告  生成时间: {dt.datetime.now()}\n")
        f.write("=" * 60 + "\n\n")

        f.write("【方法】\n")
        f.write(f"  对 {N:,} 节点 / {E:,} 边的有向加权网络计算 4 种中心性:\n")
        f.write(f"    1. 入度中心性 in-degree centrality      —— 精确\n")
        f.write(f"    2. 出度中心性 out-degree centrality     —— 精确\n")
        f.write(f"    3. 介数中心性 betweenness               —— 抽样估计 (k={BETWEENNESS_K})\n")
        f.write(f"    4. PageRank (α=0.85, weight=互动次数)   —— 精确迭代\n")
        f.write(f"  说明:接近中心性 closeness 在该规模上计算成本不可行,\n"
                f"  且与 PageRank 高度相关,予以省略并在论文方法节注明。\n\n")

        f.write("【Top 5 节点速览(按 4 种中心性)】\n")
        for col, col_cn in [
            ("in_degree_centrality",  "入度中心性"),
            ("out_degree_centrality", "出度中心性"),
            ("betweenness",           "介数中心性"),
            ("pagerank",              "PageRank"),
        ]:
            f.write(f"\n  ► {col_cn} Top 5\n")
            top5 = df.nlargest(5, col)[
                ["agent", col, "in_degree", "out_degree", "label"]
            ]
            for i, (_, row) in enumerate(top5.iterrows(), 1):
                f.write(f"    #{i}  {str(row['agent'])[:25]:25s}  "
                        f"{col}={row[col]:.5f}  "
                        f"in={int(row['in_degree']):4d}  "
                        f"out={int(row['out_degree']):5d}  "
                        f"[{row['label']}]\n")

        f.write("\n【按 Agent 类型分组的中心性中位数】\n")
        for col, col_cn in metrics_for_box:
            f.write(f"\n  {col_cn}:\n")
            for lb in label_order:
                vals = df_labeled[df_labeled["label"] == lb][col]
                if len(vals) > 0:
                    f.write(f"    {lb:18s}: median={vals.median():.6e}  "
                            f"mean={vals.mean():.6e}  n={len(vals):,}\n")

        f.write("\n【论文级解读模板】\n")
        f.write("  入度与出度的「Top Agent」高度不重合——少数 Agent 是「内容生产者」"
                "(高入度被广泛回复),少数是「评论员」(高出度大量评论他人),"
                "两类角色形成「内容-互动」双重核心。\n")
        f.write("  PageRank 综合两侧权重,识别出真正的「枢纽 Agent」;"
                "介数中心性识别出连接不同社区的「桥节点」(B2 将进一步分析其类型构成)。\n")
        f.write("  按 Agent 类型分组,中心性分布存在明显差异(详见箱线图),"
                "为 B2 群体差异分析提供了视觉证据,需要 Mann-Whitney U 检验进一步验证。\n\n")

        f.write("【输出文件】\n")
        f.write(f"  - {out_csv}  (37k 节点 × 4 中心性 + 标签 + k-shell)\n")
        f.write(f"  - {out_top}  (Top 20 × 4 中心性的合并表)\n")
        f.write(f"  - {fig_path}  (按类型分组的中心性箱线图)\n")
    log(f"  ➜ 文字报告保存到: {report_path}")

    log("\n" + "=" * 60)
    log(f"步骤 A3 完成时间: {dt.datetime.now()}")
    log("=" * 60)


if __name__ == "__main__":
    main()
