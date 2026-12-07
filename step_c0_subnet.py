"""
C0: 抽取话题级实证子网络（MiroFish 仿真前置准备）
==================================================
原计划主题: T15 「人机价值大讨论」
实际数据修正: T15 = 单账号 karma 灌水（393 帖 / 1 作者），不可用。
替换主题   : T10 (autonomy / freedom / human / agency / alignment)
            —— 关键词覆盖"人机自主性、自由、对齐"，与"人机价值大讨论"语义最匹配。

五步流程：
1. 从 BERTopic 结果筛 T10 帖子 ID
2. 反查 posts_clean.parquet 拿完整元数据
3. 在 comments_clean.parquet 拉所有 T10 帖子下评论
4. 重建 "评论 → 被评论" 有向加权子网
5. 子网拓扑摸底 + 三类 Agent 占比 + 决策报告

产出目录: ~/Desktop/moltbook_clean/C/C0/
"""

import json
import os
import pickle
import warnings
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------
# 0. 路径与常量
# ----------------------------------------------------------------------
ROOT = Path("/Users/yuly/Desktop/moltbook_clean")
OUT = ROOT / "C" / "C0"
OUT.mkdir(parents=True, exist_ok=True)

POSTS_PATH = ROOT / "清洗/剔除/posts_clean.parquet"
COMMENTS_PATH = ROOT / "清洗/剔除/comments_clean.parquet"
B3_TOPICS_PATH = ROOT / "B/B3/b3_sample_with_topics.csv"
B3_INFO_PATH = ROOT / "B/B3/b3_topic_info.csv"
LABELS_PATH = ROOT / "清洗/cov标签/agent_labels.csv"

TOPIC_ID = 10  # 替换后的主题编号
TOPIC_LABEL = "T10_autonomy_freedom_human_agency_alignment"
THRESHOLD_NODES = 500
THRESHOLD_EDGES = 1000

print(f"==== C0 子网抽取 | 主题 {TOPIC_LABEL} ====")
print(f"输出目录: {OUT}\n")

# ----------------------------------------------------------------------
# Step 1: 筛 T10 帖子 ID
# ----------------------------------------------------------------------
print("[Step 1] 从 BERTopic 样本筛选 T10 帖子 ID ...")
b3 = pd.read_csv(B3_TOPICS_PATH)
t10_ids = b3.loc[b3["topic"] == TOPIC_ID, "id"].unique().tolist()
print(f"  ✓ T10 帖子数（来自 b3 样本）: {len(t10_ids)}")

# ----------------------------------------------------------------------
# Step 2: 反查 posts_clean.parquet
# ----------------------------------------------------------------------
print("\n[Step 2] 反查帖子元数据 ...")
posts = pd.read_parquet(POSTS_PATH)
t10_posts = posts[posts["id"].isin(t10_ids)].copy()
print(f"  ✓ 匹配到 {len(t10_posts)} 条 T10 帖子元数据")
print(f"  ✓ 独立发帖作者数: {t10_posts['author_id'].nunique()}")

# Top 20 高赞作为种子
t10_posts["net_score"] = t10_posts["upvotes"].fillna(0) - t10_posts["downvotes"].fillna(0)
top20 = t10_posts.sort_values(["net_score", "comment_count"], ascending=False).head(20)

# ----------------------------------------------------------------------
# Step 3: 拉取 T10 帖子下的所有评论
# ----------------------------------------------------------------------
print("\n[Step 3] 抽取 T10 帖子下所有多级嵌套评论 ...")
comments = pd.read_parquet(COMMENTS_PATH)
t10_comments = comments[comments["post_id"].isin(t10_ids)].copy()
print(f"  ✓ T10 下评论总数: {len(t10_comments):,}")
print(f"  ✓ 独立评论作者数: {t10_comments['author_id'].nunique():,}")
print(f"  ✓ 评论深度分布: {t10_comments['depth'].value_counts().sort_index().to_dict()}")

# ----------------------------------------------------------------------
# Step 4: 重建 "评论 → 被评论" 有向加权子图
# ----------------------------------------------------------------------
print("\n[Step 4] 构建话题内有向加权子网 ...")

# 4.1 帖子作者映射: post_id -> author_id
post_author = dict(zip(t10_posts["id"], t10_posts["author_id"]))
# 4.2 评论作者映射: comment_id -> author_id
comment_author = dict(zip(t10_comments["id"], t10_comments["author_id"]))

# 4.3 每条评论形成一条边: commenter -> parent_author
edges_raw = []
for _, row in t10_comments.iterrows():
    src = row["author_id"]
    parent_id = row["parent_id"]
    # parent_id 是 post_id（顶层评论）还是 comment_id（嵌套评论）
    if parent_id in comment_author:
        tgt = comment_author[parent_id]
    elif parent_id in post_author:
        tgt = post_author[parent_id]
    else:
        # 兜底：尝试 post_id 字段对应的发帖人
        tgt = post_author.get(row["post_id"])
    if src is None or tgt is None:
        continue
    if src == tgt:
        # 排除自我回复
        continue
    edges_raw.append((src, tgt))

print(f"  ✓ 原始有向边数（含重复，未去重权重）: {len(edges_raw):,}")

# 4.4 聚合为有向加权
edge_df = pd.DataFrame(edges_raw, columns=["src", "tgt"])
edge_w = edge_df.groupby(["src", "tgt"]).size().reset_index(name="weight")
print(f"  ✓ 聚合后唯一有向边数: {len(edge_w):,}")

# 4.5 构图
G = nx.DiGraph()
for _, e in edge_w.iterrows():
    G.add_edge(e["src"], e["tgt"], weight=int(e["weight"]))
print(f"  ✓ 子网络: 节点={G.number_of_nodes():,}  边={G.number_of_edges():,}")

# ----------------------------------------------------------------------
# Step 5: 子网拓扑摸底 + Agent 标签分布 + 决策报告
# ----------------------------------------------------------------------
print("\n[Step 5] 子网拓扑指标与三类 Agent 占比 ...")

n_nodes = G.number_of_nodes()
n_edges = G.number_of_edges()
density = nx.density(G)
avg_in_deg = float(np.mean([d for _, d in G.in_degree()]))
avg_out_deg = float(np.mean([d for _, d in G.out_degree()]))

# 转无向以计算聚类、最短路径、小世界
UG = G.to_undirected()
# 在最大连通子图上做小世界
components = list(nx.connected_components(UG))
giant = max(components, key=len)
UG_giant = UG.subgraph(giant).copy()
n_giant = UG_giant.number_of_nodes()
e_giant = UG_giant.number_of_edges()
avg_clust = nx.average_clustering(UG_giant)

if n_giant <= 3000:
    try:
        avg_path = nx.average_shortest_path_length(UG_giant)
    except Exception:
        avg_path = float("nan")
else:
    # 抽样估计
    nodes_sample = np.random.RandomState(42).choice(list(UG_giant.nodes()),
                                                    size=min(500, n_giant), replace=False)
    lengths = []
    for u in nodes_sample:
        sp = nx.single_source_shortest_path_length(UG_giant, u)
        lengths.extend(sp.values())
    avg_path = float(np.mean(lengths))

# 小世界 σ：与 ER 随机图比 (近似)
p_er = (2 * e_giant) / (n_giant * (n_giant - 1)) if n_giant > 1 else 0
C_rand = p_er
L_rand = np.log(n_giant) / np.log(max(2, p_er * (n_giant - 1))) if p_er > 0 else float("nan")
sigma = (avg_clust / C_rand) / (avg_path / L_rand) if (C_rand > 0 and L_rand > 0 and avg_path > 0) else float("nan")

# k-shell
kshell_dict = nx.core_number(UG)
max_kshell = max(kshell_dict.values()) if kshell_dict else 0

# 三类 Agent 占比
labels_df = pd.read_csv(LABELS_PATH)
label_map = dict(zip(labels_df["author_id"], labels_df["label"]))
node_labels = pd.Series([label_map.get(n, "unknown") for n in G.nodes()],
                        index=list(G.nodes()))
label_dist = node_labels.value_counts(normalize=True).round(4).to_dict()
label_count = node_labels.value_counts().to_dict()

metrics = {
    "topic_id": TOPIC_ID,
    "topic_label": TOPIC_LABEL,
    "n_posts": int(len(t10_posts)),
    "n_unique_posters": int(t10_posts["author_id"].nunique()),
    "n_comments": int(len(t10_comments)),
    "n_nodes": int(n_nodes),
    "n_edges": int(n_edges),
    "density": round(density, 6),
    "avg_in_degree": round(avg_in_deg, 4),
    "avg_out_degree": round(avg_out_deg, 4),
    "giant_n_nodes": int(n_giant),
    "giant_n_edges": int(e_giant),
    "avg_clustering": round(avg_clust, 6),
    "avg_shortest_path": round(avg_path, 4) if not np.isnan(avg_path) else None,
    "small_world_sigma_approx": round(sigma, 4) if not np.isnan(sigma) else None,
    "max_kshell": int(max_kshell),
    "label_count": label_count,
    "label_ratio": label_dist,
}

print("\n  ===== 子网核心指标 =====")
for k, v in metrics.items():
    print(f"    {k}: {v}")

# ----------------------------------------------------------------------
# 产出文件
# ----------------------------------------------------------------------
print("\n[产出] 写入文件 ...")

# (1) c0_T10_seed_top20.md
seed_md = [f"# C0 种子材料 | {TOPIC_LABEL}\n",
           f"主题关键词: autonomy, freedom, human, agency, alignment, choice\n",
           f"Top 20 高赞帖子（作 C1 仿真种子贴）\n\n"]
for i, (_, r) in enumerate(top20.iterrows(), 1):
    seed_md.append(f"## #{i}  [score={int(r['net_score'])}  comments={int(r['comment_count'] or 0)}]\n")
    seed_md.append(f"- **id**: `{r['id']}`\n")
    seed_md.append(f"- **author**: `{r['author_id']}` ({r.get('author_name','')})\n")
    seed_md.append(f"- **submolt**: {r.get('submolt_display_name','')}\n")
    seed_md.append(f"- **title**: {str(r.get('title') or '')[:200]}\n")
    body = str(r.get('content') or '').strip().replace("\n", " ")[:600]
    seed_md.append(f"- **content**: {body}\n\n")
seed_path = OUT / "c0_T10_seed_top20.md"
seed_path.write_text("".join(seed_md), encoding="utf-8")
print(f"  ✓ {seed_path.name}")

# (2) c0_T10_personas.json
# 取子网 in-degree 前 200 的节点 + 标签，作为 Persona 模板
indeg = dict(G.in_degree(weight="weight"))
outdeg = dict(G.out_degree(weight="weight"))
persona_nodes = sorted(indeg.keys(), key=lambda x: indeg[x] + outdeg.get(x, 0), reverse=True)[:200]
personas = []
for n in persona_nodes:
    lbl = label_map.get(n, "unknown")
    personas.append({
        "author_id": n,
        "label": lbl,
        "in_strength": int(indeg.get(n, 0)),
        "out_strength": int(outdeg.get(n, 0)),
        "kshell": int(kshell_dict.get(n, 0)),
    })
persona_path = OUT / "c0_T10_personas.json"
persona_path.write_text(json.dumps(personas, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"  ✓ {persona_path.name} (n={len(personas)})")

# (3) c0_T10_subnet.gpickle
gp_path = OUT / "c0_T10_subnet.gpickle"
with open(gp_path, "wb") as f:
    pickle.dump(G, f)
print(f"  ✓ {gp_path.name}")

# (4) c0_T10_topology.csv
topo_df = pd.DataFrame([{k: (json.dumps(v, ensure_ascii=False) if isinstance(v, dict) else v)
                         for k, v in metrics.items()}])
topo_path = OUT / "c0_T10_topology.csv"
topo_df.to_csv(topo_path, index=False, encoding="utf-8-sig")
print(f"  ✓ {topo_path.name}")

# (5) c0_decision_report.txt
go = (n_nodes >= THRESHOLD_NODES) and (n_edges >= THRESHOLD_EDGES)
verdict = "🟢 GO（放行进入 C1 MiroFish 仿真）" if go else "🔴 NO-GO（需重选主题或扩大样本）"
report = f"""C0 决策报告 | {TOPIC_LABEL}
================================================================

【主题选择说明】
- 原计划: T15 「人机价值大讨论」
- 修正原因: T15 实际为单账号 karma 灌水（393 帖 / 仅 1 作者），无法支撑子网。
- 替换主题: T10 (autonomy / freedom / human / agency / alignment)
            语义上最贴近"人机价值大讨论"，且作者多样性强。

【数据规模】
- T10 帖子（采样）: {len(t10_posts):,} 条
- 独立发帖人      : {t10_posts['author_id'].nunique():,}
- T10 下评论       : {len(t10_comments):,} 条
- 独立评论人      : {t10_comments['author_id'].nunique():,}

【子网络拓扑】
- 节点数          : {n_nodes:,}
- 有向边数        : {n_edges:,}
- 密度            : {density:.6f}
- 平均入度        : {avg_in_deg:.4f}
- 平均出度        : {avg_out_deg:.4f}
- 最大连通子图    : 节点={n_giant:,}  边={e_giant:,}
- 平均聚类系数    : {avg_clust:.6f}
- 平均最短路径    : {avg_path:.4f}
- 小世界 σ (近似) : {sigma:.4f}
- 最大 k-shell    : {max_kshell}

【三类 Agent 占比】
- 自主型 autonomous       : {label_count.get('autonomous',0)}  ({label_dist.get('autonomous',0)*100:.2f}%)
- 操控型 human_controlled : {label_count.get('human_controlled',0)}  ({label_dist.get('human_controlled',0)*100:.2f}%)
- 中间型 mixed            : {label_count.get('mixed',0)}  ({label_dist.get('mixed',0)*100:.2f}%)
- 阈下 below_threshold    : {label_count.get('below_threshold',0)}  ({label_dist.get('below_threshold',0)*100:.2f}%)

【门槛检查】
- 节点 ≥ {THRESHOLD_NODES} ?  {'✓' if n_nodes>=THRESHOLD_NODES else '✗'}  (实际 {n_nodes})
- 边数 ≥ {THRESHOLD_EDGES} ?  {'✓' if n_edges>=THRESHOLD_EDGES else '✗'}  (实际 {n_edges})

【决策】
{verdict}
"""
report_path = OUT / "c0_decision_report.txt"
report_path.write_text(report, encoding="utf-8")
print(f"  ✓ {report_path.name}")

print("\n==== C0 执行完成 ====")
print(report)
