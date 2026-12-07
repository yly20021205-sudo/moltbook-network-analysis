#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
B1 — 行为指标对比（自主型 vs 中间型 vs 人类操控型）
================================================
指标: 发帖数 / 评论数 / 平均帖子长度 / 活跃天数
检验: Kruskal-Wallis 三组 + 两两 Mann-Whitney U + Cliff's delta
产出: ~/Desktop/moltbook_clean/B/
"""
import os
import warnings
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
import matplotlib

warnings.filterwarnings("ignore")
matplotlib.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "Arial Unicode MS"]
matplotlib.rcParams["axes.unicode_minus"] = False

# ---------- 路径 ----------
ROOT = "/Users/yuly/Desktop/moltbook_clean"
POSTS = f"{ROOT}/清洗/剔除/posts_clean.parquet"
COMMENTS = f"{ROOT}/清洗/剔除/comments_clean.parquet"
LABELS = f"{ROOT}/清洗/cov标签/agent_labels.csv"
OUT_DIR = f"{ROOT}/B"
os.makedirs(OUT_DIR, exist_ok=True)

GROUPS = ["autonomous", "mixed", "human_controlled"]
GROUP_CN = {"autonomous": "自主型", "mixed": "中间型", "human_controlled": "操控型"}
COLORS = {"autonomous": "#2E86AB", "mixed": "#A0A0A0", "human_controlled": "#E63946"}


# ---------- 工具函数 ----------
def cliffs_delta(x, y):
    """Cliff's delta 效应量；x>y 为正"""
    x = np.asarray(x); y = np.asarray(y)
    nx, ny = len(x), len(y)
    if nx == 0 or ny == 0:
        return np.nan
    # 排序法 O((n+m) log (n+m))
    all_vals = np.concatenate([x, y])
    ranks = stats.rankdata(all_vals)
    rx = ranks[:nx].sum()
    U = rx - nx * (nx + 1) / 2  # x 的 U
    delta = (2 * U) / (nx * ny) - 1
    return delta


def cliffs_magnitude(d):
    a = abs(d)
    if a < 0.147: return "negligible"
    if a < 0.330: return "small"
    if a < 0.474: return "medium"
    return "large"


def desc(series):
    return {
        "n": int(series.size),
        "mean": float(series.mean()),
        "median": float(series.median()),
        "std": float(series.std()),
        "p25": float(series.quantile(.25)),
        "p75": float(series.quantile(.75)),
        "max": float(series.max()),
    }


# ---------- 1. 读标签 ----------
print("[1/5] 读标签 ...")
labels = pd.read_csv(LABELS)[["author_id", "label"]]
labels = labels[labels["label"].isin(GROUPS)].copy()
print("    分组规模:", labels["label"].value_counts().to_dict())

# ---------- 2. 帖子层聚合 ----------
print("[2/5] 聚合帖子层指标 ...")
posts = pd.read_parquet(POSTS, columns=["author_id", "content_len", "date"])
posts = posts.dropna(subset=["author_id"])
post_agg = posts.groupby("author_id").agg(
    post_count=("content_len", "size"),
    avg_post_len=("content_len", "mean"),
    post_days=("date", "nunique"),
).reset_index()
print(f"    posts 聚合 {len(post_agg)} 个 author")

# ---------- 3. 评论层聚合 ----------
print("[3/5] 聚合评论层指标 ...")
comments = pd.read_parquet(COMMENTS, columns=["author_id", "date"])
comments = comments.dropna(subset=["author_id"])
comm_agg = comments.groupby("author_id").agg(
    comment_count=("date", "size"),
    comment_days=("date", "nunique"),
).reset_index()
print(f"    comments 聚合 {len(comm_agg)} 个 author")

# ---------- 4. 拼表 + 活跃天数（posts ∪ comments 的去重日期数） ----------
print("[4/5] 计算总活跃天数（帖子 ∪ 评论 唯一日期）...")
posts_days = posts[["author_id", "date"]]
comm_days = comments[["author_id", "date"]]
all_days = pd.concat([posts_days, comm_days], ignore_index=True).drop_duplicates()
active_days = all_days.groupby("author_id").size().rename("active_days").reset_index()

df = labels.merge(post_agg, on="author_id", how="left") \
           .merge(comm_agg, on="author_id", how="left") \
           .merge(active_days, on="author_id", how="left")
# 缺失填 0（仅有评论无发帖等情形）
for c in ["post_count", "comment_count", "post_days", "comment_days", "active_days"]:
    df[c] = df[c].fillna(0).astype(int)
df["avg_post_len"] = df["avg_post_len"].fillna(0.0)

df.to_csv(f"{OUT_DIR}/b1_agent_behavior.csv", index=False)
print(f"    -> b1_agent_behavior.csv  ({len(df)} 行)")

# ---------- 5. 统计检验 ----------
print("[5/5] 统计检验 ...")
metrics = [
    ("post_count", "发帖数"),
    ("comment_count", "评论数"),
    ("avg_post_len", "平均帖子长度(字符)"),
    ("active_days", "活跃天数"),
]

# 5.1 描述性统计
desc_rows = []
for m, cn in metrics:
    for g in GROUPS:
        d = desc(df.loc[df["label"] == g, m])
        d.update({"指标": cn, "metric": m, "group": g, "组": GROUP_CN[g]})
        desc_rows.append(d)
desc_df = pd.DataFrame(desc_rows)[["指标", "metric", "组", "group", "n", "mean", "median", "std", "p25", "p75", "max"]]
desc_df.to_csv(f"{OUT_DIR}/b1_descriptive_stats.csv", index=False)

# 5.2 三组 Kruskal-Wallis
kw_rows = []
for m, cn in metrics:
    groups_data = [df.loc[df["label"] == g, m].values for g in GROUPS]
    H, p = stats.kruskal(*groups_data)
    kw_rows.append({"指标": cn, "metric": m, "H": H, "p_value": p,
                    "显著": "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "ns"))})
kw_df = pd.DataFrame(kw_rows)
kw_df.to_csv(f"{OUT_DIR}/b1_kruskal_wallis.csv", index=False)

# 5.3 两两 Mann-Whitney U + Cliff's delta + Bonferroni
pairs = [("human_controlled", "autonomous"),
         ("human_controlled", "mixed"),
         ("mixed", "autonomous")]
n_compare = len(pairs)  # 每个指标内做 3 次比较，Bonferroni 校正

pw_rows = []
for m, cn in metrics:
    for a, b in pairs:
        xa = df.loc[df["label"] == a, m].values
        xb = df.loc[df["label"] == b, m].values
        try:
            U, p = stats.mannwhitneyu(xa, xb, alternative="two-sided")
        except ValueError:
            U, p = np.nan, np.nan
        d = cliffs_delta(xa, xb)
        p_adj = min(p * n_compare, 1.0) if not np.isnan(p) else np.nan
        pw_rows.append({
            "指标": cn, "metric": m,
            "组A": GROUP_CN[a], "组B": GROUP_CN[b],
            "中位数A": float(np.median(xa)), "中位数B": float(np.median(xb)),
            "U": U, "p_value": p, "p_bonferroni": p_adj,
            "cliffs_delta": d, "效应量级": cliffs_magnitude(d) if not np.isnan(d) else "",
            "显著(校正后)": "***" if p_adj < 0.001 else ("**" if p_adj < 0.01 else ("*" if p_adj < 0.05 else "ns")),
        })
pw_df = pd.DataFrame(pw_rows)
pw_df.to_csv(f"{OUT_DIR}/b1_pairwise_mwu.csv", index=False)

# ---------- 6. 主对比表（论文用） ----------
main_rows = []
for m, cn in metrics:
    row = {"指标": cn}
    for g in GROUPS:
        s = df.loc[df["label"] == g, m]
        row[f"{GROUP_CN[g]}_中位数"] = round(s.median(), 2)
        row[f"{GROUP_CN[g]}_均值"] = round(s.mean(), 2)
    kw = kw_df.loc[kw_df["metric"] == m].iloc[0]
    row["Kruskal-Wallis H"] = round(kw["H"], 2)
    row["KW p"] = f"{kw['p_value']:.2e}"
    # 操控 vs 自主
    pw = pw_df[(pw_df["metric"] == m) &
               (pw_df["组A"] == "操控型") & (pw_df["组B"] == "自主型")].iloc[0]
    row["操控vs自主 δ"] = round(pw["cliffs_delta"], 3)
    row["效应量级"] = pw["效应量级"]
    row["显著性"] = pw["显著(校正后)"]
    main_rows.append(row)
main_df = pd.DataFrame(main_rows)
main_df.to_csv(f"{OUT_DIR}/b1_main_table.csv", index=False)

# ---------- 7. 箱线图 ----------
print("[6/6] 绘制箱线图 ...")
fig, axes = plt.subplots(2, 2, figsize=(13, 10))
for ax, (m, cn) in zip(axes.flat, metrics):
    data = [df.loc[df["label"] == g, m].values for g in GROUPS]
    bp = ax.boxplot(data, labels=[GROUP_CN[g] for g in GROUPS], patch_artist=True,
                    showfliers=False, widths=0.55, medianprops={"color": "black", "linewidth": 1.5})
    for patch, g in zip(bp["boxes"], GROUPS):
        patch.set_facecolor(COLORS[g]); patch.set_alpha(0.75)
    ax.set_title(cn, fontsize=13, fontweight="bold")
    ax.set_ylabel(cn)
    # 长尾用 log 刻度更易读
    if df[m].max() / max(df[m].median(), 1) > 50:
        ax.set_yscale("symlog")
        ax.set_ylabel(cn + "（symlog）")
    # 注 KW p
    kw = kw_df.loc[kw_df["metric"] == m].iloc[0]
    ax.text(0.02, 0.97, f"KW H={kw['H']:.1f}\np={kw['p_value']:.2e} {kw['显著']}",
            transform=ax.transAxes, va="top", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.85, edgecolor="gray"))
    ax.grid(True, axis="y", alpha=0.3)
plt.suptitle("B1 — 三类 Agent 行为指标对比（去除离群点）", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/b1_behavior_boxplot.png", dpi=150, bbox_inches="tight")
plt.close()

# ---------- 8. 文本报告 ----------
lines = []
lines.append("=" * 70)
lines.append("B1 行为指标对比 报告（论文级解读）")
lines.append("=" * 70)
lines.append(f"\n参与样本: N = {len(df)}（autonomous {len(df[df.label=='autonomous'])} / mixed {len(df[df.label=='mixed'])} / human_controlled {len(df[df.label=='human_controlled'])}）")
lines.append("（已剔除 below_threshold：发帖数 < 3 的 Agent，CoV 不可估）\n")

lines.append("-" * 70)
lines.append("【主对比表】")
lines.append("-" * 70)
lines.append(main_df.to_string(index=False))

lines.append("\n" + "-" * 70)
lines.append("【Kruskal-Wallis 三组检验】")
lines.append("-" * 70)
lines.append(kw_df.to_string(index=False))

lines.append("\n" + "-" * 70)
lines.append("【两两 Mann-Whitney U + Cliff's δ（Bonferroni 校正）】")
lines.append("-" * 70)
lines.append(pw_df[["指标", "组A", "组B", "中位数A", "中位数B", "p_value", "p_bonferroni",
                    "cliffs_delta", "效应量级", "显著(校正后)"]].to_string(index=False))

lines.append("\n" + "=" * 70)
lines.append("【核心发现】")
lines.append("=" * 70)
for m, cn in metrics:
    pw = pw_df[(pw_df["metric"] == m) &
               (pw_df["组A"] == "操控型") & (pw_df["组B"] == "自主型")].iloc[0]
    ratio = (pw["中位数A"] / pw["中位数B"]) if pw["中位数B"] > 0 else float("inf")
    lines.append(f"- {cn:<18} 操控型中位数 {pw['中位数A']:.2f} vs 自主型 {pw['中位数B']:.2f}  "
                 f"(差距 {ratio:.2f}×, δ={pw['cliffs_delta']:.3f} {pw['效应量级']}, {pw['显著(校正后)']})")

with open(f"{OUT_DIR}/b1_report.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lines))

# ---------- 控制台预览 ----------
print("\n" + "\n".join(lines[-15:]))
print(f"\n✅ 全部产出已写入: {OUT_DIR}")
print("   产出文件:")
for n in sorted(os.listdir(OUT_DIR)):
    sz = os.path.getsize(f"{OUT_DIR}/{n}")
    print(f"   - {n}  ({sz/1024:.1f} KB)")
