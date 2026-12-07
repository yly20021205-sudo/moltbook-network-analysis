#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
B2 — 网络位置差异（自主型 vs 中间型 vs 操控型）
================================================
直接复用 A3/A4 产出，做严格统计检验：
  1) 4 种中心性  → Kruskal-Wallis + 两两 MWU + Cliff's δ
  2) k-shell 深度 → KW + 两两 MWU + δ
  3) 类型 × 社区  → 卡方 + Cramér's V + 标准化残差
产出: ~/Desktop/moltbook_clean/B/B2/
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
A3_FILE = f"{ROOT}/A/A3/a3_node_centralities.csv"
A4_FILE = f"{ROOT}/A/A4/a4_node_communities.csv"
A1_KSHELL = f"{ROOT}/A/A1/a1_node_kshell.csv"
LABELS = f"{ROOT}/清洗/cov标签/agent_labels.csv"
OUT = f"{ROOT}/B/B2"
os.makedirs(OUT, exist_ok=True)

GROUPS = ["autonomous", "mixed", "human_controlled"]
GROUP_CN = {"autonomous": "自主型", "mixed": "中间型", "human_controlled": "操控型"}
COLORS = {"autonomous": "#2E86AB", "mixed": "#A0A0A0", "human_controlled": "#E63946"}


def cliffs_delta(x, y):
    x = np.asarray(x); y = np.asarray(y)
    nx, ny = len(x), len(y)
    if nx == 0 or ny == 0: return np.nan
    all_vals = np.concatenate([x, y])
    ranks = stats.rankdata(all_vals)
    rx = ranks[:nx].sum()
    U = rx - nx * (nx + 1) / 2
    return (2 * U) / (nx * ny) - 1

def cliffs_magnitude(d):
    a = abs(d)
    if a < 0.147: return "negligible"
    if a < 0.330: return "small"
    if a < 0.474: return "medium"
    return "large"

def sig_mark(p):
    if np.isnan(p): return ""
    if p < 0.001: return "***"
    if p < 0.01: return "**"
    if p < 0.05: return "*"
    return "ns"


# ===================================================================
# 1. 读数据 + 拼装
# ===================================================================
print("[1/5] 读 A3 / A4 / A1 / 标签 ...")
a3 = pd.read_csv(A3_FILE)
a4 = pd.read_csv(A4_FILE)[["agent", "community_id"]]
ks = pd.read_csv(A1_KSHELL).rename(columns={"author_id": "agent"})
labels = pd.read_csv(LABELS)[["author_id", "label"]].rename(columns={"author_id": "agent"})

# 以 a3 为主表（已含 4 中心性 + label + k_shell）
df = a3.merge(a4, on="agent", how="left").merge(labels, on="agent", how="left", suffixes=("", "_lbl"))
# label 优先用 a3 自带；若缺，则用 labels 文件
if "label_lbl" in df.columns:
    df["label"] = df["label"].fillna(df["label_lbl"])
    df = df.drop(columns=["label_lbl"])

# 仅保留 3 类有效样本
df = df[df["label"].isin(GROUPS)].copy()
print("    有效样本: ", df["label"].value_counts().to_dict())
print("    字段:", list(df.columns))


# ===================================================================
# 2. 中心性差异（4 中心性 × 3 类型）
# ===================================================================
print("[2/5] 中心性差异检验 ...")
cent_metrics = [
    ("in_degree_centrality", "入度中心性"),
    ("out_degree_centrality", "出度中心性"),
    ("betweenness", "介数中心性"),
    ("pagerank", "PageRank"),
]

# 2.1 KW
kw_rows = []
for m, cn in cent_metrics:
    gd = [df.loc[df["label"] == g, m].dropna().values for g in GROUPS]
    H, p = stats.kruskal(*gd)
    kw_rows.append({"指标": cn, "metric": m, "H": H, "p_value": p, "显著": sig_mark(p)})
kw_df = pd.DataFrame(kw_rows)
kw_df.to_csv(f"{OUT}/b2_centrality_kruskal.csv", index=False)

# 2.2 两两 MWU + δ + Bonferroni
pairs = [("human_controlled", "autonomous"),
         ("human_controlled", "mixed"),
         ("mixed", "autonomous")]
n_compare = len(pairs)

pw_rows = []
for m, cn in cent_metrics:
    for a, b in pairs:
        xa = df.loc[df["label"] == a, m].dropna().values
        xb = df.loc[df["label"] == b, m].dropna().values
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
            "cliffs_delta": d, "效应量级": cliffs_magnitude(d),
            "显著(校正后)": sig_mark(p_adj),
        })
pw_df = pd.DataFrame(pw_rows)
pw_df.to_csv(f"{OUT}/b2_centrality_pairwise.csv", index=False)


# ===================================================================
# 3. k-shell 差异
# ===================================================================
print("[3/5] k-shell 差异检验 ...")
ks_metric = "k_shell"
ks_kw_rows = []
gd = [df.loc[df["label"] == g, ks_metric].dropna().values for g in GROUPS]
H, p = stats.kruskal(*gd)
ks_kw_rows.append({"指标": "k-shell 深度", "metric": ks_metric, "H": H, "p_value": p, "显著": sig_mark(p)})

ks_pw_rows = []
for a, b in pairs:
    xa = df.loc[df["label"] == a, ks_metric].dropna().values
    xb = df.loc[df["label"] == b, ks_metric].dropna().values
    U, p = stats.mannwhitneyu(xa, xb, alternative="two-sided")
    d = cliffs_delta(xa, xb)
    p_adj = min(p * n_compare, 1.0)
    ks_pw_rows.append({
        "指标": "k-shell 深度", "组A": GROUP_CN[a], "组B": GROUP_CN[b],
        "中位数A": float(np.median(xa)), "中位数B": float(np.median(xb)),
        "p_value": p, "p_bonferroni": p_adj,
        "cliffs_delta": d, "效应量级": cliffs_magnitude(d),
        "显著(校正后)": sig_mark(p_adj),
    })
ks_kw_df = pd.DataFrame(ks_kw_rows)
ks_pw_df = pd.DataFrame(ks_pw_rows)
ks_kw_df.to_csv(f"{OUT}/b2_kshell_kruskal.csv", index=False)
ks_pw_df.to_csv(f"{OUT}/b2_kshell_pairwise.csv", index=False)


# ===================================================================
# 4. 类型 × 社区 卡方检验（Top 10 社区，其余合并为 "其他"）
# ===================================================================
print("[4/5] 类型 × 社区 卡方检验 ...")
# 取 community_id 非空的样本
cdf = df.dropna(subset=["community_id"]).copy()
cdf["community_id"] = cdf["community_id"].astype(int)

TOP_K = 10
top_comm = cdf["community_id"].value_counts().head(TOP_K).index.tolist()
cdf["comm_grp"] = cdf["community_id"].apply(lambda x: x if x in top_comm else -1)

# 列联表（行=label，列=comm_grp）
ct = pd.crosstab(cdf["label"], cdf["comm_grp"])
ct = ct.reindex(GROUPS)
# 按 Top 顺序 + 其他列排在末尾
ordered_cols = top_comm + ([-1] if -1 in ct.columns else [])
ct = ct[ordered_cols].rename(columns={-1: "其他"})
ct.to_csv(f"{OUT}/b2_label_community_crosstab.csv")

# 卡方
chi2, p_chi, dof, expected = stats.chi2_contingency(ct.values)
n = ct.values.sum()
cramer_v = np.sqrt(chi2 / (n * (min(ct.shape) - 1)))

# 标准化残差 (observed - expected) / sqrt(expected)
std_res = (ct.values - expected) / np.sqrt(expected)
res_df = pd.DataFrame(std_res, index=ct.index, columns=ct.columns)
res_df.to_csv(f"{OUT}/b2_label_community_std_residuals.csv")

# 行内占比（每个社区中三类 Agent 的比例）
prop = ct.div(ct.sum(axis=0), axis=1) * 100
prop.to_csv(f"{OUT}/b2_label_community_pct.csv")

chi_summary = pd.DataFrame([{
    "卡方 χ²": chi2,
    "自由度 df": dof,
    "p_value": p_chi,
    "Cramér's V": cramer_v,
    "样本量 N": int(n),
    "显著性": sig_mark(p_chi),
}])
chi_summary.to_csv(f"{OUT}/b2_chi2_summary.csv", index=False)


# ===================================================================
# 5. 绘图：中心性 + k-shell 箱线图 + 残差热力图
# ===================================================================
print("[5/5] 绘图 ...")

# 5.1 中心性 + k-shell 5 子图箱线图
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
axes = axes.flatten()
plot_metrics = cent_metrics + [(ks_metric, "k-shell 深度")]
for ax, (m, cn) in zip(axes, plot_metrics):
    data = [df.loc[df["label"] == g, m].dropna().values for g in GROUPS]
    bp = ax.boxplot(data, labels=[GROUP_CN[g] for g in GROUPS], patch_artist=True,
                    showfliers=False, widths=0.55,
                    medianprops={"color": "black", "linewidth": 1.5})
    for patch, g in zip(bp["boxes"], GROUPS):
        patch.set_facecolor(COLORS[g]); patch.set_alpha(0.75)
    ax.set_title(cn, fontsize=12, fontweight="bold")
    ax.set_ylabel(cn)
    if m != "k_shell":  # 中心性是小数，用 log 更清晰
        ax.set_yscale("symlog", linthresh=1e-7)
    # 注 KW p
    if m == ks_metric:
        kw_row = ks_kw_df.iloc[0]
    else:
        kw_row = kw_df[kw_df["metric"] == m].iloc[0]
    ax.text(0.02, 0.97, f"KW H={kw_row['H']:.1f}\np={kw_row['p_value']:.2e} {kw_row['显著']}",
            transform=ax.transAxes, va="top", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.85, edgecolor="gray"))
    ax.grid(True, axis="y", alpha=0.3)
# 第 6 个子图留空 → 标注核心结论
axes[5].axis("off")
axes[5].text(0.05, 0.95, "B2 核心发现 (操控型 vs 自主型)",
             transform=axes[5].transAxes, fontsize=12, fontweight="bold", va="top")
y = 0.85
for m, cn in plot_metrics:
    if m == ks_metric:
        row = ks_pw_df[(ks_pw_df["组A"] == "操控型") & (ks_pw_df["组B"] == "自主型")].iloc[0]
    else:
        row = pw_df[(pw_df["metric"] == m) &
                    (pw_df["组A"] == "操控型") & (pw_df["组B"] == "自主型")].iloc[0]
    txt = f"• {cn}: δ={row['cliffs_delta']:.3f} ({row['效应量级']}) {row['显著(校正后)']}"
    axes[5].text(0.05, y, txt, transform=axes[5].transAxes, fontsize=10, va="top")
    y -= 0.1
axes[5].text(0.05, y - 0.05,
             f"\nχ²(类型×社区)={chi2:.1f}  p={p_chi:.2e}  Cramér's V={cramer_v:.3f}",
             transform=axes[5].transAxes, fontsize=10, va="top",
             color="#E63946", fontweight="bold")

plt.suptitle("B2 — 三类 Agent 网络位置差异", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{OUT}/b2_position_boxplot.png", dpi=150, bbox_inches="tight")
plt.close()

# 5.2 类型 × 社区 标准化残差热力图
fig, axes = plt.subplots(1, 2, figsize=(15, 4.5))

# 左：行内占比堆叠条形（每个社区 100%，按类型颜色分层）
prop_T = prop.T  # 行=社区，列=label
bottom = np.zeros(len(prop_T))
x = np.arange(len(prop_T))
for g in GROUPS:
    axes[0].bar(x, prop_T[g].values, bottom=bottom, label=GROUP_CN[g],
                color=COLORS[g], alpha=0.85, edgecolor="white")
    bottom += prop_T[g].values
axes[0].set_xticks(x)
axes[0].set_xticklabels([str(c) for c in prop_T.index], rotation=0)
axes[0].set_xlabel("社区编号 (Top 10 + 其他)")
axes[0].set_ylabel("百分比 (%)")
axes[0].set_title("社区内三类 Agent 占比", fontweight="bold")
axes[0].legend(loc="upper right", fontsize=9)
axes[0].grid(True, axis="y", alpha=0.3)
axes[0].set_ylim(0, 100)

# 右：标准化残差热力图
res_disp = res_df.rename(index=GROUP_CN)
im = axes[1].imshow(res_disp.values, cmap="RdBu_r", aspect="auto",
                    vmin=-max(abs(res_disp.values.min()), res_disp.values.max()),
                    vmax=max(abs(res_disp.values.min()), res_disp.values.max()))
axes[1].set_xticks(range(len(res_disp.columns)))
axes[1].set_xticklabels([str(c) for c in res_disp.columns], rotation=0)
axes[1].set_yticks(range(len(res_disp.index)))
axes[1].set_yticklabels(res_disp.index)
axes[1].set_xlabel("社区编号")
axes[1].set_title(f"标准化残差 (>|2| 显著)  χ²={chi2:.1f}, V={cramer_v:.3f}", fontweight="bold")
for i in range(res_disp.shape[0]):
    for j in range(res_disp.shape[1]):
        v = res_disp.values[i, j]
        axes[1].text(j, i, f"{v:.1f}", ha="center", va="center",
                     color="white" if abs(v) > 4 else "black", fontsize=9)
plt.colorbar(im, ax=axes[1], shrink=0.8, label="标准化残差")
plt.suptitle("B2 — 类型 × 社区 关联", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{OUT}/b2_label_community_heatmap.png", dpi=150, bbox_inches="tight")
plt.close()


# ===================================================================
# 6. 主对比表 + 文字报告
# ===================================================================
main_rows = []
for m, cn in plot_metrics:
    row = {"指标": cn}
    for g in GROUPS:
        s = df.loc[df["label"] == g, m].dropna()
        row[f"{GROUP_CN[g]}_中位数"] = f"{s.median():.3e}" if (m != ks_metric) else f"{s.median():.0f}"
    if m == ks_metric:
        kwr = ks_kw_df.iloc[0]
        pwr = ks_pw_df[(ks_pw_df["组A"] == "操控型") & (ks_pw_df["组B"] == "自主型")].iloc[0]
    else:
        kwr = kw_df[kw_df["metric"] == m].iloc[0]
        pwr = pw_df[(pw_df["metric"] == m) &
                    (pw_df["组A"] == "操控型") & (pw_df["组B"] == "自主型")].iloc[0]
    row["KW H"] = round(kwr["H"], 2)
    row["KW p"] = f"{kwr['p_value']:.2e}"
    row["操控vs自主 δ"] = round(pwr["cliffs_delta"], 3)
    row["效应量级"] = pwr["效应量级"]
    row["显著性"] = pwr["显著(校正后)"]
    main_rows.append(row)
main_df = pd.DataFrame(main_rows)
main_df.to_csv(f"{OUT}/b2_main_table.csv", index=False)

lines = []
lines.append("=" * 72)
lines.append("B2 网络位置差异 报告")
lines.append("=" * 72)
lines.append(f"\n样本: N={len(df)}（autonomous {len(df[df.label=='autonomous'])} / "
             f"mixed {len(df[df.label=='mixed'])} / human_controlled {len(df[df.label=='human_controlled'])}）\n")

lines.append("-" * 72)
lines.append("【主对比表】中心性 + k-shell（KW + 操控vs自主 δ）")
lines.append("-" * 72)
lines.append(main_df.to_string(index=False))

lines.append("\n" + "-" * 72)
lines.append("【中心性 — 两两 MWU + Cliff's δ（Bonferroni 校正）】")
lines.append("-" * 72)
lines.append(pw_df[["指标", "组A", "组B", "中位数A", "中位数B", "p_bonferroni", "cliffs_delta", "效应量级", "显著(校正后)"]]
             .to_string(index=False))

lines.append("\n" + "-" * 72)
lines.append("【k-shell — 两两 MWU + Cliff's δ】")
lines.append("-" * 72)
lines.append(ks_pw_df[["组A", "组B", "中位数A", "中位数B", "p_bonferroni", "cliffs_delta", "效应量级", "显著(校正后)"]]
             .to_string(index=False))

lines.append("\n" + "-" * 72)
lines.append("【类型 × 社区 卡方】")
lines.append("-" * 72)
lines.append(chi_summary.to_string(index=False))

lines.append("\n社区内三类 Agent 占比 (%):")
lines.append(prop.round(1).to_string())

lines.append("\n标准化残差（>|2| 显著偏离独立假设；正=过度代表，负=不足代表）:")
lines.append(res_df.round(2).to_string())

lines.append("\n" + "=" * 72)
lines.append("【核心发现】")
lines.append("=" * 72)
for m, cn in plot_metrics:
    if m == ks_metric:
        row = ks_pw_df[(ks_pw_df["组A"] == "操控型") & (ks_pw_df["组B"] == "自主型")].iloc[0]
    else:
        row = pw_df[(pw_df["metric"] == m) &
                    (pw_df["组A"] == "操控型") & (pw_df["组B"] == "自主型")].iloc[0]
    a, b = row["中位数A"], row["中位数B"]
    ratio = (a / b) if b > 0 else float("inf")
    lines.append(f"- {cn:<14} 操控型 {a:.3e} vs 自主型 {b:.3e}  "
                 f"({ratio:.2f}×, δ={row['cliffs_delta']:.3f} {row['效应量级']}, {row['显著(校正后)']})")
lines.append(f"\n- 社区结构: χ²={chi2:.1f}, df={dof}, p={p_chi:.2e}, Cramér's V={cramer_v:.3f}")
lines.append("  → 类型与社区归属显著关联，标准化残差 >|2| 的格子见上表与热力图。")

with open(f"{OUT}/b2_report.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lines))

print("\n" + "\n".join(lines[-18:]))
print(f"\n✅ 全部产出已写入: {OUT}")
print("   产出文件:")
for n in sorted(os.listdir(OUT)):
    sz = os.path.getsize(f"{OUT}/{n}")
    print(f"   - {n}  ({sz/1024:.1f} KB)")
