"""
步骤 0.3 — CoV 时间指纹分类(修复版,严格复刻 Li 2026)
==========================================================
依据:
  Li N. (2026). The Moltbook Illusion. arXiv:2602.07432

复刻 Li 的关键参数:
  1. 仅使用 inter-POST intervals(不合并评论)
     —— 因为 OpenClaw 心跳周期控制的是主动发帖,
        评论是被动响应,合并会冲淡自主型 Agent 的规律性。
  2. 最低活动门槛: 发帖数 ≥ 3
  3. 五段分类(Li 论文 Methods 节):
        VERY_REGULAR    CoV < 0.3
        REGULAR         0.3 ≤ CoV < 0.5
        MIXED           0.5 ≤ CoV < 1.0
        IRREGULAR       1.0 ≤ CoV < 2.0
        VERY_IRREGULAR  CoV ≥ 2.0
  4. 二分汇总(用于 B 块对比):
        autonomous       (CoV < 0.5)  ← VERY_REGULAR + REGULAR
        human_controlled (CoV > 1.0)  ← IRREGULAR + VERY_IRREGULAR
        mixed            (0.5 ≤ CoV ≤ 1.0)

输出:
  1) agent_labels.csv     —— 每个 Agent 的 CoV、5 段标签、二分标签
  2) cov_distribution.png —— CoV 分布直方图(线性 + log)
  3) cov_report.txt       —— 文字统计报告
"""

import os
import datetime as dt
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib

# 中文字体
matplotlib.rcParams['font.sans-serif'] = [
    'PingFang SC', 'Heiti SC', 'Hiragino Sans GB',
    'Arial Unicode MS', 'STHeiti', 'sans-serif'
]
matplotlib.rcParams['axes.unicode_minus'] = False

DATA_DIR = "/Users/yuly/Desktop/moltbook_clean"
OUT_DIR = "/Users/yuly/Desktop/moltbook_clean"
FIG_DIR = os.path.join(OUT_DIR, "figs")
os.makedirs(FIG_DIR, exist_ok=True)

# ===== 参数(严格复刻 Li 2026) =====
MIN_POSTS = 3                       # Li: 至少发过 3 篇帖
THRESH_VERY_REGULAR = 0.3
THRESH_REGULAR_UPPER = 0.5          # 自主型上限
THRESH_HUMAN_LOWER = 1.0            # 操控型下限
THRESH_VERY_IRREGULAR = 2.0


def log(msg: str) -> None:
    print(msg, flush=True)


def classify_5(cov: float) -> str:
    if cov < THRESH_VERY_REGULAR:
        return "VERY_REGULAR"
    if cov < THRESH_REGULAR_UPPER:
        return "REGULAR"
    if cov < THRESH_HUMAN_LOWER:
        return "MIXED"
    if cov < THRESH_VERY_IRREGULAR:
        return "IRREGULAR"
    return "VERY_IRREGULAR"


def classify_2(cov: float) -> str:
    if cov < THRESH_REGULAR_UPPER:        # < 0.5
        return "autonomous"
    if cov > THRESH_HUMAN_LOWER:          # > 1.0
        return "human_controlled"
    return "mixed"


def main() -> None:
    log("=" * 60)
    log(f"步骤 0.3 CoV 时间指纹分类(修复版) 开始时间: {dt.datetime.now()}")
    log("=" * 60)

    # ---------- 1. 加载帖子数据(仅帖子,不合并评论) ----------
    log("\n【1】加载清洗后的帖子数据(仅帖子,严格按 Li 方法)")
    log("-" * 60)
    posts = pd.read_parquet(
        os.path.join(DATA_DIR, "posts_clean.parquet"),
        columns=["author_id", "created_at"],
    )
    posts["created_at"] = pd.to_datetime(posts["created_at"], utc=True)
    posts = posts.dropna(subset=["author_id", "created_at"])
    log(f"  帖子总数: {len(posts):,}")
    log(f"  唯一作者数: {posts['author_id'].nunique():,}")

    # ---------- 2. 统计每个作者的发帖数 ----------
    log("\n【2】统计每个作者的发帖数")
    log("-" * 60)
    counts = posts.groupby("author_id").size().rename("post_count")
    log(f"  发帖数 ≥ {MIN_POSTS} 的作者数: "
        f"{(counts >= MIN_POSTS).sum():,} / {len(counts):,}")
    log(f"  发帖数分布: 中位数={counts.median():.0f} 均值={counts.mean():.1f} "
        f"max={counts.max():,}")

    qualified_authors = counts[counts >= MIN_POSTS].index
    qualified_posts = posts[posts["author_id"].isin(qualified_authors)].copy()
    log(f"  参与 CoV 计算的帖子数: {len(qualified_posts):,}")

    # ---------- 3. 计算每个作者的 CoV ----------
    log("\n【3】计算每个作者的发帖间隔 CoV")
    log("-" * 60)

    qualified_posts = qualified_posts.sort_values(["author_id", "created_at"])

    def cov_of(group: pd.DataFrame) -> float:
        ts = group["created_at"].values.astype("datetime64[s]").astype("int64")
        if len(ts) < 2:
            return np.nan
        deltas = np.diff(ts)
        m = deltas.mean()
        if m == 0:
            return np.nan
        return float(deltas.std() / m)

    log("  开始按 Agent 计算 CoV...")
    cov_series = qualified_posts.groupby("author_id").apply(
        cov_of, include_groups=False
    )
    cov_series = cov_series.dropna().rename("cov")
    log(f"  成功计算 CoV 的 Agent 数: {len(cov_series):,}")
    log(f"  CoV 描述统计:")
    log(f"    min:    {cov_series.min():.3f}")
    log(f"    25%:    {cov_series.quantile(0.25):.3f}")
    log(f"    median: {cov_series.median():.3f}")
    log(f"    mean:   {cov_series.mean():.3f}")
    log(f"    75%:    {cov_series.quantile(0.75):.3f}")
    log(f"    95%:    {cov_series.quantile(0.95):.3f}")
    log(f"    max:    {cov_series.max():.3f}")

    # ---------- 4. 5 段分类 + 2 段二分 ----------
    log("\n【4】五段分类(Li 标准)与二分汇总")
    log("-" * 60)

    label_df = (cov_series.to_frame()
                .join(counts.rename("post_count"), how="left")
                .reset_index())
    label_df["category_5"] = label_df["cov"].map(classify_5)
    label_df["label"] = label_df["cov"].map(classify_2)

    total = len(label_df)

    # 五段
    log("  ► 五段分类(Li 论文 Methods):")
    cats_order = ["VERY_REGULAR", "REGULAR", "MIXED", "IRREGULAR", "VERY_IRREGULAR"]
    cat_counts = label_df["category_5"].value_counts()
    for c in cats_order:
        n = cat_counts.get(c, 0)
        log(f"    {c:18s}: {n:6,} ({n/total*100:5.2f}%)")

    # 二分
    log("\n  ► 二分汇总(用于 B 块对比):")
    bin_counts = label_df["label"].value_counts()
    for k in ("autonomous", "mixed", "human_controlled"):
        n = bin_counts.get(k, 0)
        log(f"    {k:18s}: {n:6,} ({n/total*100:5.2f}%)")

    log("\n  ► 与 Li (2026) 报告对比:")
    log("    Li 报告:   自主 15.3%(CoV<0.5)  /  操控 54.8%(CoV>1.0)")
    log(f"    本次结果: 自主 {bin_counts.get('autonomous', 0)/total*100:.2f}%  "
        f"/  操控 {bin_counts.get('human_controlled', 0)/total*100:.2f}%")

    # ---------- 5. 合并所有作者(含未达门槛者) ----------
    log("\n【5】合并所有作者(含未达 ≥3 门槛者)")
    log("-" * 60)
    all_agents = (counts.to_frame()
                  .reset_index()
                  .merge(label_df[["author_id", "cov", "category_5", "label"]],
                         on="author_id", how="left"))
    all_agents["category_5"] = all_agents["category_5"].fillna("below_threshold")
    all_agents["label"] = all_agents["label"].fillna("below_threshold")

    log(f"  全平台 Agent 总数: {len(all_agents):,}")
    log(f"  二分标签全平台占比:")
    for k, v in all_agents["label"].value_counts().items():
        log(f"    {k:18s}: {v:6,} ({v/len(all_agents)*100:5.2f}%)")

    out_csv = os.path.join(OUT_DIR, "agent_labels.csv")
    all_agents.to_csv(out_csv, index=False)
    log(f"\n  ➜ 已保存到: {out_csv}")

    # ---------- 6. 绘图:CoV 分布 ----------
    log("\n【6】绘制 CoV 分布直方图")
    log("-" * 60)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 左图:线性坐标(裁掉极端值,避免 bin 被极少数 outlier 拉伸)
    ax = axes[0]
    upper_lim = cov_series.quantile(0.99)  # 用 99 分位数限制画图范围
    cov_clip = cov_series[cov_series <= upper_lim]
    ax.hist(cov_clip.values, bins=80, color="#4C72B0",
            alpha=0.85, edgecolor="white")
    for x, c, lbl in [
        (THRESH_VERY_REGULAR, "#2ca02c", "0.3 VERY_REGULAR"),
        (THRESH_REGULAR_UPPER, "#1f77b4", "0.5 自主型上限"),
        (THRESH_HUMAN_LOWER, "#d62728", "1.0 操控型下限"),
        (THRESH_VERY_IRREGULAR, "#9467bd", "2.0 VERY_IRREGULAR"),
    ]:
        if x <= upper_lim:
            ax.axvline(x, ls="--", c=c, lw=1.4, label=lbl)
    ax.set_xlabel("CoV (变异系数)")
    ax.set_ylabel("Agent 数量")
    ax.set_title(f"Moltbook Agent 发帖间隔 CoV 分布\n"
                 f"(N = {len(cov_series):,},发帖 ≥ {MIN_POSTS},裁至 99 分位数)")
    ax.legend(frameon=False, fontsize=9)

    # 右图:log 坐标(更易看双峰)
    ax = axes[1]
    log_cov = cov_series[cov_series > 0]
    ax.hist(np.log10(log_cov.values), bins=80, color="#DD8452",
            alpha=0.85, edgecolor="white")
    for x, c, lbl in [
        (THRESH_VERY_REGULAR, "#2ca02c", f"log10(0.3)={np.log10(0.3):.2f}"),
        (THRESH_REGULAR_UPPER, "#1f77b4", f"log10(0.5)={np.log10(0.5):.2f}"),
        (THRESH_HUMAN_LOWER, "#d62728", f"log10(1.0)={np.log10(1.0):.2f}"),
        (THRESH_VERY_IRREGULAR, "#9467bd", f"log10(2.0)={np.log10(2.0):.2f}"),
    ]:
        ax.axvline(np.log10(x), ls="--", c=c, lw=1.4, label=lbl)
    ax.set_xlabel("log10(CoV)")
    ax.set_ylabel("Agent 数量")
    ax.set_title("log 坐标下的 CoV 分布(便于观察双峰)")
    ax.legend(frameon=False, fontsize=9)

    plt.tight_layout()
    fig_path = os.path.join(FIG_DIR, "cov_distribution.png")
    plt.savefig(fig_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    log(f"  ➜ 已保存到: {fig_path}")

    # ---------- 7. 文字报告 ----------
    log("\n【7】写入文字报告")
    log("-" * 60)
    report_path = os.path.join(OUT_DIR, "cov_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("=" * 60 + "\n")
        f.write(f"CoV 时间指纹分类报告(严格复刻 Li 2026)\n")
        f.write(f"生成时间: {dt.datetime.now()}\n")
        f.write("=" * 60 + "\n\n")

        f.write("【方法】\n")
        f.write("  仅使用 inter-POST intervals(不合并评论)\n")
        f.write(f"  最低发帖数门槛: {MIN_POSTS}\n")
        f.write("  五段分类阈值: 0.3 / 0.5 / 1.0 / 2.0\n")
        f.write("  二分阈值: 自主 CoV<0.5 / 操控 CoV>1.0 / 中间 [0.5, 1.0]\n\n")

        f.write("【数据规模】\n")
        f.write(f"  全平台帖子: {len(posts):,}\n")
        f.write(f"  唯一作者数: {posts['author_id'].nunique():,}\n")
        f.write(f"  发帖 ≥ {MIN_POSTS} 的作者数: {len(cov_series):,}\n\n")

        f.write("【CoV 描述统计】(仅在门槛之上)\n")
        for q in ("min", "25%", "50%", "mean", "75%", "95%", "max"):
            if q == "min":
                v = cov_series.min()
            elif q == "max":
                v = cov_series.max()
            elif q == "mean":
                v = cov_series.mean()
            else:
                v = cov_series.quantile(float(q.rstrip("%")) / 100)
            f.write(f"  {q:6s}: {v:.3f}\n")
        f.write("\n")

        f.write("【五段分类(Li 标准)】\n")
        for c in cats_order:
            n = cat_counts.get(c, 0)
            f.write(f"  {c:18s}: {n:6,} ({n/total*100:5.2f}%)\n")
        f.write("\n")

        f.write("【二分汇总(用于 B 块对比)】\n")
        for k in ("autonomous", "mixed", "human_controlled"):
            n = bin_counts.get(k, 0)
            f.write(f"  {k:18s}: {n:6,} ({n/total*100:5.2f}%)\n")
        f.write("\n")

        f.write("【与 Li (2026) 对比】\n")
        f.write("  Li 报告:   自主 15.3% / 操控 54.8%\n")
        f.write(f"  本次结果: 自主 {bin_counts.get('autonomous',0)/total*100:.2f}%"
                f" / 操控 {bin_counts.get('human_controlled',0)/total*100:.2f}%\n\n")

        f.write("【输出文件】\n")
        f.write(f"  - {out_csv}\n")
        f.write(f"  - {fig_path}\n")
        f.write(f"  - {report_path}\n")
    log(f"  ➜ 已保存到: {report_path}")

    log("\n" + "=" * 60)
    log(f"步骤 0.3 完成时间: {dt.datetime.now()}")
    log("=" * 60)


if __name__ == "__main__":
    main()
