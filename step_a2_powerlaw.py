"""
步骤 A2 — 幂律拟合补做
==========================================================
目的:对入度和出度分布做严格的幂律拟合,验证「无标度」特征。
       不只是肉眼看像幂律,而是给出统计量。

方法:powerlaw 包(Alstott et al. 2014)
  1. 拟合幂律 P(k) ∝ k^(-α),自动估计 xmin 和 α
  2. 与候选分布做对数似然比 (LR) 检验:
       - lognormal      (对数正态)
       - exponential    (指数)
       - truncated_power_law (截断幂律)
       - stretched_exponential (拉伸指数)

输出:
  1) a2_powerlaw_fit.csv          —— 拟合参数 + LR 检验
  2) a2_powerlaw_report.txt       —— 论文级文字解读
  3) figs/a2_powerlaw_ccdf.png    —— CCDF + 拟合线对照图
"""

import os
import datetime as dt
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib

warnings.filterwarnings("ignore")

matplotlib.rcParams['font.sans-serif'] = [
    'PingFang SC', 'Heiti SC', 'Hiragino Sans GB',
    'Arial Unicode MS', 'STHeiti', 'sans-serif'
]
matplotlib.rcParams['axes.unicode_minus'] = False

import powerlaw

DATA_DIR = "/Users/yuly/Desktop/moltbook_clean"
OUT_DIR = DATA_DIR
FIG_DIR = os.path.join(OUT_DIR, "figs")
os.makedirs(FIG_DIR, exist_ok=True)


def log(msg: str) -> None:
    print(msg, flush=True)


def fit_one(name: str, degrees: np.ndarray):
    """对一个度序列做幂律拟合 + LR 检验,返回结构化结果。"""
    log(f"\n  ▶ 拟合 {name}  (n={len(degrees):,}, max={degrees.max()})")

    # 去掉 0 度(幂律不定义在 0 上)
    pos = degrees[degrees > 0]
    log(f"    去除 0 度后: n={len(pos):,}")

    fit = powerlaw.Fit(pos, discrete=True, verbose=False)
    alpha = fit.power_law.alpha
    xmin = fit.power_law.xmin
    sigma = fit.power_law.sigma
    n_tail = (pos >= xmin).sum()

    log(f"    α       = {alpha:.3f}")
    log(f"    xmin    = {xmin}")
    log(f"    σ(α)    = {sigma:.3f}")
    log(f"    尾部 n  = {n_tail:,} (占 {n_tail/len(pos)*100:.2f}%)")

    # LR 检验:正值倾向幂律,负值倾向对手分布
    cands = ["lognormal", "exponential", "truncated_power_law",
             "stretched_exponential"]
    lr_results = {}
    for c in cands:
        try:
            R, p = fit.distribution_compare(
                "power_law", c, normalized_ratio=True)
            verdict = (
                "幂律更优" if R > 0 and p < 0.1
                else f"{c} 更优" if R < 0 and p < 0.1
                else "不显著"
            )
            lr_results[c] = (R, p, verdict)
            log(f"    LR vs {c:24s}: R={R:+.3f}  p={p:.4f}  → {verdict}")
        except Exception as e:
            lr_results[c] = (np.nan, np.nan, f"失败: {e}")

    return {
        "name": name,
        "n": len(pos),
        "max": int(pos.max()),
        "alpha": alpha,
        "xmin": xmin,
        "sigma": sigma,
        "n_tail": int(n_tail),
        "tail_pct": round(n_tail / len(pos) * 100, 2),
        "lr_lognormal_R": lr_results["lognormal"][0],
        "lr_lognormal_p": lr_results["lognormal"][1],
        "lr_lognormal_verdict": lr_results["lognormal"][2],
        "lr_exponential_R": lr_results["exponential"][0],
        "lr_exponential_p": lr_results["exponential"][1],
        "lr_exponential_verdict": lr_results["exponential"][2],
        "lr_truncated_R": lr_results["truncated_power_law"][0],
        "lr_truncated_p": lr_results["truncated_power_law"][1],
        "lr_truncated_verdict": lr_results["truncated_power_law"][2],
        "lr_stretched_R": lr_results["stretched_exponential"][0],
        "lr_stretched_p": lr_results["stretched_exponential"][1],
        "lr_stretched_verdict": lr_results["stretched_exponential"][2],
    }, fit


def main() -> None:
    log("=" * 60)
    log(f"步骤 A2 幂律拟合补做  开始时间: {dt.datetime.now()}")
    log("=" * 60)

    # ---------- 1. 加载节点度表 ----------
    log("\n【1】加载节点度表(node_list.csv)")
    log("-" * 60)
    nodes = pd.read_csv(os.path.join(DATA_DIR, "node_list.csv"))
    log(f"  节点数: {len(nodes):,}")
    log(f"  字段: {list(nodes.columns)}")

    in_deg = nodes["in_degree"].values
    out_deg = nodes["out_degree"].values
    tot_deg = in_deg + out_deg

    # ---------- 2. 三个分布分别拟合 ----------
    log("\n【2】对入度、出度、总度数分别做幂律拟合 + LR 检验")
    log("-" * 60)

    results = []
    fits = {}
    for name, arr in [("入度 in-degree", in_deg),
                      ("出度 out-degree", out_deg),
                      ("总度数 total degree", tot_deg)]:
        res, fit = fit_one(name, arr)
        results.append(res)
        fits[name] = fit

    # ---------- 3. 主表保存 ----------
    log("\n【3】保存拟合结果主表")
    log("-" * 60)
    df = pd.DataFrame(results)
    out_csv = os.path.join(OUT_DIR, "a2_powerlaw_fit.csv")
    df.to_csv(out_csv, index=False)
    log(f"  ➜ 保存到: {out_csv}")

    # ---------- 4. CCDF 拟合对照图 ----------
    log("\n【4】绘制 CCDF + 拟合线对照图")
    log("-" * 60)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    titles = [("入度 in-degree", in_deg, axes[0]),
              ("出度 out-degree", out_deg, axes[1]),
              ("总度数 total degree", tot_deg, axes[2])]
    for name, arr, ax in titles:
        fit = fits[name]
        # 经验 CCDF
        fit.plot_ccdf(ax=ax, color="#4C72B0", linewidth=1.5,
                      label="经验 CCDF")
        # 幂律拟合线
        fit.power_law.plot_ccdf(ax=ax, color="#d62728", linewidth=2,
                                linestyle="--",
                                label=f"幂律 α={fit.power_law.alpha:.2f}\nxmin={fit.power_law.xmin}")
        # 对数正态拟合线(对照)
        fit.lognormal.plot_ccdf(ax=ax, color="#2ca02c", linewidth=1.5,
                                linestyle=":", alpha=0.8,
                                label="对数正态拟合")
        ax.set_xlabel(name)
        ax.set_ylabel("P(K ≥ k)")
        ax.set_title(f"{name} CCDF (双对数坐标)")
        ax.legend(frameon=False, fontsize=9, loc="lower left")
        ax.grid(True, which="both", ls="-", alpha=0.2)

    plt.tight_layout()
    fig_path = os.path.join(FIG_DIR, "a2_powerlaw_ccdf.png")
    plt.savefig(fig_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    log(f"  ➜ 保存到: {fig_path}")

    # ---------- 5. 文字报告 ----------
    log("\n【5】写入文字报告")
    log("-" * 60)
    report_path = os.path.join(OUT_DIR, "a2_powerlaw_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("=" * 60 + "\n")
        f.write(f"A2 幂律拟合报告  生成时间: {dt.datetime.now()}\n")
        f.write("=" * 60 + "\n\n")

        f.write("【方法】\n")
        f.write("  使用 powerlaw 包(Alstott et al. 2014)对入度、出度、总度数\n")
        f.write("  分别拟合 P(k) ∝ k^(-α),并与对数正态、指数、截断幂律、\n")
        f.write("  拉伸指数四种候选分布做对数似然比(LR)检验。\n\n")

        f.write("【拟合结果】\n")
        for r in results:
            f.write(f"\n  ▶ {r['name']}\n")
            f.write(f"    样本量 n     = {r['n']:,}\n")
            f.write(f"    最大度       = {r['max']:,}\n")
            f.write(f"    幂律指数 α   = {r['alpha']:.3f}  (σ={r['sigma']:.3f})\n")
            f.write(f"    尾部起点 xmin = {r['xmin']}\n")
            f.write(f"    尾部样本数   = {r['n_tail']:,} (占 {r['tail_pct']}%)\n")
            f.write(f"    LR 检验:\n")
            for c, label in [("lognormal", "对数正态"),
                             ("exponential", "指数"),
                             ("truncated", "截断幂律"),
                             ("stretched", "拉伸指数")]:
                R = r[f"lr_{c}_R"]
                p = r[f"lr_{c}_p"]
                v = r[f"lr_{c}_verdict"]
                f.write(f"      vs {label:8s}: R={R:+.3f}  p={p:.4f}  → {v}\n")

        f.write("\n【论文级解读】\n")
        for r in results:
            alpha = r["alpha"]
            classification = (
                "典型无标度网络(2 < α < 3)" if 2 < alpha < 3
                else "α > 3,尾部衰减较快,弱无标度" if alpha > 3
                else "α ≤ 2,极重尾"
            )
            f.write(f"  - {r['name']}: α = {alpha:.2f},xmin = {r['xmin']},"
                    f"{classification}。\n")

        f.write("\n  说明:在 Barabási-Albert (1999) 经典框架下,2 < α < 3 表征\n"
                "  典型无标度网络(scale-free)——少数节点拥有不成比例的连接,\n"
                "  反映「优先连接」机制(rich-get-richer)。LR 检验若显示\n"
                "  幂律相比对数正态没有显著优势,则更稳健的表述为「重尾分布,\n"
                "  幂律是合理近似」(Broido & Clauset 2019 风格)。\n\n")

        f.write("【输出文件】\n")
        f.write(f"  - {out_csv}\n")
        f.write(f"  - {fig_path}\n")
        f.write(f"  - {report_path}\n")
    log(f"  ➜ 文字报告保存到: {report_path}")

    log("\n" + "=" * 60)
    log(f"步骤 A2 完成时间: {dt.datetime.now()}")
    log("=" * 60)


if __name__ == "__main__":
    main()
