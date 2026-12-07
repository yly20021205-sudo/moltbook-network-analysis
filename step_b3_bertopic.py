#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
B3 — 内容主题差异（自主型 vs 中间型 vs 操控型）
================================================
方法: BERTopic (sentence-transformers + UMAP + HDBSCAN + c-TF-IDF)
检验: 类型 × 主题 卡方 + Cramér's V + 标准化残差
抽样: 每类等量 15,000 帖（共 45k），保证三组比较公平
产出: ~/Desktop/moltbook_clean/B/B3/
"""
import os, re, time, warnings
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
LABELS = f"{ROOT}/清洗/cov标签/agent_labels.csv"
OUT = f"{ROOT}/B/B3"
os.makedirs(OUT, exist_ok=True)

GROUPS = ["autonomous", "mixed", "human_controlled"]
GROUP_CN = {"autonomous": "自主型", "mixed": "中间型", "human_controlled": "操控型"}
COLORS = {"autonomous": "#2E86AB", "mixed": "#A0A0A0", "human_controlled": "#E63946"}

# 抽样参数
N_PER_GROUP = 15000      # 每类抽样
MIN_LEN = 30             # 文本最小长度
MIN_TOPIC_SIZE = 100     # BERTopic 最小主题规模
EMBED_MODEL = "all-MiniLM-L6-v2"
RANDOM_SEED = 42

URL_RE = re.compile(r"https?://\S+|www\.\S+")
WS_RE = re.compile(r"\s+")


def clean_text(t):
    if not isinstance(t, str): return ""
    t = URL_RE.sub(" ", t)
    t = WS_RE.sub(" ", t).strip()
    return t


def sig_mark(p):
    if np.isnan(p): return ""
    if p < 0.001: return "***"
    if p < 0.01: return "**"
    if p < 0.05: return "*"
    return "ns"


# ===================================================================
# 1. 数据准备
# ===================================================================
print("[1/6] 加载数据 + 抽样 ...")
labels = pd.read_csv(LABELS)[["author_id", "label"]]
labels = labels[labels["label"].isin(GROUPS)]
posts = pd.read_parquet(POSTS, columns=["id", "author_id", "title", "content"])
df = posts.merge(labels, on="author_id", how="inner")

# 拼 title + content（title 可能为空）
df["title"] = df["title"].fillna("").map(clean_text)
df["content"] = df["content"].fillna("").map(clean_text)
df["doc"] = (df["title"] + " " + df["content"]).str.strip()
df = df[df["doc"].str.len() >= MIN_LEN].reset_index(drop=True)
print(f"    总有效帖子: {len(df)}, 按 label: {df['label'].value_counts().to_dict()}")

# 等量分层抽样（避免组规模差异主导主题分布）
rng = np.random.default_rng(RANDOM_SEED)
parts = []
for g in GROUPS:
    sub = df[df["label"] == g]
    n = min(N_PER_GROUP, len(sub))
    parts.append(sub.sample(n=n, random_state=RANDOM_SEED))
sample = pd.concat(parts, ignore_index=True).sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)
print(f"    抽样后: {len(sample)}, 按 label: {sample['label'].value_counts().to_dict()}")

docs = sample["doc"].tolist()


# ===================================================================
# 2. 嵌入
# ===================================================================
print(f"[2/6] 加载嵌入模型 {EMBED_MODEL} 并向量化 (这步最耗时, 预计 3-8 min) ...")
t0 = time.time()
from sentence_transformers import SentenceTransformer
import torch

device = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"    device = {device}")
embedder = SentenceTransformer(EMBED_MODEL, device=device)
embeddings = embedder.encode(docs, batch_size=128, show_progress_bar=True,
                             convert_to_numpy=True, normalize_embeddings=True)
np.save(f"{OUT}/b3_embeddings.npy", embeddings.astype(np.float32))
print(f"    嵌入完成: shape={embeddings.shape}, 耗时 {time.time()-t0:.1f}s")


# ===================================================================
# 3. BERTopic 建模
# ===================================================================
print("[3/6] BERTopic 拟合主题 ...")
t0 = time.time()
from bertopic import BERTopic
from umap import UMAP
from hdbscan import HDBSCAN
from sklearn.feature_extraction.text import CountVectorizer

umap_model = UMAP(n_neighbors=15, n_components=5, min_dist=0.0,
                  metric="cosine", random_state=RANDOM_SEED)
hdbscan_model = HDBSCAN(min_cluster_size=MIN_TOPIC_SIZE, min_samples=10,
                        metric="euclidean", cluster_selection_method="eom",
                        prediction_data=True)
vectorizer_model = CountVectorizer(ngram_range=(1, 2), stop_words="english", min_df=10)

topic_model = BERTopic(
    embedding_model=embedder,
    umap_model=umap_model,
    hdbscan_model=hdbscan_model,
    vectorizer_model=vectorizer_model,
    calculate_probabilities=False,
    verbose=True,
)
topics, _ = topic_model.fit_transform(docs, embeddings=embeddings)
sample["topic"] = topics
print(f"    拟合完成, 耗时 {time.time()-t0:.1f}s")
print(f"    主题数 (含 -1 噪声): {len(set(topics))}")
print(f"    -1 噪声占比: {(np.array(topics)==-1).mean()*100:.1f}%")

# 保存主题信息
topic_info = topic_model.get_topic_info()
topic_info.to_csv(f"{OUT}/b3_topic_info.csv", index=False)

# 主题代表词（Top 10）
topic_keywords = []
for t in topic_info["Topic"].values:
    kws = topic_model.get_topic(t)
    if kws:
        topic_keywords.append({
            "topic": t,
            "size": int(topic_info.loc[topic_info["Topic"] == t, "Count"].iloc[0]),
            "keywords": ", ".join([w for w, _ in kws[:10]])
        })
kw_df = pd.DataFrame(topic_keywords)
kw_df.to_csv(f"{OUT}/b3_topic_keywords.csv", index=False)


# ===================================================================
# 4. 类型 × 主题 卡方
# ===================================================================
print("[4/6] 类型 × 主题 关联检验 ...")
sample.to_csv(f"{OUT}/b3_sample_with_topics.csv", index=False)

# 列联表（含 -1）
ct_full = pd.crosstab(sample["label"], sample["topic"])
ct_full = ct_full.reindex(GROUPS).fillna(0).astype(int)
ct_full.to_csv(f"{OUT}/b3_label_topic_crosstab_full.csv")

# 用于检验：剔除 -1（噪声不参与主题差异判断）
ct = ct_full.drop(columns=[-1], errors="ignore")
chi2, p_chi, dof, expected = stats.chi2_contingency(ct.values)
n = ct.values.sum()
cramer_v = np.sqrt(chi2 / (n * (min(ct.shape) - 1)))
std_res = (ct.values - expected) / np.sqrt(expected)
res_df = pd.DataFrame(std_res, index=ct.index, columns=ct.columns)
res_df.to_csv(f"{OUT}/b3_label_topic_std_residuals.csv")

# 行内占比（每个主题中三类比例）
prop_in_topic = ct.div(ct.sum(axis=0), axis=1) * 100
prop_in_topic.to_csv(f"{OUT}/b3_topic_label_pct.csv")

# 列内占比（每个组在各主题的分布）
prop_in_group = ct.div(ct.sum(axis=1), axis=0) * 100
prop_in_group.to_csv(f"{OUT}/b3_group_topic_pct.csv")

chi_summary = pd.DataFrame([{
    "卡方 χ²": chi2,
    "自由度 df": dof,
    "p_value": p_chi,
    "Cramér's V": cramer_v,
    "样本量 N (剔除 -1)": int(n),
    "主题数": ct.shape[1],
    "显著性": sig_mark(p_chi),
}])
chi_summary.to_csv(f"{OUT}/b3_chi2_summary.csv", index=False)


# ===================================================================
# 5. 找出"群体偏好主题"
# ===================================================================
print("[5/6] 提取群体偏好主题 ...")
preferences = []
for g in GROUPS:
    # 找出残差正向最大的 Top 5 主题
    res_g = res_df.loc[g].sort_values(ascending=False)
    top_pref = res_g.head(5)
    for t, r in top_pref.items():
        kws_row = kw_df[kw_df["topic"] == t]
        kws = kws_row["keywords"].iloc[0] if len(kws_row) > 0 else ""
        size = int(kws_row["size"].iloc[0]) if len(kws_row) > 0 else 0
        preferences.append({
            "群体": GROUP_CN[g],
            "group": g,
            "topic": t,
            "topic_size": size,
            "标准化残差": round(r, 2),
            "组内占比(%)": round(prop_in_group.loc[g, t], 2),
            "主题关键词": kws,
        })
pref_df = pd.DataFrame(preferences)
pref_df.to_csv(f"{OUT}/b3_group_preferred_topics.csv", index=False)


# ===================================================================
# 6. 可视化
# ===================================================================
print("[6/6] 绘图 ...")

# 6.1 残差热力图（取每个组残差 Top 8 主题的并集）
top_topics = set()
for g in GROUPS:
    top_topics.update(res_df.loc[g].abs().sort_values(ascending=False).head(8).index)
top_topics = sorted(top_topics)

res_top = res_df[top_topics].copy()
res_top.index = [GROUP_CN[g] for g in res_top.index]

fig, ax = plt.subplots(figsize=(max(8, len(top_topics)*0.7), 4))
vmax = max(abs(res_top.values.min()), abs(res_top.values.max()))
im = ax.imshow(res_top.values, cmap="RdBu_r", aspect="auto", vmin=-vmax, vmax=vmax)
ax.set_xticks(range(len(top_topics)))
# 主题标签：编号 + 关键词截短
xticklabels = []
for t in top_topics:
    kws_row = kw_df[kw_df["topic"] == t]
    if len(kws_row):
        keys = kws_row["keywords"].iloc[0].split(", ")[:3]
        xticklabels.append(f"T{t}\n{', '.join(keys)[:25]}")
    else:
        xticklabels.append(f"T{t}")
ax.set_xticklabels(xticklabels, rotation=45, ha="right", fontsize=8)
ax.set_yticks(range(len(res_top.index)))
ax.set_yticklabels(res_top.index)
ax.set_title(f"B3 — 类型 × 主题 标准化残差 (>|2| 显著)\n"
             f"χ²={chi2:.1f}, df={dof}, p={p_chi:.2e}, Cramér's V={cramer_v:.3f}",
             fontweight="bold")
for i in range(res_top.shape[0]):
    for j in range(res_top.shape[1]):
        v = res_top.values[i, j]
        ax.text(j, i, f"{v:.1f}", ha="center", va="center",
                color="white" if abs(v) > 4 else "black", fontsize=8)
plt.colorbar(im, ax=ax, shrink=0.8, label="标准化残差")
plt.tight_layout()
plt.savefig(f"{OUT}/b3_topic_residual_heatmap.png", dpi=150, bbox_inches="tight")
plt.close()

# 6.2 群体偏好主题条形图（每组 Top 5）
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for ax, g in zip(axes, GROUPS):
    sub = pref_df[pref_df["group"] == g].copy()
    sub = sub.sort_values("标准化残差")
    bars = ax.barh([f"T{t}: {kw[:30]}" for t, kw in zip(sub["topic"], sub["主题关键词"])],
                   sub["标准化残差"].values, color=COLORS[g], alpha=0.85, edgecolor="black")
    ax.set_xlabel("标准化残差（正=过度代表）")
    ax.set_title(f"{GROUP_CN[g]} 偏好主题 Top 5", fontweight="bold")
    ax.axvline(0, color="black", lw=0.6)
    ax.grid(True, axis="x", alpha=0.3)
plt.suptitle("B3 — 三类 Agent 偏好主题（按残差正向排名）", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{OUT}/b3_group_preferred_topics.png", dpi=150, bbox_inches="tight")
plt.close()


# ===================================================================
# 7. 文字报告
# ===================================================================
lines = []
lines.append("=" * 72)
lines.append("B3 内容主题差异 报告（BERTopic + 类型×主题 卡方）")
lines.append("=" * 72)
lines.append(f"\n抽样: 每类 {N_PER_GROUP}，总 {len(sample)} 帖")
lines.append(f"嵌入模型: {EMBED_MODEL}")
lines.append(f"主题数 (剔除 -1): {ct.shape[1]}, -1 噪声占比 {(sample['topic']==-1).mean()*100:.1f}%\n")

lines.append("-" * 72)
lines.append("【卡方检验】类型 × 主题 是否独立")
lines.append("-" * 72)
lines.append(chi_summary.to_string(index=False))

lines.append("\n" + "-" * 72)
lines.append("【三组偏好主题 Top 5（按标准化残差正向）】")
lines.append("-" * 72)
lines.append(pref_df[["群体", "topic", "topic_size", "标准化残差", "组内占比(%)", "主题关键词"]]
             .to_string(index=False))

lines.append("\n" + "=" * 72)
lines.append("【核心发现】")
lines.append("=" * 72)
lines.append(f"- 主题分布与 Agent 类型显著相关：χ²={chi2:.1f}, p={p_chi:.2e}, Cramér's V={cramer_v:.3f}")
for g in GROUPS:
    sub = pref_df[pref_df["group"] == g].head(3)
    top_t = "; ".join([f"T{r['topic']}({r['标准化残差']:+.1f})" for _, r in sub.iterrows()])
    lines.append(f"- {GROUP_CN[g]} 最偏好: {top_t}")

with open(f"{OUT}/b3_report.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lines))

# 保存模型（可选）
try:
    topic_model.save(f"{OUT}/b3_bertopic_model", serialization="pickle",
                     save_ctfidf=True, save_embedding_model=False)
except Exception as e:
    print(f"   (主题模型保存失败，可忽略: {e})")

print("\n" + "\n".join(lines[-12:]))
print(f"\n✅ 全部产出已写入: {OUT}")
print("   产出文件:")
for n in sorted(os.listdir(OUT)):
    p = f"{OUT}/{n}"
    if os.path.isfile(p):
        sz = os.path.getsize(p)
        print(f"   - {n}  ({sz/1024:.1f} KB)")
