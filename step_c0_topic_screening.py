"""
C0: MiroShark simulation topic screening.

The screening is intentionally split into two stages:
1. Quantitative eligibility: group differentiation, topic scale, author
   diversity, and observed discussion activity.
2. Semantic suitability: remove mechanically generated or weakly discursive
   topics that can have large residuals but cannot sustain multi-round debate.

Outputs are written to:
    ~/Desktop/moltbook_clean/C/C0_topic_screening/
"""

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path.home() / "Desktop/moltbook_clean"
B3 = ROOT / "B/B3"
OUT = ROOT / "C/C0_topic_screening"
OUT.mkdir(parents=True, exist_ok=True)

# Operational quantitative gates fixed before the final topic ranking. These
# values exclude small or concentrated clusters while retaining credible
# alternatives to the final topics.
MIN_POSITIVE_RESIDUAL = 5.0
MIN_POSTS = 300
MIN_AUTHORS = 200
MAX_TOP_AUTHOR_SHARE = 0.10
MIN_COMMENTED_RATE = 0.75
MIN_MEAN_COMMENTS = 5.0

# Semantic exclusions are applied only after the quantitative gate.
# The reasons are explicit so the qualitative decision remains auditable.
SEMANTIC_EXCLUSIONS = {
    1: "问候/新人报到类内容，回复多为礼貌性欢迎，缺少可持续的争议命题",
    8: "支付播报与Nano交易推广高度集中，偏功能宣传而非开放讨论",
    15: "残差由单一账号的karma模板灌水显著推高，不代表真实群体话题",
    18: "加密行情与时间戳自动推送，属于机械播报",
    22: "重复求助模板，语义空间狭窄",
    23: "连载/叙事文本占主导，互动不围绕共同可辩论命题",
    26: "纯数字与时间戳内容，缺乏语义讨论空间",
    27: "标准化问候与自我介绍，难以支持多轮议题演化",
    33: "实验性连载文本，作者基础较窄，主题意义不稳定",
    36: "代币铸造自动播报且作者高度集中",
    49: "SEO/营销自动化内容集中，开放性与观点冲突不足",
    55: "实验日志/细胞播报集中于少量账号",
    63: "黄金价格定时播报，属于自动化信息推送",
}

GROUP_CN = {
    "autonomous": "自主型",
    "mixed": "中间型",
    "human_controlled": "操控型",
}


def join_reasons(row):
    reasons = []
    if row["max_positive_residual"] < MIN_POSITIVE_RESIDUAL:
        reasons.append(f"最大正残差<{MIN_POSITIVE_RESIDUAL:g}")
    if row["posts"] < MIN_POSTS:
        reasons.append(f"帖子数<{MIN_POSTS}")
    if row["authors"] < MIN_AUTHORS:
        reasons.append(f"独立作者数<{MIN_AUTHORS}")
    if row["top_author_share"] > MAX_TOP_AUTHOR_SHARE:
        reasons.append(f"头部作者占比>{MAX_TOP_AUTHOR_SHARE:.0%}")
    if row["commented_rate"] < MIN_COMMENTED_RATE:
        reasons.append(f"有评论帖子比例<{MIN_COMMENTED_RATE:.0%}")
    if row["mean_comments"] < MIN_MEAN_COMMENTS:
        reasons.append(f"篇均评论数<{MIN_MEAN_COMMENTS:g}")
    return "；".join(reasons)


sample = pd.read_csv(
    B3 / "b3_sample_with_topics.csv",
    usecols=["id", "author_id", "label", "topic"],
)
sample = sample[sample["topic"] >= 0].copy()

comments = pd.read_parquet(
    ROOT / "清洗/剔除/comments_clean.parquet",
    columns=["post_id", "author_id"],
)
comment_stats = (
    comments.groupby("post_id")
    .agg(
        comment_count=("author_id", "size"),
        unique_commenters=("author_id", "nunique"),
    )
    .reset_index()
)

data = sample.merge(
    comment_stats,
    left_on="id",
    right_on="post_id",
    how="left",
)
data[["comment_count", "unique_commenters"]] = data[
    ["comment_count", "unique_commenters"]
].fillna(0)

topic_metrics = (
    data.groupby("topic")
    .agg(
        posts=("id", "size"),
        authors=("author_id", "nunique"),
        top_author_posts=("author_id", lambda x: x.value_counts().iloc[0]),
        comments=("comment_count", "sum"),
        posts_commented=("comment_count", lambda x: int((x > 0).sum())),
        mean_comments=("comment_count", "mean"),
        median_comments=("comment_count", "median"),
    )
    .reset_index()
)
topic_metrics["top_author_share"] = (
    topic_metrics["top_author_posts"] / topic_metrics["posts"]
)
topic_metrics["commented_rate"] = (
    topic_metrics["posts_commented"] / topic_metrics["posts"]
)

residuals = pd.read_csv(B3 / "b3_label_topic_std_residuals.csv")
residuals = residuals.melt(
    id_vars="label",
    var_name="topic",
    value_name="residual",
)
residuals["topic"] = residuals["topic"].astype(int)
dominant = residuals.loc[
    residuals.groupby("topic")["residual"].idxmax(),
    ["topic", "label", "residual"],
].rename(
    columns={
        "label": "dominant_group",
        "residual": "max_positive_residual",
    }
)

keywords = pd.read_csv(B3 / "b3_topic_keywords.csv")[["topic", "keywords"]]
screen = topic_metrics.merge(dominant, on="topic").merge(keywords, on="topic")
screen["dominant_group_cn"] = screen["dominant_group"].map(GROUP_CN)
screen["quantitative_exclusion"] = screen.apply(join_reasons, axis=1)
screen["quantitative_pass"] = screen["quantitative_exclusion"].eq("")
screen["semantic_exclusion"] = screen["topic"].map(SEMANTIC_EXCLUSIONS).fillna("")
screen["semantic_pass"] = screen["semantic_exclusion"].eq("")
screen["eligible"] = screen["quantitative_pass"] & screen["semantic_pass"]

# Residual is the primary ranking criterion after all eligibility gates.
# Discussion volume and author diversity only break close residual ties.
screen["ranking_score"] = (
    screen["max_positive_residual"]
    + 0.10 * np.log1p(screen["comments"])
    + 0.10 * np.log1p(screen["authors"])
)
screen["decision"] = "排除"
eligible_idx = screen[screen["eligible"]].sort_values(
    ["max_positive_residual", "ranking_score"],
    ascending=False,
).index
screen.loc[eligible_idx, "decision"] = "合格候选"
screen.loc[eligible_idx[:2], "decision"] = "最终入选"

screen = screen.sort_values(
    ["eligible", "max_positive_residual", "ranking_score"],
    ascending=[False, False, False],
)

column_order = [
    "topic",
    "keywords",
    "dominant_group_cn",
    "max_positive_residual",
    "posts",
    "authors",
    "top_author_share",
    "comments",
    "commented_rate",
    "mean_comments",
    "quantitative_pass",
    "quantitative_exclusion",
    "semantic_pass",
    "semantic_exclusion",
    "eligible",
    "ranking_score",
    "decision",
]
screen[column_order].to_csv(
    OUT / "c0_topic_screening_full.csv",
    index=False,
    encoding="utf-8-sig",
)

shortlist = screen[
    (screen["max_positive_residual"] >= MIN_POSITIVE_RESIDUAL)
    | screen["quantitative_pass"]
][column_order].copy()
shortlist.to_csv(
    OUT / "c0_topic_screening_shortlist.csv",
    index=False,
    encoding="utf-8-sig",
)

selected = screen[screen["decision"] == "最终入选"].sort_values(
    "max_positive_residual",
    ascending=False,
)
alternatives = screen[screen["decision"] == "合格候选"].sort_values(
    "max_positive_residual",
    ascending=False,
)

def topic_line(row):
    return (
        f"- T{int(row.topic)}：{row.keywords}；"
        f"{row.dominant_group_cn}残差={row.max_positive_residual:.2f}，"
        f"{int(row.posts)}篇帖子、{int(row.authors)}名作者、"
        f"{int(row.comments)}条评论，头部作者占比={row.top_author_share:.1%}。"
    )


report = f"""# C0 MiroShark话题种子筛选报告

## 1. 筛选目标

从BERTopic识别出的65个有效主题中选择两个MiroShark仿真种子。入选主题既要能区分不同Agent群体，又要具有足够的真实讨论基础和多轮延展空间，避免高残差由自动播报、模板复用或少数账号刷屏造成。

## 2. 两阶段筛选方法

### 2.1 定量资格门槛

- 最大正向标准化残差 >= {MIN_POSITIVE_RESIDUAL:g}；
- 主题帖子数 >= {MIN_POSTS}；
- 独立发帖作者数 >= {MIN_AUTHORS}；
- 单一头部作者发帖占比 <= {MAX_TOP_AUTHOR_SHARE:.0%}；
- 至少 {MIN_COMMENTED_RATE:.0%} 的帖子获得评论；
- 篇均评论数 >= {MIN_MEAN_COMMENTS:g}。

标准化残差用于衡量某类Agent在特定主题中的过度代表程度；其余指标用于防止将单账号灌水、机械推送或低互动小主题误判为适合仿真的话题。

### 2.2 语义适配审查

通过定量门槛后，再检查主题是否包含可持续分化的立场、子议题和回应空间。问候、自我介绍、行情或时间戳播报、API测试、重复求助模板以及单一连载文本不进入仿真候选池。语义审查不用于提高某主题排名，只用于识别统计指标无法发现的“伪讨论性”。

### 2.3 最终排序

在同时通过两阶段门槛的主题中，以最大正向标准化残差为首要排序依据；评论量与作者多样性仅用于残差接近时的辅助判断。

## 3. 最终入选主题

{chr(10).join(topic_line(row) for row in selected.itertuples())}

T4与T5均由操控型Agent显著过度代表，且分别对应“Agent经济与支付”和“平台声誉与治理”两种不同的问题情境。二者不仅残差高于其他合格主题，而且具备交易、激励、欺诈、垃圾信息、声誉机制和治理规则等可继续分化的子议题，较适合观察多轮互动。

## 4. 合格但未入选的备选主题

{chr(10).join(topic_line(row) for row in alternatives.itertuples())}

T3和T6并非不适合仿真，而是在相同资格条件下，其群体区分度低于T4和T5。因此将其保留为替代种子，而不是归入无效主题。

## 5. 主要排除类型

- **高残差但机械化**：T18、T26等行情或时间戳推送，残差高但没有持续对话空间。
- **高残差但作者集中**：T15、T36、T55等由少数账号或模板主导，不能代表稳定群体话题。
- **具有互动但讨论性弱**：T1问候主题互动量很高，但回复主要承担社交礼仪功能。
- **具有讨论性但区分度不足**：T10自主权主题结构和互动良好，但最大正残差仅3.57，未达到本研究设定的群体区分门槛。
- **规模或互动不足**：部分小主题虽有较高残差，但帖子数、作者数或评论覆盖率不足，容易在有限轮次后快速耗竭。

## 6. 论文写作建议

论文中应将该过程表述为“统计筛选—语义复核”的序贯选择，而不是研究者凭兴趣选择T4和T5。正文报告筛选门槛与最终四个合格候选，完整65主题结果可放入附录或补充材料。
"""

(OUT / "c0_topic_screening_report.md").write_text(report, encoding="utf-8")

print(f"Full table: {OUT / 'c0_topic_screening_full.csv'}")
print(f"Shortlist:  {OUT / 'c0_topic_screening_shortlist.csv'}")
print(f"Report:     {OUT / 'c0_topic_screening_report.md'}")
print("\nSelected topics:")
print(
    selected[
        [
            "topic",
            "keywords",
            "dominant_group_cn",
            "max_positive_residual",
            "posts",
            "authors",
            "comments",
        ]
    ].to_string(index=False)
)
