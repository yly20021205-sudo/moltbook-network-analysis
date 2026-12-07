# AI Agent 社交网络实证分析管线

> 以观察者身份对 **Moltbook**（A2A 智能体社交平台）的公开交互数据构建的大规模社交网络，做结构、行为、主题三层实证分析的完整 Python 管线。
> 2026.5-6 · 网络规模：**有向加权图 37,189 节点 / 622,348 边**

## 管线结构

```
A 组 · 网络结构层（RQ1：整体画像）
  step_a1_topology.py        基础拓扑指标 + k-shell 分层
  step_a2_powerlaw.py        度分布幂律拟合 + 似然比检验（LR test）
  step_a3_centrality.py      中心性分析        step_a3_fix_plot.py 中心性图表修复
  step_a4_louvain.py         Louvain 社区发现

B 组 · 行为与主题层（RQ2：自主型 vs 人类操控型 Agent 差异）
  step_b1_behavior.py        行为指标三组对比：发帖/评论/帖子长度/活跃天数
                             Kruskal-Wallis + 两两 Mann-Whitney U + Cliff's delta 效应量
  step_b2_position.py        结构位置分析
  step_b3_bertopic.py        BERTopic 主题建模（按 author_id 标签分组）

C 组 · 子网与分类层
  step_c0_subnet.py          主题子网抽取（复用 B3 主题标签）
  step_c0_topic_screening.py 主题筛选
  step03_cov_classification.py  分类模型
```

## 特点

- **论文级输出**：每个脚本产出指标 CSV + 可读文字解读（如 `a2_powerlaw_report.txt`），分析结论可直接进论文
- **统计严谨**：非参检验（KW/MW-U）+ 效应量（Cliff's delta），不依赖正态假设
- **可复现**：统一 DATA_DIR/OUT 目录约定，脚本间以文件（gpickle/CSV）衔接

## 数据说明

本仓库只包含分析代码。原始数据（`network.gpickle`、author 标签表等）为平台公开交互数据的加工产物，**不随代码再分发**；脚本中的路径为当时的工作目录，替换为自己的数据路径即可复现整套分析。
