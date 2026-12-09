# H200 NVL 图批次效应实验

入口为 hgood/decision-summary.csv（完整检测器）、external/RESULTS.md（GOOD-D 和目标独立对照）、hgood/followup/README.md（消融、替换、参考策略和规模匹配）和 hgood/history/README.md（受控历史）。hgood/followup/false-alarms-and-recall.csv 给出正常目标误报率、异常目标召回及逐图差值区间。

原始数据集归档位于项目 data/，划分在 results/splits.csv。HGOOD 的 9 份权重和训练记录在 hgood/full/checkpoints/，冻住的表示及逐次配对分数在 hgood/full/exports/ 与 hgood/full/replay/，网络直接核对记录在 hgood/full/score-parity/。GOOD-D 完整输入、权重、网络得分校验、源码及逐次评分入口在 external/README.md。运行环境位于 environment/。每个对照均保留表现差及零翻判的种子。

从项目根目录运行 sha256sum -c experiments/h200-nvl/hgood/GPU-SHA256SUMS 可核验 HGOOD 的 114 项 GPU 输出。其余各自的清单和运行命令见对应 README。顶层 H200-STUDY-SHA256SUMS 使用项目根目录下的相对路径，涵盖本次包内代码、原始数据及派生统计。

完整包包含 src/、vendor/、data/、results/ 及 experiments/h200-nvl/，保留 A100 的旧结果以便比较。Overleaf 稿件是单独的压缩包。历史实验的步数指到达的图数，没有实测墙钟耗时或生产日志。

[告警阈值敏感性](hgood/threshold-sensitivity/README.md)记录九个 HGOOD 模型在三个阈值下的逐种子与合并结果，原始 5% 阈值和翻判计数均可复现。
