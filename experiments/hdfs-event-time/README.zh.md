# Hadoop 基准作业日志的事件时间重放

完整测试时段有 282,269 个正常块和 6,729 个异常块。两类数据块在开始后 60 秒内的日志条数中位数均为 13，异常块的第 25 百分位为 4。按预设批大小 16 移除共同尾部的 6 块后，所有顺序比较均使用同一组 288,992 个目标。原始归档提供整块最终标签，时间戳精确到秒。

- [主要结果、逐拟合差异和训练／回放命令](SCORES.zh.md)
- [日志窗口、图构造和原始归档下载方法](DATA.zh.md)
- [逐类别清点、事件统计](derived/window-summary.csv)
- [预先指定的评分方案](SCORING-PROTOCOL.md)和[队列独立核查](audit/README.zh.md)
- `raw/HDFS_v1.zip` 是 ECS 上保存的完整官方输入。轻量下载包提供分析代码、权重、逐图告警、处理后的队列和原始日志小样。在本目录执行 `python3 scripts/download.py` 可重新获得相同的原始 ZIP。[Loghub 原始数据发布页](https://zenodo.org/records/8196385)

运行依赖以 `scores/requirements.txt` 为准。CPU PyTorch 版本为 `2.7.1+cpu`，可从 [PyTorch 官方 CPU wheel 源](https://download.pytorch.org/whl/cpu/torch/) 安装。获取全部输入后，在本目录分别运行 `sha256sum -c DATA-SHA256SUMS` 和 `sha256sum -c SCORING-SHA256SUMS`，可校验数据、评分程序、模型与逐图输出。
