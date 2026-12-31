# Same Graph, Different Verdict? Separating Source and Replacement Effects in Graph OOD Detection

**同一张图为何判决不同？区分图 OOD 检测中的来源效应与替换效应。** [English](README.md)

有些图分布外检测器用同一批次的其他图给目标图打分。将所有同伴从训练分布（ID）换成分布外（OOD）来源时，同伴的身份也全部改变。即使仍从 ID 池取图，单是换掉这批同伴就能导致翻判。改变来源后，到底多出了多少翻判？

固定目标图、模型权重和校准阈值，每次从 15 张 ID 同伴出发，分别换成 15 张 OOD 图、独立重抽的 15 张 ID 图，以及与原同伴完全不重叠的 15 张 ID 图。独立重抽可能抽中原图。主对照采用**不重叠重抽**，保证与跨来源切换一样替换全部同伴。若将同一总体随机分成两池，对分池和抽样取期望后，两者的翻判率之差为零。

## 主实验

在 A100 上对三组 TU 数据各取相同的十个划分，HGOOD 与 GOOD-D 每个划分各重新训练一次，共 60 次拟合。每个目标图重复抽取 12 组同伴，表中次数包含同一图在多轮抽样和多个划分中的记录。95% 逐项区间来自 5,000 次交叉重抽，重抽拟合划分并在类别内重抽目标图原始编号，保留已抽到的同伴。先用原始比例求差，再四舍五入。[逐次拟合计数](results/multiseed/panel-response/trials.csv) · [区间](results/multiseed/panel-response/crossed.csv)

| 检测器 | ID / OOD | 配对次数 | 来源切换（%） | 独立重抽（%） | 不重叠重抽（%） | 切换减不重叠重抽，百分点 [95% 区间] |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| HGOOD | AIDS / DHFR | 72,000 | 48.08 | 13.65 | 14.36 | 33.73 [27.35, 39.92] |
| HGOOD | BZR / COX2 | 15,120 | 12.26 | 5.22 | 6.54 | 5.71 [2.15, 10.33] |
| HGOOD | ENZYMES / PROTEINS | 21,600 | 3.27 | 2.72 | 3.04 | 0.23 [−0.34, 0.89] |
| GOOD-D | AIDS / DHFR | 72,000 | 47.30 | 15.39 | 16.06 | 31.24 [25.05, 37.93] |
| GOOD-D | BZR / COX2 | 15,120 | 13.73 | 5.42 | 7.08 | 6.65 [2.21, 12.10] |
| GOOD-D | ENZYMES / PROTEINS | 21,600 | 3.32 | 2.48 | 2.90 | 0.43 [−0.27, 1.21] |

AIDS/DHFR 上，使用 ID 或 OOD 同伴时，HGOOD 的平均 AUROC 分别为 0.700 和 0.988。移除图级对比项后为 0.905。虽然十个划分中有三个出现两模型排名互换，GOOD-D 在两种同伴来源下的平均 AUROC 都较高。ENZYMES/PROTEINS 上，两模型的超额翻判率区间都包含零。[排序结果](results/multiseed/ranks/) · [HGOOD 消融](results/swap-fallback-multiseed/policies.csv)

## 改变组批会影响哪些结论？

* 若每轮最多改动 1% 的目标图、各换一张同伴图，[评分界](results/rank-certification/)可在 60 个拟合与候选池组合中认证 54 个 AUROC 排名，按受影响图对数量计算仅能认证 38 个。若允许改动全部目标，两种界均无法确定排名。
* [共享批次实验](results/shared-batch-rank/)每次跨批交换两张图，重算 32 个目标。固定每次拟合的一个初始分组，枚举 1,899,520 次交换。AIDS、BZR 和 ENZYMES 分别有 0/10、2/10 和 2/10 次拟合允许排名反转。同一目标会参与多次交换。
* 已知候选池时，[预先固定复核名单](results/anchored-review/)的概率法相对普通余量法在 30 组对比中均减少了翻判，换源后的召回率也都下降。与同样知道候选池的有向余量法比较，所有翻判率差值区间都包含零。[逐队列复核](results/budget-review-multiseed/)只使用当前队列，各策略单独校准。
* [条件预测](results/source-forecast/PROTOCOL.md)利用冻结评分函数、初始判定和候选池。GOOD-ZINC、Deezer/Twitch 和 BGL 都先记录 CCA 数值预测，再计算替换后的判定。三组实测额外翻判均低于一个百分点。社交图未达到[早期定性预测](results/external-shift/forecast-checks.csv)的五个百分点。BGL 检验的是日志图上的受控换源。[冻结 GIN 迁移](results/transfer-gin/)属于看过结构模型结果后的补充分析。
* [新分子图来源](results/molecular-forecast/)包括四种换源方向与三个检测器。概率预测的平均绝对误差为 0.154 个百分点，直接对平均核和应用阈值为 0.789 个百分点。两种方法均识别出三个强效应，全部来自 NCI1 与 Mutagenicity 这一对数据集。NCI1 内部按尺寸划分的压力测试单独报告。

在仓库根目录按下文的 CPU 环境复算。预测阶段使用新的输出目录，程序会拒绝覆盖已有预测。结果写入 `rerun/`，原始导出与对照表位于 `results/`。

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B src/source_forecast.py archive
for cohort in zinc social bgl
do
  python3 -B src/source_forecast.py forecast --cohort "$cohort" || exit 1
  python3 -B src/source_forecast.py evaluate --cohort "$cohort" || exit 1
done
python3 -B src/rank_certification.py
python3 -B src/shared_batch_rank.py
python3 -B src/anchored_review.py
python3 -B src/budget_review.py
python3 -B src/external_shift.py
python3 -B src/transfer_gin.py
~~~

从上游数据重建结构特征可运行 `python3 -B src/external_shift_data.py --data data --output rerun/external-views` 和 `python3 -B src/bgl_views.py --archive data/BGL.zip --output rerun/bgl-views.npz`。[数据协议](results/external-shift/PROTOCOL.md)记录了来源和划分。上述离线复算直接读取保存的特征。

## 核验归档

以下命令均从项目根目录在 Linux 下执行。根清单核验本次发布的 `data/`、`experiments/`、`results/` 文件，第二份清单核验主实验的训练导出。旧 H200 和 HDFS 实验子目录的校验值记录当时的运行快照，其中包括本次未分发的外部依赖和旧版驱动脚本。本次归档请使用下面两份清单。

```sh
sha256sum --quiet -c EXPERIMENT-SHA256SUMS
(
  cd results/multiseed || exit 1
  sha256sum --quiet -c export-checksums.sha256
)
```

仅使用 Python 标准库即可从逐次拟合的原始计数计算上表前六列和超额翻判率。

```sh
python3 - <<'PY'
import csv
from collections import defaultdict
from statistics import mean

groups = defaultdict(list)
with open("results/multiseed/panel-response/trials.csv") as source:
    for row in csv.DictReader(source):
        groups[row["detector"], row["pair"]].append(row)
assert len(groups) == 6
for key, fits in groups.items():
    assert len(fits) == len({f["seed"] for f in fits}) == 10
    rates = [mean(int(f[arm]) / int(f["n"]) for f in fits)
             for arm in ("switch", "independent", "disjoint")]
    print(*key, sum(int(f["n"]) for f in fits),
          *(f"{100*x:.2f}" for x in [*rates, rates[0] - rates[2]]))
PY
```

## 用 CPU 离线复算

建议使用 Python 3.12，安装 NumPy、SciPy、scikit-learn 和 NetworkX。拓扑核查使用 VF2++，原复算环境为 NetworkX 3.7。请从空的 `rerun/` 目录开始，保留归档文件的目录结构。以下步骤直接读取已训练模型的导出结果，无需下载数据或使用 GPU。

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B src/panel_response.py --multiseed results/multiseed --output rerun/panel-response
diff -u results/multiseed/panel-response/trials.csv rerun/panel-response/trials.csv
python3 -B src/multiseed_ranks.py --multiseed results/multiseed --output rerun/ranks
python3 -B src/swap_fallback.py --multiseed results/multiseed --output rerun/swap-fallback-multiseed
```

* [同伴来源实验](results/multiseed/panel-response/)提供双向核均值、分数偏移、每次拟合的 256 次 ID 随机分池和 101 个混合比例下的响应曲线。BZR/COX2 的随机分池对照从 ID 目标中划出 20 张图补入同伴池，其余目标在各次分池中相同。
* [配对排序](results/multiseed/ranks/)计算同一目标和同伴组合下的 AUROC 与平均精度（AP）。模型差值取 HGOOD 减 GOOD-D，差值变化取 OOD 同伴下的差值减 ID 同伴下的差值。
* [替换认证与复核](results/swap-fallback-multiseed/)检查最多替换 1、2、3、7 或 15 张图时判决能否保持稳定。另用固定参考库复核未获认证的目标，和同等复核次数下优先复核接近阈值的目标比较，分别统计漏报与误报。认证诊断和实际复核用的同伴抽样不同。[界与评分口径](results/swap-fallback/README.md)

使用 pdfLaTeX、`standalone` 和 PGFPlots 可生成 `source-rows.tex`、`kernel-rows.tex` 和 `source-mixture.pdf`。

```sh
python3 -B src/report_panels.py rerun/panel-response rerun/paper
```

### 其他检测器与带属性图

属性图脚本会在输入目录中写入逐轮分数，以下命令先复制所需文件。

```sh
python3 -B src/inductive_summary.py | diff -u results/inductive/first-draw.csv -
python3 -B src/one_class_gin.py --output rerun/gin
mkdir -p rerun/attributed
cp -R results/attributed/BACE-BBBP results/attributed/Tox21-HIV rerun/attributed/
python3 -B src/attributed_audit.py --output rerun/attributed
```

* [归纳检测器对照](results/inductive/)每个模型有 2,718 个拟合与目标组合。按原生接口逆转测试顺序，两模型的判决都保持一致。单独把 16 张图一同输入并切换同伴来源时，GLocalKD 翻判 378 次、OCGTL 翻判 0 次。GLocalKD 原始测试接口逐图输入。目录中给出了固定版本、训练命令和 [GOODAT 数值核查](results/inductive/goodat-probe/)。两套兼容性复验中，只有 BZR/COX2 的 GOODAT 检查点在各步均得到有限损失。
* [单类 GIN](results/one-class-gin/summary.csv)覆盖三对 TU 图和 IMDB-BINARY/REDDIT-BINARY 社交图。社交图使用训练期统计量时平均 AUROC 为 0.948。使用当前批统计量时，0、7 和 15 个 OOD 同伴对应 0.907、0.615 和 0.446。
* [原子属性图](results/attributed/summary.csv)每对训练三个 HGOOD。BACE/BBBP 的来源切换和不重叠重抽翻判率分别为 3.15% 和 3.06%，Tox21/HIV 为 8.32% 和 3.47%。标签表示图来自哪个数据集。

### HDFS 事件时间回放

每次拟合使用早期 8,192 个正常块训练，两个窗口共享 288,992 个测试块，其中 6,728 个为异常。固定模型和观察窗口，计算事件顺序与随机顺序之间的平均判决差异，再减去两种随机顺序之间的平均差异。每个拟合分别做 100 次全局打乱和 100 次小时内打乱。按全局打乱计算，60 秒和 300 秒窗口下 HGOOD 每千块平均多出 1.50、11.59 次翻判，GOOD-D 对应 2.78、7.24 次。跨窗口比较时，图内容、模型权重和阈值都发生了变化。[60 秒](results/stream-refit/) · [300 秒](results/stream-refit-300/) · [窗口构造](results/hdfs-300s/window.json)

```sh
mkdir -p rerun/stream60 rerun/stream300
cp -R results/stream-refit/hgood results/stream-refit/goodd rerun/stream60/
cp -R results/stream-refit-300/hgood results/stream-refit-300/goodd rerun/stream300/
python3 -B src/stream_refit.py replay --output rerun/stream60
python3 -B src/stream_refit.py replay --scores results/hdfs-300s --output rerun/stream300
```

脚本核对模型和图索引摘要，输出 `summary.csv` 与 `replays.csv`。早期超时调度实验使用 1,024 个正常块训练，详见[原始日志与调度复验](experiments/hdfs-event-time/README.zh.md)。

## 获取 TU 原始数据并复算规模控制

拓扑和同伴尺寸核查需要三对 TU 原始图，单类 GIN 重训还要两套社交图。下面用 curl 下载八份归档并核验。[TU 数据集](https://chrsmrrs.github.io/datasets/) · [SHA-256](data/SHA256SUMS)

```sh
(
  cd data || exit 1
  while read -r digest name
  do
    curl -fL --retry 3 "https://www.chrsmrrs.com/graphkerneldatasets/$name" -o "$name" || exit 1
  done < SHA256SUMS
  sha256sum -c SHA256SUMS
)
python3 -B src/multiseed.py verify --refit-original --output results/multiseed
python3 -B src/topology_audit.py --multiseed results/multiseed --output rerun/topology-audit
python3 -B src/multiseed_size_match.py --multiseed results/multiseed --output rerun/multiseed-size-match
python3 -B experiments/structural-lof/replay.py --output rerun/lof
diff -u experiments/structural-lof/results/decision-summary.csv rerun/lof/decision-summary.csv
```

* [目标拓扑控制](results/multiseed/topology-audit/)去除重合及重复拓扑，再对至少有 20 个节点的目标图按节点数精确匹配。此项 HGOOD 核查使用独立重抽。
* [同伴尺寸控制](results/multiseed-size-match/)将四种情形下七张同伴图的节点数多重集配平。三对数据各有 6/10、1/10、9/10 个划分满足互斥抽样条件，其他划分缺少所需图，保留为缺测。
* [结构 LOF](experiments/structural-lof/)沿用原始三个划分。存档中的同伴编号也用于 GLocalKD 和 OCGTL 的配对干预。

[八条测试路径审计](results/upstream-batching/)从锁定版本的源码推导 AIDS/DHFR 测试组批方式。结果描述相应代码路径，原论文实际执行时的参数可能不同。下列命令下载上游源码。已有对应版本时可加 `--checkouts DIR` 在本地核查。

```sh
python3 -B src/upstream_batching.py | diff -u results/upstream-batching/summary.csv -
```

## 重新训练

建议为训练单独准备 CUDA 环境。A100 主实验使用 Python 3.12.13、PyTorch 2.10.0+cu128、PyG 2.7.0、FAISS 1.13.2 和 NumPy 1.26.4。适配器另需安装 SciPy、scikit-learn 和 OGB。先下载上述 TU 文件，再获取以下版本。[训练记录](results/multiseed/hgood/runs/AIDS-DHFR-17.json) · [HGOOD 适配](HGOOD-replay.md) · [GOOD-D 适配](experiments/h200-nvl/external/README.md)

```sh
git clone https://github.com/Catfromuibe/HGOOD.git vendor/HGOOD
git -C vendor/HGOOD checkout --detach 609ec1f5ca12a42f8e81e12b8400e9db19f2cfbc
git clone https://github.com/yixinliu233/G-OOD-D.git experiments/h200-nvl/external/upstream
git -C experiments/h200-nvl/external/upstream checkout --detach 89d00d0784014571ec8ef40e2e5ae64293037984
export OUTDATED_IGNORE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B src/multiseed.py prepare --output rerun/new-tu
python3 -B src/multiseed.py check --output rerun/new-tu
python3 -B src/multiseed.py fit --refit-original --workers 3 --output rerun/new-tu
python3 -B src/multiseed.py verify --refit-original --output rerun/new-tu
python3 -B src/one_class_gin.py --train --output rerun/gin-trained
```

在训练和核验命令中都保留 `--refit-original`。省略它会沿用种子 17、41 和 73 的 H200 导出。复算新拟合时，给 CPU 分析命令传入 `--multiseed rerun/new-tu` 并使用新的输出目录。不同次 CUDA 训练的末位数值可能有差异。

### 带原子属性的分子图

在 HGOOD 训练环境中使用 RDKit 2025.09.6。适配器先校验 DeepChem 四个文件，选取 2 至 128 个原子的连通分子，按不含立体信息的规范 SMILES 在库内去重并删除跨来源重叠，每个来源最多取 4,096 张图。[筛选代码与校验值](src/attributed.py)

```sh
mkdir -p rerun/moleculenet
for file in bace.csv BBBP.csv tox21.csv.gz HIV.csv
do
  curl -fL --retry 3 "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/$file" -o "rerun/moleculenet/$file" || exit 1
done
for pair in BACE-BBBP Tox21-HIV
do
  python3 -B src/attributed.py --data rerun/moleculenet --pair "$pair" --device cuda --output rerun/new-attributed || exit 1
done
python3 -B src/attributed_audit.py --output rerun/new-attributed
```

### HDFS 重新训练

仓库已提供 60 秒图索引，原始划分见[数据构造说明](experiments/hdfs-event-time/DATA.zh.md)。以下命令从 Loghub 获取原始日志，用 C++17 编译器生成对应的 300 秒图索引，再在两个窗口分别训练两个检测器。复用已保存的 300 秒索引时，可跳过前两条命令，把最后两条命令中的 `rerun/hdfs-300s` 改成 `results/hdfs-300s`。[Loghub 原始数据](https://zenodo.org/records/8196385)

```sh
python3 -B experiments/hdfs-event-time/scripts/download.py
python3 -B src/stream_window.py --window 300 --output rerun/hdfs-300s
python3 -B src/stream_refit.py fit --output rerun/new60 --workers 2
python3 -B src/stream_refit.py replay --output rerun/new60
python3 -B src/stream_refit.py fit --scores rerun/hdfs-300s --output rerun/new300 --workers 2
python3 -B src/stream_refit.py replay --scores rerun/hdfs-300s --output rerun/new300
```

## 早期实验

H200 三划分复验的配对 AUROC 区间以已拟合模型为条件。第一个检查仅使用标准库，拓扑核查需要 TU 原始数据。[H200 实验](experiments/h200-nvl/README.zh.md) · [配对 AUROC](results/ranking-banks/paired-auroc.csv) · [训练长度](results/horizon/) · [历史回放](experiments/h200-nvl/hgood/history/) · [判决策略](experiments/h200-nvl/hgood/followup/) · [导出程序](src/exports/)

```sh
audit=experiments/h200-nvl/hgood/source-redraw-audit
python3 -B "$audit/redraw.py" | diff -u "$audit/summary.csv" -
python3 -B src/paired_auroc.py
python3 -B src/panel_response.py --output rerun/h200-panels
python3 -B src/swap_fallback.py --output rerun/h200-swap
python3 -B src/topology_audit.py --output rerun/h200-topology
```

初始 CPU 试验用双视图典型相关分析（CCA）编码器和图级对比项，使用 NumPy 2.2.6。最后一条命令生成 `exports/pilot-table.tex`。[试验结果](results/metrics.csv) · [区间](results/intervals.csv)

```sh
python3 -B src/run.py --output rerun/cca
python3 -B src/sensitivity.py --output rerun/cca
python3 -B src/paper_table.py rerun/cca/intervals.csv
```

<details>
<summary>初始 CCA 的设置、结果和补充核查</summary>

### 初始 CCA 试验结果

批大小为 16，每张目标图有 15 张同伴。“跨来源”比较全 ID 同伴与全 OOD 同伴。“ID 重抽”与“OOD 重抽”分别比较同一来源的两次独立抽样。每个种子、每张目标重复 12 次。下表的分母是配对判决次数，同一图可以出现多次。

| 训练来源 → OOD 来源 | 跨来源翻判 | 95% 条件区间 | ID 重抽翻判 | OOD 重抽翻判 | 三个种子的跨来源翻判率 |
|---|---:|---:|---:|---:|---|
| AIDS → DHFR | 649/21,600（3.00%） | 2.30–3.75% | 1.40% | 0.28% | 2.40、4.43、2.18% |
| BZR → COX2 | 284/4,536（6.26%） | 4.53–8.15% | 3.46% | 2.16% | 0.73、3.64、14.42% |
| ENZYMES → PROTEINS | 63/6,480（0.97%） | 0.41–1.68% | 0.79% | 0.74% | 0.46、1.71、0.74% |

相对于 ID 重抽，跨来源分别多出 1.61、2.80 和 0.19 个百分点。按目标记录编号聚类的 95% 百分位区间分别为 [1.03, 2.28]、[1.38, 4.25] 和 [−0.06, 0.50] 个百分点。重复抽 2,000 次，每次在 ID 与 OOD 层内各自重抽目标编号，并保留这个编号在所有种子与重复中的记录。区间以现有模型、阈值和同伴库为条件。其余批大小和单次种子的结果见 [metrics.csv](results/metrics.csv)；区间与独立目标数见 [intervals.csv](results/intervals.csv)。

| 数据对 | ID→OOD 同伴下的误报率 | ID→OOD 同伴下的检出率 | ID→OOD 同伴下的 AUROC | 固定参考 AUROC | 仅节点数 AUROC |
|---|---:|---:|---:|---:|---:|
| AIDS → DHFR | 5.88→1.71% | 0.00→0.32% | 31.41→89.03% | 13.05% | 92.33% |
| BZR → COX2 | 1.37→0.93% | 8.11→16.75% | 70.67→91.45% | 74.02% | 56.28% |
| ENZYMES → PROTEINS | 3.58→3.73% | 1.36→1.54% | 40.71→45.83% | 39.55% | 63.70% |

AIDS→DHFR 的 AUROC 上升了 57.62 个百分点，固定阈值下仍几乎检不出 OOD。BZR→COX2 的 OOD 检出率从 8.11% 升至 16.75%。实验标签表示数据来源；这些检出率描述的是来源识别。固定参考在所有同伴条件下对同一图输出相同分数。其检出能力取决于参考库、表示和阈值。

### 方法与边界

- 每个种子分别重排整个 ID 数据集。按照向下取整的 50%、15%、10%、10% 建立训练集、校准目标、校准同伴库、测试 ID 同伴库，其余作测试 ID 目标。测试 OOD 的目标和同伴从另一来源均匀无放回抽取，分别与 ID 目标和同伴库等大，各角色按原始图编号互斥。每种子三个任务的训练图各为 1,000、202、300 张，校准图各 300、60、90 张，测试目标各 600、126、180 张，每个测试集各半 ID/OOD。真实部署的 ID 比例可能不同。
- 将图简化成无向简单图，移除自环、去重边，保留孤立点。第一视图有 11 维，含节点数、边数、最大度的 log1p、度标准差及七个截断度频率。第二视图有 21 维，对二跳、三跳邻域壳层大小和节点所处三角形数，各取全图总和、均值、标准差、最大值、四分位数三项，再取 log1p。节点属性、化学键和原标签都未输入。两视图在训练 ID 上分别标准化，用正则 0.1 的 CCA 拟合 6 维线性投影并按行归一化。代码保存了投影、标准化参数和奇异值。没有 GIN、超边传播、训练原型和节点分数参与这次拟合。
- 设归一化两视图为 u 和 v，温度 T=0.2。同伴集合 C 给目标 i 的图级得分为 (log Σ exp(uᵢ·vⱼ/T) + log Σ exp(uⱼ·vᵢ/T))/2 − uᵢ·vᵢ/T，两项求和都取 j∈C。每个批次的同伴均唯一。对每个目标和每次重复独立抽取全 ID、另一组全 ID、混合、全 OOD、另一组全 OOD。混合分别使用 3/7、7/15、15/31 个 OOD 同伴。来源标签只用于构造实验环境和计算指标。
- 每次更换批大小（8、16、32）和种子（17、41、73）后，使用校准目标与单次随机 ID 校准同伴求阈值。阈值取升序第 ceil(0.95×(校准数+1)) 个数，严格超过才报 OOD。固定参考从训练集一次抽取 B−1 张，同样独立校准。规模基线用 |log(节点数)−训练 ID 的 log(节点数) 中位数|。所有阈值在测试前冻结；5% 是名义校准水平。
- 每张图的排名只在本次重复、同一条件、同一批大小和种子的整组测试目标中计算，AUROC 对同分计一半。报告为重复与种子平均。12 次重复直接进入翻判率分母。三批大小共 97,848 次混合条件顺序翻转校验，最大绝对分差 1.78×10⁻¹⁵，判决差异为零。原始同伴编号能由固定 RNG、库顺序和脚本重建。
- 每轮对照都固定目标表示，分数变化在此实现中来自同伴进入两个负项的求和。翻判还要求目标恰好越过阈值。CCA 与评分公式的组合对某些任务的来源判别较弱，结果能支持的结论限于这一组合。已抽取图之间可能包含相同或相近的分子、骨架或拓扑。

### 三项补充检查

**匹配同伴的节点数。** 每个种子在两个测试同伴库内按节点数分层。每层按较小侧数量随机一对一配对，每次抽七对，以每对的一侧组成纯 ID 批，另一侧组成同一节点数多重集的纯 OOD 批。每次重复重新配对，沿用原 B=8 的冻结阈值。三个任务的每侧同伴保留比例依次为 12.33%、37.50%、43.89%，翻判率依次为 1.11%、5.22%、1.54%。相应未匹配结果为 3.19%、6.33%、1.79%。共同支撑的变化会改变样本组成，故不能将差值全部归因于节点数。[每种子匹配覆盖与指标](results/matched.csv) · [逐图分数](results/matched-scores.csv.gz)

**排除具有相同输入描述符的目标。** 对 32 个输入特征统一取小数点后 12 位。排除与拟合、校准或任一同伴库内记录存在该向量重合的测试目标。三个任务分别保留 1,129/1,800、254/378、506/540 个目标出现次数，跨来源翻判分别为 350/13,548、253/3,048、63/6,072。过滤改变了 ID/OOD 比例，按两种来源等权后分别为 3.53%、7.41%、1.02%。这是在现有模型与同伴库上筛选目标的事后检查。骨架级隔离需另行切分、重训。[各来源、每种子分子分母](results/descriptor-overlap.csv)

**限定当前批次的修正幅度。** 令 f 为固定训练参考得分，s 为动态得分，取 f+clip(s−f,−c,c)，对每个 c 单独用 ID 校准。当 f+c≤阈值或 f−c>阈值，对所有同伴都能保证当前判决。事后探索 c∈{0, 0.25, 0.5, 1, ∞}。c=0.5 的可保证比例为 96.56%、93.39%、97.96%，实测翻判降至 1.19%、3.59%、0.77%。其中 AIDS→DHFR 全 OOD 同伴的 AUROC 从 89.03% 降到 25.64%，检出率降为零。BZR→COX2 的 AUROC 从 91.45% 降至 85.46%。此做法需要训练期可携带参考表示。参数没有在独立开发数据上定型。[各截断幅度、两种环境的误报与检出](results/clipped.csv)

### 判决改对和改错的次数

在 BZR/COX2 中，从 15 个 BZR 同伴改为 15 个 COX2 同伴时，4,536 次配对判决有 284 次翻转。按目标图的数据来源标记核对，245 次由错变对，39 次由对变错。只从 BZR 重新抽一组同伴，对应计数为 83 和 74。每次比较都保留第一次评分时的目标、模型与阈值。这个分母包含同图多次重抽和三个划分。运行 `python3 src/decision_changes.py` 可从原始评分重算所有三对数据的[逐种子双向计数](results/decision-changes.csv)。

[初始 CCA 试验脚本](src/run.py) 写入 [逐目标逐重复得分](results/scores.csv.gz)、[逐目标翻判次数](results/targets.csv)、[划分与固定参考成员](results/splits.csv)、[校准分数](results/calibration.csv) 和 [模型](results/models)。数据集名后冒号右侧为原始归档的 **1 起始** 图编号。scores 表的 ood 列是目标的二元标签，ood_score 列为使用全 OOD 同伴时的得分；id2、ood2 表示独立重抽。逐图记录和聚合结果均保留原始浮点精度。数据下载模板、归档 SHA-256、软件版本和随机种子见 [manifest.json](results/manifest.json)。[补充分析脚本](src/sensitivity.py) 生成区间、节点数匹配、描述符重合与截断结果。

完整 HGOOD 已在 A100-SXM4-80GB 上按归档划分独立训练。权重、训练历史、逐图得分和直接前向核验均保存在 [完整模型实验](results/full/)；[配对判决统计](results/full/decision-summary.csv) 区分更换来源与同来源重抽。[整机模型复查步骤](HGOOD-replay.md) · [回放程序](src/replay_full.py)

**同一异常召回率下的误报。** 在批大小 16 下，事后分别为每种规则取到 80% OOD 召回率的 ROC 工作点，同分组按所需比例线性插值。每个划分内先按一轮目标算误报率，再对三个划分、每个划分的十二次同伴重抽等权平均。在 BZR/COX2，15 个同伴全来自 BZR 时，将同伴修正限于 ±0.5 使误报率从 54.94% 降至 46.69%；全来自 COX2 时，同一规则使误报率从 14.37% 升至 23.59%。这些值使用测试标签来描述 ROC，部署阈值仍须单独校准。此分析沿用首轮结构编码器和图级评分项。[全部 216 行结果](results/matched-recall.csv) · [复算程序](src/matched_recall.py)

</details>
