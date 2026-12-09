# Same Graph, Different Verdict? Batch Effects in Graph Out-of-Distribution Detection

Can the other graphs in a batch change the alarm on a graph already scored by a frozen detector? This repository contains our paired tests of HGOOD and GOOD-D, with frozen splits, trained weights, per-target scores, calibration records and an event-time replay of the Hadoop HDFS benchmark.

## Reproduce the two redraw comparisons

The following commands run on a CPU with Python 3 using only its standard library. The first reads the scores for all nine batch-16 HGOOD fits. It compares changing the companion source with drawing new companions from the same source. The second reads per-block alarm counts and compares event-time order with repeated shuffles of the same blocks.

```sh
python3 experiments/h200-nvl/hgood/source-redraw-audit/redraw.py > /tmp/hgood-redraw.csv
diff -u experiments/h200-nvl/hgood/source-redraw-audit/summary.csv /tmp/hgood-redraw.csv
python3 experiments/hdfs-event-time/src/redraw_control.py
git diff --exit-code -- experiments/hdfs-event-time/scores/redraw-control.csv
```

## Find the evidence

| Question | Data and code |
|---|---|
| How often does the verdict flip? | [Frozen graph splits](results/splits.csv), [HGOOD per-target scores](experiments/h200-nvl/hgood/full/replay), [GOOD-D audit](experiments/h200-nvl/external/audit) |
| How does stability relate to recall? | [False alarms and recall](experiments/h200-nvl/hgood/followup), [threshold sensitivity](experiments/h200-nvl/hgood/threshold-sensitivity) |
| Does recent history affect the decision? | [Stream protocols, scripts and results](experiments/h200-nvl/hgood/history) |
| Does time order matter on recorded events? | [HDFS protocol and outcomes](experiments/hdfs-event-time/README.zh.md), [change relative to shuffle control](experiments/hdfs-event-time/scores/redraw-control.csv) |
| How do I run the original training and replay? | [Training adapter and replay guide](HGOOD-replay.md), [GOOD-D](experiments/h200-nvl/external/README.md), [A100 experiments](results/full), [H200 experiments](experiments/h200-nvl/README.zh.md) |

The [paper](paper/preprint.pdf) and its [LaTeX source](paper/) report graph-source switches separately from same-source redraws. The [Chinese project notes](README.zh.md) provide the split definitions and the earlier CPU experiments.

## Training inputs

For TU graphs, run the commands below from the repository root. The two upstream checkouts supply the exact model definitions imported by the adapters. The stored scores suffice for the redraw commands above.

```sh
(cd data && while read -r digest name; do curl --fail --location --retry 3 "https://www.chrsmrrs.com/graphkerneldatasets/$name" -o "$name" || exit 1; done < SHA256SUMS && sha256sum -c SHA256SUMS)
mkdir -p vendor
git clone https://github.com/Catfromuibe/HGOOD.git vendor/HGOOD
git -C vendor/HGOOD checkout --detach 609ec1f5ca12a42f8e81e12b8400e9db19f2cfbc
git clone https://github.com/yixinliu233/G-OOD-D.git experiments/h200-nvl/external/upstream
git -C experiments/h200-nvl/external/upstream checkout --detach 89d00d0784014571ec8ef40e2e5ae64293037984
```

For the HDFS raw input, run `python3 experiments/hdfs-event-time/scripts/download.py` with Python 3.11 or newer. It verifies the original Loghub archive. The [recorded scoring environment](experiments/hdfs-event-time/scores/requirements.txt) and study protocols accompany the published data. The original run manifests also enumerate machine-local logs and upstream inputs. [TU dataset catalogue](https://chrsmrrs.github.io/datasets/) · [Loghub data](https://zenodo.org/records/8196385)
