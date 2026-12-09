# 使用完整 HGOOD 权重复查

核对的公开提交为 609ec1f5ca12a42f8e81e12b8400e9db19f2cfbc。该版本的仓库文件树及 GitHub Releases 没有发布模型权重或逐图嵌入。主实验的 CCA 权重由这次实验自行拟合。这里给出完整模型独立运行的接口。[仓库快照](https://github.com/Catfromuibe/HGOOD/tree/609ec1f5ca12a42f8e81e12b8400e9db19f2cfbc) · [Releases](https://github.com/Catfromuibe/HGOOD/releases)

## 获取可回放状态

1. 按 results/splits.csv 中指定的 pair 和 seed，只对 role=train 的训练 ID 记录拟合模型。原仓库加载器按自己的 90/10 方案取样，需按本研究的原始图编号映射改读。预先冻结训练轮次或仅用独立开发集选轮。保存模型状态、所有训练均值与标准差、训练集最终聚类中心及其密度、软件环境与修订差异。若只能取得作者用其他 ID 划分训练的权重，可据实际训练 ID 建立另一套与之隔离的校准与测试划分。
2. 公开入口实例化 HCL，而当前源码的类名为 HGOOD；两个类名引用都要核对。CPU 版 FAISS 环境需在进入 GPU 对象创建之前选择 IndexFlatL2，并将显式的 CUDA 设备和张量分配改为实际设备。检查后建的维度投影是否包含在优化器或加载的权重中。记录这些工程改动。原入口按测试 AUROC 选轮，在留出测试中请仅对锁定后的模型做本次回放。[入口实现](https://github.com/Catfromuibe/HGOOD/blob/609ec1f5ca12a42f8e81e12b8400e9db19f2cfbc/main.py) · [模型实现](https://github.com/Catfromuibe/HGOOD/blob/609ec1f5ca12a42f8e81e12b8400e9db19f2cfbc/model.py)
3. 冻结 model.eval()、原型与训练统计。对训练、校准和测试用到的所有图，导出经投影的 g_f 和 g_s。另将三个同伴无关的项合为 static_score。对自适应评分，按作者代码分别标准化 y_score_b、y_score_n 和 y_score_cross_modal 后相加，保留训练图级均值 g_mean 与标准差 g_std；普通求和模式直接将三个原分数相加，取 g_mean=0、g_std=1。导出过程中记录时间、模型版本、划分与硬件，检查非有限值和零范数。
4. 先在至少一批原始数据上比较逐图模型直接输出和回放程序的分量与总分。即使目标图单独编码，图级分量也须用至少一个同伴才能计算。完整模型在固定权重和原型下的预测为 static_score+(graph_component−g_mean)/g_std；如差异超出浮点容差，应先定位原型、归一化、batch normalization 模式或节点池化的差异，再解释测量值。

## 导出格式与执行

一个 NPZ 文件对应一个数据对与一个训练种子，均为普通数值或 Unicode 数组。graph_ids 使用与 splits.csv 相同的编号形式，例如 AIDS:1。行可任意顺序，需包含该划分涉及的全部图。train_ids 单独记录拟合模型实际使用的图标识。数组 g_f 与 g_s 均为 [图数, 投影维数]，static_score 为 [图数]，g_mean 与 g_std 为标量。回放器核对标注的拟合样本与划分，重建训练参考库与测试同伴抽样，并按独立 ID 校准集重新求整机阈值。

```python
np.savez("hgood-export.npz", graph_ids=graph_ids, train_ids=train_ids,
         g_f=graph_feature_view, g_s=graph_structure_view,
         static_score=static_score, g_mean=mean_g, g_std=std_g)
```

```bash
OPENBLAS_NUM_THREADS=1 python3 src/replay_full.py hgood-export.npz \
    --pair BZR-COX2 --seed 41 --batch 16 --out full-model-results
```

输出包括各测试图在五种同伴下的原图级分量、整机总分、阈值和固定参考整机结果，可从逐图表重新计算翻判率、误报率和检出率。接口已用 BZR→COX2 的已拟合 CCA 投影、零静态项、种子 41 和批大小 16 做端到端校验，主实验的 AUROC、翻判率及动态阈值在 10⁻¹² 容差内一致。真实 HGOOD 权重上的前向与回放一致性仍待验证。

## A100 实测与复现

本次已按下列顺序完成的各项记录见 [整机实验目录](results/full/)。启动前的配置和评估口径保存在 [PROTOCOL.md](results/full/PROTOCOL.md)。下列命令以种子 41 为例，从项目根目录执行。训练只读取该划分的 ID 训练集。公开入口存在类名和延迟初始化问题，实际适配、与原版逐项对照及梯度检查分别见 [训练代码](src/full_train.py) 和 [等价性检查](src/full_training_parity.py)。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python src/full_train.py --pair BZR-COX2 --seed 41 --epochs 400 --device cuda
python src/full_export.py results/full/checkpoints/BZR-COX2-41.pt --device cuda
python src/full_summary.py
```

导出脚本调用上游逐图前向函数，在完全相同的同伴集合上复核结果。阈值源于单独保留的正常校准图；固定参考对照另行校准。每种批大小分别校准，同一模型在同一批大小的不同动态同伴条件下共用阈值。输入图的原档编号、每一轮训练损失、原型、统计量、权重和逐目标分数均可追溯。软件与设备版本见 results/full/environment/。统计区间以目标图为单位，并保留重复抽样和跨种子的重合。
