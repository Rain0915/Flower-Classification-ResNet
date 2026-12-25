# 花卉分类与正则化实验

ResNet‑18 transfer learning · Five flower classes · PyTorch

用两阶段微调完成分类，再固定划分，逐项比较权重衰减、Dropout、BatchNorm 和早停。五类分别为雏菊、蒲公英、玫瑰、向日葵、郁金香。

![五组实验对比](results/ablation.png)

## 如何读结果

原实验共 2,746 张有标签图片。按 ImageFolder 顺序建立索引，用 NumPy 随机种子 42 打乱，取前 549 张验证，剩下 2,197 张训练。另有 924 张无标签图片只用于预测。两阶段 train.py 使用全部有标签图片，不用于报告留出验证准确率。

| 分类头或策略 | 历史最高验证准确率 | 最后一轮验证损失 |
|---|---:|---:|
| 基线 | 95.08% | 0.2595 |
| 权重衰减 0.0001 | 93.99% | 0.2307 |
| Dropout | 93.99% | 0.1972 |
| BatchNorm | 94.72% | 0.1916 |
| 早停 | 95.08% | 0.2595 |

[原始日志和曲线](results/history)记录了训练峰值。模型保存的是结束时的状态，触发早停时可恢复最低损失状态。复测保存的 BatchNorm 权重，准确率 **93.81%**，宏平均 F1 为 **0.9379**。玫瑰召回率 83.93%，是五类中最低的。单次划分不能确定策略间差异是否稳定。

![混淆矩阵](results/confusion.png)

[分类报告](results/report.txt) · [离线重画对比图](summarize.py)

## 快速开始

建议使用 Python 3.10，在仓库根目录创建并激活独立虚拟环境。安装依赖后，以下检查无需原始数据或训练权重。

```
python -m pip install -r requirements.txt
python -m unittest -v
```

## 训练与单图预测

原课程划分与权重不随仓库分发。将有权使用的图片按 all_flowers/train/类别名/文件.jpg 放置，另把无标签图片放入 all_flowers/test/。原训练集中 daisy、dandelion、rose、sunflower、tulip 依次为 501、646、497、495、607 张。使用其他划分时结果不可直接对比。首次训练需要下载 ImageNet 权重。

```
python train.py
python sample.py
python predict.py all_flowers/test/Image_1.jpg
```

train.py 冻结主干训练 2 轮，解冻后微调 5 轮，写出 model.pt 与 predictions.csv。sample.py 从预测表采样生成 pred_samples.png。替换示例文件名即可预测其他图片。

## 复现实验

```
python experiment.py
python experiment.py --wd 0.0001
python experiment.py --dropout
python experiment.py --bn
python experiment.py --early_stop
python summarize.py runs
python predict.py --weights runs/model_WD0.0_DO0_BN1_ES0.pt
```

最后一行按权重中的配置重建验证集。需保持图片内容与排序不变。省略 summarize.py 的目录参数可直接重画历史图。以上训练默认写入 runs/，重复同参数运行会覆盖同名输出。可用 --out_dir 指定新目录。训练流程另用 20 张训练图和 12 张预测图做过小规模验证。
