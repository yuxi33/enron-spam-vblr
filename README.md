# Enron-Spam 变分贝叶斯分类实验

本实验使用 28,997 封清洗去重后的邮件，比较变分贝叶斯 Logistic 回归（VBLR）、普通 Logistic 回归（LR）和多项式朴素贝叶斯（MNB）的分类表现。

## 代码与结果

- [模型实现](vblr.py) 包含变分参数更新、收敛判断及后验预测。
- [训练与验证](main.py) 包含特征构建、参数选择、模型训练和消融实验。
- [数据处理](corpus.py) 与 [单元测试](test_vblr.py) 可用于检查预处理及数值计算。
- [测试集指标](results/metrics.csv)、[小样本对照](results/learning_curve.csv) 和 [逐封预测对比摘要](results/paired.csv) 可直接查看。

测试集共 4,350 封邮件，分类阈值为 0.5，垃圾邮件为正类。

| 模型 | 准确率 | 精确率 | 召回率 | F1 |
| --- | ---: | ---: | ---: | ---: |
| MNB | 96.64% | 96.35% | 96.97% | 96.66% |
| LR | 97.89% | 97.06% | 98.76% | 97.90% |
| VBLR | 97.89% | 97.06% | 98.76% | 97.90% |

## 复现实验

测试环境为 Windows 和 Python 3.12.10。请在仓库根目录运行以下命令。单元测试使用模拟数据，无需下载邮件。

```bash
python -m pip install -r requirements.txt
python -m unittest -v
```

训练前，请从 [AUEB Enron-Spam 数据页](https://www2.aueb.gr/users/ion/data/enron-spam/) 下载 **preprocessed** 版本的六个压缩包，放入 `data/raw/`，保留文件名 `enron1.tar.gz` 至 `enron6.tar.gz`，无需解压。仓库仅提供代码和汇总结果。原始邮件和逐封预测文件保留在本地。

```bash
python main.py
python compare.py
python report_checks.py
```

## 实验约定

- `corpus.py` 仅读取 ham 和 spam 子目录的邮件文本，用目录确定标签。输入含主题与正文，
  去掉开头的 Subject 字段名，提取至少两个字母的英文词，规范化数字、@ 与货币符号。
  全局按规范化后的词序列去重，排除空文本及同文异标组。该规则可能合并仅数字不同的邮件。
- `main.py` 固定随机种子 42，按标签分层切分 70% 训练、15% 验证、15% 测试。
  每条记录仅归属于一个集合，但同一来源、相似模板或同一线程仍可能跨集合出现。
  词表和 IDF 只在训练集拟合。使用最多 1,000 个词项、对数词频、平滑 IDF 及 L2 归一化。
- 多项式朴素贝叶斯（MNB）使用非负 TF-IDF 权重，普通 Logistic 回归（LR）使用 L2 正则。
  按验证集对数损失选择平滑系数和正则化强度。所有模型均以垃圾邮件为正类，阈值固定为 0.5。
- `vblr.py` 手动实现分组平均场更新。截距先验为 N(0, 100)，词项共享精度 α，
  其先验为 Gamma(1, 10)，第二个参数是率。使用 Jaakkola–Jordan 二次下界和
  Cholesky 分解。采用 Anderson 加速，若外推导致下界下降则回退到普通坐标上升。
  普通更新的相邻下界相对增量小于 1e-6 时停止，最多 500 轮。设置 memory=0 可关闭加速。
  预测采用 Logistic-Gaussian
  积分近似。完整协方差计算需要一定时间。
- Fixed 固定 α 为先验均值 0.1。Mean 复用主模型的后验均值，省略预测方差修正。
  名称带 _dup 的实验在归一化后复制训练集文档频率最高的 50 列，不再归一化，
  保留原有超参数并重新拟合。重复列会影响特征尺度和正则化效果。

## 输出

- `results/data.json` 记录原始数据包摘要、清洗统计及各集合样本数，类别顺序为正常、垃圾。
- `results/validation_grid.csv` 记录基线选参结果，`metrics.csv` 记录验证与测试指标。
- `results/trace_*.csv` 记录每一轮的目标下界和精度参数。
- `results/pilot_unaccelerated.csv` 为首次试跑的普通坐标上升记录，200 轮尚未达到容差，
  未用于测试集评分。重新运行主程序不会覆盖这份记录。
- `results/*_predictions.npz` 仅含标签与预测概率，可用于复核各项指标。
- `python compare.py` 生成 `results/paired.csv`，逐封比较类别，并对 Brier 差值
  （VBLR 减对照）做 5,000 次配对重抽样。区间只反映固定模型下测试邮件的抽样变动，
  未纳入重新训练的不确定性或邮件线程相关性。
- `python figures.py` 可单独重新生成 `results/overview.png`，绘图需中文字体。
- `python report_checks.py` 从原始语料及测试集预测文件复核邮件长度、词项出现比例、
  LR 与 VBLR 的概率差异、临近分类阈值的样本量及两种模型的共同错判数。

## 可选的小样本实验

运行 `python learning_curve.py`。从原训练集分别分层抽取 100、500 和 1,000 封邮件，
每档重复三次。每次重新拟合 TF-IDF，LR 在原验证集按对数损失选取 C，VBLR 沿用主实验先验。
两模型共用每次抽样和原测试集。`results/learning_curve_runs.csv` 记录逐次结果，
`results/learning_curve.csv` 给出均值和样本标准差。小样本词表可能少于 1,000 词，
结果反映整套训练流程随样本量的变化。全量参照见主实验 `results/metrics.csv`。
