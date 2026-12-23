# When does readout expansion suffice in recurrent continual learning?

Fan Bai · School of Equipment Engineering, Shenyang Ligong University

[Manuscript PDF](manuscript/journal.pdf) · [中文数学推导与结果](report.md) · [Release readout-v1.0.0](https://github.com/snow-wind-001/M-bius-Quantum-Ring-Network/releases/tag/readout-v1.0.0) · [Citation](../CITATION.cff)

The experiments use legal 10×10 Go histories with identical terminal boards. They test whether an online learner needs more memory, another readout, or a different decision about when to expand. They do not establish an increase in playing strength. This repository contains the research manuscript and its supporting materials.

## Reproduce the paper

| Download | Contents |
| --- | --- |
| [supplement.zip](https://github.com/snow-wind-001/M-bius-Quantum-Ring-Network/releases/download/readout-v1.0.0/supplement.zip) | Standalone Python programs, seeds, per-stream decisions, game traces, numerical checks, README and SHA256SUMS |
| [journal-source.zip](https://github.com/snow-wind-001/M-bius-Quantum-Ring-Network/releases/download/readout-v1.0.0/journal-source.zip) | Editable LaTeX manuscript, bibliography and vector figures |
| [artwork.zip](https://github.com/snow-wind-001/M-bius-Quantum-Ring-Network/releases/download/readout-v1.0.0/artwork.zip) | Thirteen numbered vector figures, captions and figure data |
| [SHA256SUMS](https://github.com/snow-wind-001/M-bius-Quantum-Ring-Network/releases/download/readout-v1.0.0/SHA256SUMS) | Checksums of the release files |

For the standalone reproduction, extract the supplement into a new directory. Run the following from its root using a Python environment with the dependencies in requirements.txt. The recorded runs used Linux, CPython 3.12.11 and PyTorch 2.8.0 on CPU. Keep assertions enabled. No external datasets or model weights are required.

~~~bash
sha256sum --quiet -c SHA256SUMS
export PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 audit_paper.py --output recount.json
python3 audit_go23.py
python3 artifact/staircase.py
python3 artifact/old_stairs.py
python3 analysis/go24_report.py
python3 analysis/go24_cube.py --summarize
~~~

The archive README separates checks using archived results from full retraining. The latter regenerates the data and can overwrite outputs. The standalone package calls the model package learner. In the full repository it is named mqr.

## Run from a checkout

From the repository root, these commands test the model, rebuild the supplement and typeset the article. The paper build needs pdfLaTeX, BibTeX, TikZ and the standalone class. The journal source archive is sufficient for rebuilding the paper alone.

~~~bash
export PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 -m unittest discover -s . -p 'test_go2[01234]*.py'
python3 docs/manuscript/artifact/bundle.py docs/manuscript/supplement.zip
bash docs/manuscript/build.sh journal
python3 docs/manuscript/artifact/package_article.py
~~~

## 研究范围与复核入口

| 研究问题 | 实现和记录 |
| --- | --- |
| 历史查询及在线路由 | [Go21 实验](../analysis/go21_report.md) · [Go22 实验](../analysis/go22_report.md) |
| 共享状态和读出的表达边界 | [正文证明](manuscript/journal/theory.tex) · [阶梯界构造](manuscript/journal/staircase.tex) · [65 档穷举](manuscript/artifact/results/staircase.json) |
| 32 条新流的配对复验 | [计划](../analysis/go23_plan.md) · [训练](../experiments/go23_expansion.py) · [结果](../analysis/results/go23.json) |
| 重排、均衡拆组和首次准入干预 | [追加计划](../analysis/go24_plan.md) · [原始重排](../experiments/go23_bridge.py) · [干预程序](../experiments/go24_review.py) · [逐流对照](../analysis/results/go24.json) |
| 全域复核与容量实验 | [46,762 个检查点](../analysis/results/go24_cube.json) · [2,048 次容量拟合](manuscript/artifact/results/capacity.json) |

Go24 沿用已查看过的 32 条流。严格均衡拆分后，私有环加混合读出的联合通过数由 32/32 降至 3/32。对首次 D 决策进行诊断性干预后，29 条失败流全部恢复。干预预先知道目标任务和时机。相关比较属于探索性分析，没有增加独立样本量。

## 图件与原始数据索引

| 图 | 阅读重点 | 数据或程序 |
| --- | --- | --- |
| [1 围棋干预样本](manuscript/figures/quartet.pdf) | 同一棋面、四种合法历史及相反标签 | [逐手坐标与掩码](manuscript/figures/quartet.csv) |
| [2 网络总图](manuscript/figures/network.pdf) | 训练后的基础环和新增环、路由与四个实际输出 | [前向跟踪](manuscript/figures/network_trace.json) |
| [3 正交环细节](manuscript/figures/cell.pdf) | 三组旋转、每次写入的状态、跨区乘积 | [逐事件重算](manuscript/figures/network_trace.py) |
| [4 在线选择](manuscript/figures/admission.pdf) | 反馈时序及首次 C 和 D 的候选比较 | [监测面板计数](manuscript/figures/network_trace.json) |
| [5 共同输入与离线重拟合](manuscript/figures/bound.pdf) | 一般界、精确阶梯和读出恢复 | [数值重算](manuscript/figures/plot_bound.py) |
| [6 教学次序与分支准入](manuscript/figures/bridge.pdf) | 主要结论的压力测试 | [分组与准入](../analysis/results/go24.json) · [系数复核](../analysis/results/go24_features.json) |
| [7 固定读出对照](manuscript/figures/teaching.pdf) | 乘积特征和分组的影响 | [原始均值与区间](manuscript/artifact/results/teaching_summary.json) |
| [8 写入长度与容量](manuscript/figures/capacity.pdf) | 只问首位与迟到的位置查询 | [八种编码器](manuscript/artifact/results/capacity.json) |
| [9 锚点与全域](manuscript/figures/cube.pdf) | 分类错误与保护余量的差异 | [全域统计](manuscript/artifact/results/cube_summary.json) |
| [D.1 跨种子对照](manuscript/figures/evidence.pdf) | 学习新任务与保留旧行为的关系 | [种子级数据](manuscript/figures/evidence.csv) |
| [D.2 旧能力轨迹](manuscript/figures/trajectories.pdf) | 两种教学顺序下的 33 个检查点 | [绘图与核对](manuscript/figures/plot_evidence.py) |
| [D.3 约束投影](manuscript/figures/projection.pdf) | 154 维参数空间中的实际二维截面和 16 个锚点余量 | [向量与法向量](manuscript/figures/projection.json) |
| [D.4 静默延迟](manuscript/figures/delay.pdf) | 可恢复性、分类正确率和余量随延迟的变化 | [探针结果](manuscript/figures/delay.csv) |

图 1 至 4 对应第三批混合任务的第 10401 号种子。图 D.3 对应第二批反向任务第 10301 号种子的首次适应更新。单次轨迹用于解释机制，统计比较另按数据种子配对。图中所有实验数值均可由录入的实验数据或确定性计算复查。中文页面使用 PNG 预览，期刊正文和独立图件均使用矢量 PDF。

## Use and attribution

The original software is available under the [MIT License](../LICENSE). The manuscript, figures and experiment records are separate research materials. The bundled elsarticle class and bibliography style retain their LaTeX Project Public License notices. Use the [citation metadata](../CITATION.cff) to cite this version. The manuscript describes AI assistance in Section 5, the figure captions and the declaration before the references.
