# 项目三 知识追踪

根据一名学生的历史作答和目标题的 ID、知识点，预测该学生答对目标题的概率。课程数据来自整理后的 DBE-KT22。

## 数据与复现

在 PyCharm 打开仓库目录，选择 Python 3.12 作为项目解释器。将课程发放的 `知识追踪_学生用.zip` 放在项目根目录。程序可直接读取压缩包，也支持解压后的 Excel 工作簿。若数据放在其他位置，通过 `COURSE_DATA` 指定路径，例如 `make eval COURSE_DATA=data/student.xlsx`。课程原始文件由 Git 忽略。

```sh
make setup
make course-check
make test
make eval
```

项目附带已用课程训练集拟合的基线和知识追踪模型参数。需要重新拟合时运行 `make train`，随后再运行 `make eval`。Windows 的 GNU Make 若名为 `mingw32-make`，用该命令替代 `make`。在 PyCharm 终端也可以直接运行：

```sh
python -m pip install -r requirements.txt
python -m src.evaluate check
python -m unittest discover -s tests -v
python -m src.evaluate train
python -m src.evaluate eval
```

`check`、`train` 和 `eval` 可在命令末尾接自定义数据路径。`make demo` 使用合成答题历史和已保存的参数，演示预测接口。

## 数据处理

保留课程预先划分的训练集和验证集。导入时检查必需字段、标签、按学生组织的连续 `step`，以及按带时区的结束时间和记录编号确定的作答顺序。每次作答保留全部知识点，并作为一个预测目标。验证集有两条作答的开始时间晚于结束时间，保留其已有顺序和标签。

| 划分 | 学生数 | 作答记录 |
| --- | ---: | ---: |
| 训练集 | 772 | 112,679 |
| 验证集 | 165 | 23,835 |

评测从每名学生的第 2 条记录开始。当前作答标签只用于计分，随后才进入该生后续预测的历史。

## 预测接口和验证结果

```python
from predict import predict

history = [{"item_id": 12, "kc_ids": [3, 5], "correct": 1}]
target = {"item_id": 18, "kc_ids": [6]}
probability = predict(history, target)
```

基线以训练集中目标题目的历史正确率作为预测概率，遇到未见过的题目时回退到训练集的整体正确率。参数保存在 `models/item_rate.json`。

知识追踪模型使用逻辑回归。它结合目标题目和知识点、学生的总体正确率、最近 10 题的表现，以及该题和相关知识点的历史练习表现。一道作答可以更新多个知识点的统计。预测含多个知识点的题目时，取这些知识点历史正确率的均值和最低值，并等权使用各知识点的标识特征。未见过的题目仍可使用已知知识点和学生历史来预测。训练使用 scikit-learn，预测由 `predict.py` 读取 `models/history_logistic.json` 中的权重在本地完成。

| 验证方法 | 预测数 | AUC | ACC |
| --- | ---: | ---: | ---: |
| 训练集题目正确率 | 23,670 | 0.7843 | 0.7955 |
| 答题历史逻辑回归 | 23,670 | 0.8085 | 0.8032 |

`make eval` 用已保存的参数和课程验证集生成 `reports/metrics.json`，在相同的预测目标上评测两个模型。ACC 以概率大于等于 0.5 判为答对。

用 `make ablation` 或 `python -m src.ablation` 比较完整历史与最近 20、50、100 条作答，并复现两个错判案例的统计摘要。[历史长度对照与错判分析](reports/ablation.md)

[期末实验报告 PDF](reports/final_report.pdf) 汇总数据处理、模型、验证结果、历史长度对照和错判分析。
