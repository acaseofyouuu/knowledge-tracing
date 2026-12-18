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

三字段输入使用 CatBoost 和八状态隐马尔可夫模型，两者的答对概率分别占 75% 和 25%。CatBoost 使用题目难度、首答与重做、近期表现和相关知识点的练习历史。隐状态模型逐题更新学生可能处于各个掌握状态的概率。所有知识点均参与统计，同时保留目标题的知识点组合作为类别特征。遇到新题时，题目难度回退到训练集整体正确率，模型仍可利用已知知识点和学生历史。

课程任务书允许使用已完成作答的时间。历史记录可额外提供带时区的 `start_time` 和 `end_time`。当历史里已有有效结束时间时，接口按 60% 三字段模型、40% 历史节奏模型计算概率。后者读取此前的作答时长、相邻已完成作答间隔和近期表现。当前题只读取 `item_id` 和 `kc_ids`。时间分支权重保存在 `models/history_pace.joblib`。

在 772 名训练学生中，三字段模型留出 154 人选择参数，历史节奏模型留出 257 人选择参数，随后各自用全部训练学生重新拟合。训练 CatBoost 时按学生做五折交叉拟合，一名学生的题目难度特征来自其他折。三字段模型保存在 `models/mastery.joblib`，由 `predict.py` 离线加载。原来的历史逻辑回归保留作对照。

| 验证方法 | 预测数 | AUC | ACC |
| --- | ---: | ---: | ---: |
| 训练集题目正确率 | 23,670 | 0.7843 | 0.7955 |
| 答题历史逻辑回归 | 23,670 | 0.8085 | 0.8032 |
| CatBoost | 23,670 | 0.8148 | 0.8055 |
| CatBoost + 掌握状态（三字段） | 23,670 | 0.8159 | 0.8055 |
| 加入已完成作答的时间（课程工作簿） | 23,670 | 0.8180 | 0.8069 |

`make eval` 用已保存的参数和课程验证集生成 `reports/metrics.json`，在相同目标上同时报告带历史时间、仅三字段及基线的成绩。ACC 以概率大于等于 0.5 判为答对。

用 `make ablation` 或 `python -m src.ablation` 复现历史逻辑回归的历史长度对照和两个错判案例。默认模型的参数选择和单模型对照可分别通过 `python -m experiments.catboost_accuracy` 和 `python -m experiments.state_accuracy` 依次复现。[历史长度对照与错判分析](reports/ablation.md) · [准确率实验对照](reports/accuracy_comparison.md)

[v1.0 实验报告 PDF](reports/final_report.pdf) 汇总原版逻辑回归的实验结果。最终版的两种输入方式和成绩见[验证结果](reports/metrics.json)和[历史作答时间实验](reports/history_pace.md)。

对 3,981 次共同错判的分组统计、四种针对性改进和复现命令见[共同错题分析](reports/common_error_analysis.md)。
