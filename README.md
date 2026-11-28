# 项目三 知识追踪

给定一名学生按时间排列的答题历史，预测下一题答对的概率。课程评测入口是根目录的 `predict(sequence)`。

## 在 PyCharm 中运行

1. 打开仓库根目录，选择 Python 3.11 或更新版本作为项目解释器。可以创建独立的 `.venv`。
2. 在 PyCharm 中运行根目录的 `demo.py`，或在终端执行 `python demo.py`。示例的预测概率为 `0.666667`。
3. 在终端执行 `python -m unittest discover -s tests -v` 运行测试。

有 GNU Make 时，也可用 `make setup`、`make demo` 和 `make test`。若 Windows 将 GNU Make 安装为 `mingw32-make`，用该命令替代 `make`。

## 当前进度

仓库包含合成的答题历史和一个用于验证接口的预测器。它用加一平滑计算历史正确率，即（答对次数 + 1）÷（历史长度 + 2）。`demo.py` 展示输入、输出和本地运行方式。合成样例只用于检查程序，课程指标等正式数据接入后再评测。

收到课程数据后，先确认评测接口是否提供下一题信息，再按学生划分数据，实现 BKT 和 IRT 基线，训练模型并完成 `make eval`、消融实验和报告。课程原始数据可放在本地 `data/`，该目录由 Git 忽略。
