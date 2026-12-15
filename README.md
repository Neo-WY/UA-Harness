# UA-Harness

基于报告实现的 Python 研究核心库，Python 3.10+，运行时仅使用标准库。

## 运行

在项目目录执行（PowerShell）：

```powershell
$env:PYTHONPATH = "$PWD\src"
python -m unittest discover -s tests -v
python -m ua_harness.cli examples/ordering.json --output examples/ordering-result.json
```

也可 `python -m pip install -e .` 后使用 `ua-harness examples/ordering.json`。

## 结构

- `belief.py`：联合粒子与权重、对数域更新、有效粒子数、观测 family 去重。
- `calibration.py`：离线高斯残差拟合与校准注册表持久化。
- `program.py`：白名单 DSL、程序后验混合、答案分布和熵。
- `control.py`：后验预测采样、假设更新、可靠性加权的信息收益减成本。
- `harness.py`：工具/冻结模型协议、预算闭环、终止和执行轨迹。
- `evaluation.py`：Accuracy、ECE、Brier、Risk-Coverage。
- `cli.py`：JSON 实验输入和结果导出。

## 接入真实实验

1. 在独立 calibration split 收集工具输出与标注，使用 `ResidualModel.fit` 保存校准模型。残差定义为 observed - truth；从测量反推状态时必须减去残差。不能使用测试标注校准。
2. 由初始声学工具构建 `Belief(particles, weights, families)`。每个粒子是一整个声学世界，共享的声源/分离假设应在同一个粒子内生成，不能把各个变量边缘分布独立拼接。将初始证据的 family 写入 families。
3. 实现 `Tool.observe(audio, action)`，返回实际测量值。工具应在适配器内负责音频裁剪、模型加载、超时及时间坐标还原。family 必须包含工具算法、音频标识、区域和预处理；不同名称不能用于绕过重复证据去重。
4. 提供 `Program` 列表及概率。自由语言编译器可在外部实现，但输出必须通过白名单程序构造校验；目前内置编译器仅解析明确 DSL，不会假装理解任意自然语言。
5. 可注入 `Reasoner.answer(audio, question, evidence)` 对开放问题或粒子支持不足执行冻结模型回退。没有 reasoner 时明确拒答。模型文本置信度不要冒充声学后验概率。
6. 调用 `Harness.run`。budget 只计算本次闭环动作成本；初始感知成本需在调用前从总预算扣除并另行记录。返回 trace、分布、停止原因、工具成本和处理音频秒数。

DSL 的变量采用扁平键，如 `dog.start`、`dog.count`、`speaker_a.pitch`。COUNT 读取粒子中的潜在整数计数，而不是计算 detector 切片数量；DURATION 接收 start/end；OVERLAP 接收 a.start/a.end/b.start/b.end。ARGMIN/ARGMAX 相等时输出 tie。MEAN_PITCH 接收预先估计的均值变量；它不会自行分析音频。

## 已实现范围和限制

这是报告核心机制的可运行研究实现，不是已集成所有音频模型的完整实验平台。示例为明确标记的合成粒子与记录观测，不读取真实 WAV，不提供真实声源分离、ASR、语义事件识别或 LALM 权重。用户需接入这些模型及实际校准数据，才能执行真实音频任务。

当前观测模型为单变量高斯误差；联合粒子保留先验相关性，但不同 family 的测量似然条件独立仍是建模假设。具有共享误差的观测须合并 family 或扩展为联合观测模型。尚未实现 categorical confusion calibration、isotonic/Platt、条件噪声、多变量联合 likelihood 和粒子 rejuvenation。低 ESS 会停止并回退，避免有限粒子支持造成虚假自信。

初始高置信分布允许直接停止；后续需同时满足相邻分布稳定条件。信息收益为 Monte Carlo 估计，存在采样误差；固定 seed 保证同输入可复现。无法从有限粒子推出未覆盖的世界。

未复现 AuTAgent、Think2Listen 等论文基线，未下载 benchmark，也未验证报告的文献新颖性或准确率提升。评估模块可用于后续真实实验，不能把演示输出作为论文结论。

## 审查更新

详见 [AUDIT.md](AUDIT.md)。2026-12-15 复查修复了间接相关证据筛选、risk-coverage 标签排序泄漏等问题；现有 23 项测试通过。该结果不代表真实音频端到端功能完成。连续值答案语义、初始状态生成、自然语言编译和真实模型接入仍是未完成项。
