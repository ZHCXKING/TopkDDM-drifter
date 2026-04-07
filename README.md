Top-k DDM (Top-k Drift Detection Method) 是一个面向推荐系统的概念漂移检测框架。它将“Top-k 排名”转化为可监控的信号，并结合 DDM 触发告警，再通过可选的验证测试确认漂移，从而在不明显降低推荐质量的前提下及时触发再训练。

这份仓库包含：
1. Top-k DDM 的实现与对照漂移检测器
2. 基于合成数据与真实数据的实验脚本
3. 推荐模型（BPR/NCF/BiVAE）与漂移检测联动的评测流程

**项目结构**
- `src/Topk_DDM.py`：Top-k DDM 的核心实现（包含基础 DDM 与验证测试）
- `src/rec_models.py`：推荐模型与训练/打分工具（BPR/NCF/BiVAE）
- `src/other_drifter.py`：对照漂移检测器（BDDM/MWDDM/VFDDM）
- `experiment/experiment_synthetic.py`：合成漂移实验与参数调优
- `experiment/experiment_realdata.py`：真实数据实验（带再训练流程）
- `experiment/experiment_ablation.py`：Top-k DDM 消融实验
- `dataset/`：数据与预处理脚本（见下方说明）

**环境依赖**
建议使用 Python 3.10+。依赖见 `requirements.txt`：
```bash
pip install -r requirements.txt
```

**快速运行（示例）**
`main.py` 提供一个最小可运行的 Top-k DDM 漂移检测示例：
```bash
python main.py
```

**合成数据实验**
```bash
python experiment/experiment_synthetic.py
```
输出示例包括 `results.xlsx` 与 `alarm_positions_histogram.pdf`。

**真实数据实验**
```bash
python experiment/experiment_realdata.py
```
默认配置在脚本内的 `CONFIG` 字典中。脚本支持先调参再完整评测，也可以直接用默认参数。

**消融实验**
```bash
python experiment/experiment_ablation.py
```

**数据准备**
`experiment/experiment_realdata.py` 期望的数据路径：
- MovieLens: `dataset/ml-latest-small/ML100.parquet`
- Twitch: `dataset/twitch/twitch.parquet`

仓库内的 `dataset/data_process.ipynb` 提供了数据处理参考流程。

**Top-k DDM 设计要点（简述）**
1. 监控信号：将 Top-k 排名映射为软/硬错误信号并输入 DDM 监控。
2. 两阶段判断：DDM 预警/告警后，可选使用分类器验证漂移，降低误报。
3. 触发再训练：在真实数据实验中，漂移触发后会基于缓存窗口重新训练推荐模型。
