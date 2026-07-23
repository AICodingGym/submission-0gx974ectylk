# Automated Essay Scoring 2.0 — 完整分析报告

## 一、数据字段

根据 description.md，数据非常简洁：

**train.csv**（训练集）：
- `essay_id` — 作文唯一 ID
- `full_text` — 完整作文文本
- `score` — 评分（1-6 整数）

**test.csv**（测试集）：
- `essay_id` — 作文唯一 ID
- `full_text` — 完整作文文本（无 score）

**sample_submission.csv**：
- `essay_id`, `score`

从提供的 test.csv 内容看，文本是学生议论文，主题涉及：Face on Mars、Seagoing Cowboys、Driverless Cars、Venus exploration、Electoral College、Facial Action Coding System、Car-free cities 等 6-8 个固定 prompt（与 ASAP-AES 数据集一致）。

## 二、样本数量

- **训练集：15,576 篇**（description 称约 24k，实际公开 train 为 15,576）
- **测试集：1,731 篇**（description 称 rerun 约 8k，当前公开 test 为 1,731，隐藏 private test 更大）
- **essay_id 无重复、无缺失、train/test 无泄漏**
- `full_text` 无空值

## 三、标签分布（类别不均衡明显）

| score | 数量 | 占比 |
|---|---|---|
| 1 | 1,124 | 7.22% |
| 2 | 4,249 | 27.28% |
| 3 | 5,629 | **36.14%** |
| 4 | 3,563 | 22.87% |
| 5 | 876 | 5.62% |
| 6 | 135 | **0.87%** |

**类别不均衡严重**：score 3 占近 4 成，score 6 仅 0.87%（135 篇），score 1/5 也属少数类。长尾在两端。预测时两端类容易漏掉，需在损失函数/采样/阈值上专门处理。

## 四、文本长度分布

| 指标 | 字符数 | 词数 |
|---|---|---|
| min | 712 | 150 |
| median | 1,925 | 345 |
| mean | 2,074 | 369 |
| max | 20,459 | 1,656 |
| 95 分位 | 3,723 | 652 |

**长度与分数强相关**（一个极强的信号）：

| score | 平均字符数 | 平均词数 |
|---|---|---|
| 1 | 1,511 | 267 |
| 2 | 1,443 | 259 |
| 3 | 1,979 | 354 |
| 4 | 2,684 | 475 |
| 5 | 3,608 | 628 |
| 6 | 4,491 | 767 |

分数越高 → 文本越长、词汇越丰富。这提示**长度类统计特征**在梯度提升模型里会很有效，同时 Transformer 要注意 `max_length` 设置（≥512 token 才能覆盖多数文本，长文需截断或滑窗）。

## 五、各 prompt 的难度差异

| prompt | 样本数 | 平均分 |
|---|---|---|
| seagoing | 1,229 | 2.53（最易低分） |
| venus | 2,561 | 2.85 |
| mars | 1,336 | 2.95 |
| electoral | 1,713 | 3.03 |
| facial | 1,912 | 3.11 |
| carfree | 1,307 | 3.11 |
| driverless | 2,800 | 3.25（最易高分） |

不同 prompt 的评分基线不同（driverless 偏高、seagoing 偏低），**prompt-aware 建模很有价值**（如加入 prompt one-hot，或按 prompt 分组/分层）。

## 六、评分规则可能来源

- 评分依据是 **Holistic Scoring Rubric**（整体性评分量规，1-6 分），见 description.md 中的 rubric 链接。
- 评分维度通常包括：内容/观点展开、组织结构、语言流畅度、语法拼写、词汇、细节支撑等。
- 评估指标为 **Quadratic Weighted Kappa (QWK)**，衡量"预测分"与"真实分"的有序一致性，对"差 1 分"的惩罚小于"差 3 分"，因此**有序回归**比纯分类更贴合该指标。

## 七、关键技术约束

- **Code Competition**：提交通过 Notebook，**无外网**，CPU/GPU Notebook 均 ≤ 9 小时，提交文件必须命名为 `submission.csv`。
- 允许使用公开外部数据与预训练模型（需离线打包）。
- 另设 **Efficiency Prize**（CPU only，兼顾运行时间与 Kappa）。
- 本机无 GPU，但 192 CPU / 1.5TB 内存，适合做：CPU 特征工程、LightGBM 多折训练、伪标签生成、推理后处理调优。

---

## 八、完整解决路线

### 阶段 0：环境与基础设施
- 安装 `pandas numpy scikit-learn lightgbm xgboost`（CPU 基线）。
- 搭建统一的 CV 管线：**StratifiedKFold(k=5, 按 score 分层)**，固定随机种子，所有模型在同一折划分上比较 QWK。
- 搭建离线评估脚本：输出每折 QWK + OOF QWK（用 `sklearn.metrics.cohen_kappa_score(weights='quadratic')`）。

### 阶段 1：Baseline（快速跑通，建立下界）
**目标**：跑通端到端，建立可比较的基线。

- **模型**：TF-IDF（word 1-3gram + char 3-5gram）+ LightGBM 多分类。
- **特征**：仅 TF-IDF 稀疏向量。
- **后处理**：argmax 取整数 score。
- **预期 QWK**：~0.70-0.75。
- 价值：验证管线、拿到 OOF 用于后续 stacking。

### 阶段 2：强特征 + LightGBM（CPU 高分单模）
**目标**：用领域特征逼近 Transformer 单模水平。

特征工程（按类别）：
1. **长度统计**：字符数、词数、句数、平均句长、段落数、最大段落长度。
2. **词汇丰富度**：TTR（型符比）、独特词数、 lexical diversity、词长均值、复杂词（≥3 音节）比例。
3. **可读性**：Flesch-Kincaid、Gunning Fog、SMOG、自动可读性指数（`textstat`）。
4. **语法/错误**：拼写错误数（`pyspellchecker`）、标点密度、大写错误、重复词比例。
5. **结构特征**：连接词数量（however/therefore/because 等）、过渡词密度、第一人称比例、问句数、引号数。
6. **prompt 相关特征**：用关键词命中识别 7 个 prompt → one-hot；每个 prompt 内的长度 z-score；prompt 与文本的 TF-IDF 相似度。
7. **句法（可选）**：spaCy 依存深度、名词/动词比、从句数。
8. **情感/质量**：情感极性、主观性。

- **模型**：LightGBM（multiclass 或 ordinal），5 折，类别权重 `class_weight='balanced'` 或按 `1/freq` 加权。
- **后处理**：对 OOF 概率做**阈值搜索**（6 类有 5 个阈值，用 Nelder-Mead 或网格搜索最大化 QWK），这一步通常能稳定带来 +0.01-0.03。
- **预期 QWK**：~0.78-0.82。

### 阶段 3：Transformer 单模（Kaggle GPU 上训练）
**目标**：拿到最强单模的 OOF 与 test 预测。

- **骨干**（按优先级，离线权重）：
  1. `deberta-v3-large` / `deberta-v3-base`（该赛题历史上的 SOTA 骨干）
  2. `deberta-v2-xlarge` / `roberta-large`
  3. `microsoft/deberta-v3-small`（效率奖候选）
- **任务头**：6 类有序回归。两种实现：
  - **分类头**：6 类 softmax + 有序损失（如 CORN/CORAL 或 ordinal-cross-entropy）。
  - **回归头**：输出 1 个连续值，MSE/Huber loss，推理时 round 到 [1,6]。
  - 经验上**分类头 + 阈值优化**通常最优，但回归头更稳。
- **输入**：max_length=1024（deberta-v3-large 可覆盖 ~70% 全文）；长文用**头部截断**或**滑窗取首尾**。部分高分方案用 1536/2048 长度。
- **训练**：
  - 5 折 StratifiedKFold，每折独立训练，取 OOF + test 平均。
  - 优化器：AdamW + cosine LR，lr=1e-5~2e-5，epochs=3~5，batch=8~16 + grad accumulation。
  - 损失：`CrossEntropyLoss(weight=class_weight)` 或 **BCE ordinal loss**。
  - AWP / Mixup / 对抗训练可提分。
  - **Prompt-aware**：把 prompt id 作为额外特征拼到 [CLS] 后，或按 prompt 分组训练。
- **后处理**：每折 OOF 做阈值优化；多折概率平均后再做一次全局阈值优化。
- **预期 QWK**：~0.83-0.86（单模）。

### 阶段 4：集成（冲榜核心）
**目标**：多模型多样性叠加，最大化 QWK。

- **多样性来源**：
  1. 不同骨干：deberta-v3-large + deberta-v3-base + roberta-large + electra-large。
  2. 不同任务头：分类头 vs 回归头 vs ordinal head。
  3. 不同输入长度：512 / 1024 / 1536。
  4. 不同 seed / 不同折划分。
  5. 不同模态：Transformer + LightGBM(TF-IDF+统计特征)。
- **集成方式**：
  - **概率平均**（按验证集表现加权）。
  - **Stacking**：用 LightGBM 作为 meta-learner，把各基模型的 6 维概率 + 统计特征作为输入，在 OOF 上训练，再预测 test。
- **后处理**：集成输出后再做一次**阈值优化**（关键步骤）。
- **预期 QWK**：~0.85-0.87+。

### 阶段 5：进阶提升手段（可能提升 leaderboard 的方法）

1. **Pseudo Labeling（伪标签）**：用强模对 test 预测，取高置信样本作为伪标签加入训练集重训，可提 +0.005~0.01。
2. **外部数据**：ASAP-AES 原始数据集（2012）、Feedback Prize 系列、PERSUADE 2.0（同一来源的写作语料）可用于预训练/微调，需注意分布对齐。
3. **预训练/继续预训练**：在 PERSUADE + ASAP 上对 deberta-v3 做 domain-adaptive pretraining（MLM），再微调，常带来 +0.01~0.02。
4. **长短文分别处理**：短文单次前向；长文用滑窗/分句后 pooling，或 Longformer/BigBird 长上下文模型。
5. **Prompt-specific 模型**：为每个 prompt 训练专门模型（数据量少的 prompt 合并），再按 prompt 路由预测，捕捉 prompt 内的评分细微差异。
6. **有序回归损失**：CORN / CORAL / Ordinal Entropy，比普通 CE 更贴合 QWK，常稳定 +0.005。
7. **阈值优化与整数规划**：不仅优化 5 个阈值，还可在 test 上做"分布对齐"——让预测分布接近训练分布（防止过拟合到 OOF），兼顾 QWK。
8. **对抗鲁棒**：AWP、R-Drop、multi-sample dropout，提升泛化。
9. **CV 策略**：除按 score 分层外，可按 prompt+score 联合分层，保证每折 prompt 分布一致，OOF 更可信。
10. **效率奖路线**：若同时冲 Efficiency Prize，用 `deberta-v3-small` + 量化 + ONNX，单模即可有竞争力且 CPU 可跑。

## 九、实验顺序（建议）

| 顺序 | 实验 | 预期 OOF QWK | 用途 |
|---|---|---|---|
| 1 | TF-IDF + LightGBM 基线 | 0.70-0.75 | 跑通管线、拿到下界 |
| 2 | 统计特征 + LightGBM + 阈值优化 | 0.78-0.82 | 强 CPU 单模、stacking 元特征 |
| 3 | DeBERTa-v3-base 单模(5折) | 0.80-0.83 | 验证 GPU 管线 |
| 4 | DeBERTa-v3-large 单模(5折, len=1024) | 0.83-0.85 | 主力单模 |
| 5 | 阈值优化 + prompt 特征 | +0.01-0.02 | 快速提升 |
| 6 | 多骨干集成(LGBM + 多 Transformer) | 0.85-0.87 | 冲榜 |
| 7 | Pseudo Label + 外部数据预训练 | 0.87+ | 最终冲刺 |

## 十、下一步建议

1. 先安装 CPU 依赖（pandas/sklearn/lightgbm/xgboost/textstat/spacy），在本机跑通**阶段 1-2**（TF-IDF + 统计特征 + LightGBM + 阈值优化），拿到一个 ~0.80 的强 CPU 基线作为后续 stacking 的元特征与可对照基准。
2. 同时准备 Kaggle GPU Notebook 模板，跑通**阶段 3** DeBERTa-v3 单模。
3. 所有实验固定同一 5 折划分，记录 OOF QWK 与 test 预测，便于后续 stacking 与伪标签。
