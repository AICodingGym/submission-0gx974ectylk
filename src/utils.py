"""
共享工具模块
============

供阶段 2/3/4 复用的通用功能：
  - seed_everything        : 固定随机种子（含 NPU 侧）
  - compute_qwk            : 二次加权 Kappa
  - optimize_thresholds   : 在 OOF 概率上搜索 5 个阈值，最大化 QWK
  - proba_to_labels_by_thr: 按阈值把连续得分切成整数 score
  - detect_prompt          : 用关键词命中识别 7 个 prompt（返回 0..6, -1=未知）
  - PROMPT_NAMES           : prompt 名称列表

对应 report/report.md 阶段 2/3 的后处理与 prompt-aware 部分。
"""

import os
import random

import numpy as np


# ----------------------------------------------------------------------------
# 评分取值范围（1-6 整数）
# ----------------------------------------------------------------------------
SCORE_MIN = 1
SCORE_MAX = 6
CLASSES = np.arange(SCORE_MIN, SCORE_MAX + 1)  # [1, 2, 3, 4, 5, 6]
N_CLASSES = len(CLASSES)


# ----------------------------------------------------------------------------
# Prompt 识别（对应 report 五、各 prompt 的难度差异）
# 7 个 prompt 来自 ASAP-AES 数据集，关键词按高频且具识别性的词组选取。
# ----------------------------------------------------------------------------
PROMPT_NAMES = [
    "driverless",   # 0  Driverless Cars Are Coming
    "seagoing",     # 1  A Cowboy Who Rode the Waves / Seagoing Cowboys
    "venus",        # 2  The Challenge of Exploring Venus
    "mars",         # 3  Unmasking the Face on Mars
    "electoral",    # 4  Electoral College
    "facial",       # 5  Making Mona Lisa Smile / Facial Action Coding System
    "carfree",      # 6  Car-free cities / Limiting car usage
]

# 每个 prompt 的关键词（小写子串匹配，命中即判该 prompt）
_PROMPT_KEYWORDS = {
    0: ["driverless", "self-driving", "self driving", "google car", "traffic jam assistant",
        "lidar", "autonomous car", "smart car", "smart-road"],
    1: ["seagoing cowboy", "cattle boat", "cattle-boat", "luke bomberger", "don reist",
        "unrra", "seagoing cowboys"],
    2: ["venus", "evening star", "exploring venus", "silicon carbide", "mechanical computers",
        "venusian"],
    3: ["face on mars", "unmasking the face", "cydonia", "viking 1", "viking one",
        "martian mesa", "middle butte", "garvin"],
    4: ["electoral college", "popular vote", "state senator", "winner-take-all",
        "winner-takes-all", "faithless elector", "run-off election", "proportional representation"],
    5: ["facial action coding", "mona lisa", "dr. huang", "dr. eckman", "eckman",
        "action unit", "orbicularis", "zygomatic", "risorius"],
    6: ["car-free", "car free", "limiting car", "bogota", "vauban", "freiburg",
        "paris bans driving", "diesel fuel", "greenhouse gas", "day without cars"],
}


def detect_prompt(text):
    """根据关键词命中识别 prompt。

    Returns:
        int: 0..6 表示 prompt 编号；-1 表示未命中任何 prompt。
    """
    if not isinstance(text, str):
        return -1
    t = text.lower()
    # 取文本前 4000 字符即可（prompt 通常在开头/标题出现，且能加速）
    t_head = t[:4000]
    best, best_hits = -1, 0
    for pid, kws in _PROMPT_KEYWORDS.items():
        hits = sum(1 for kw in kws if kw in t_head)
        if hits > best_hits:
            best_hits, best = hits, pid
    # 至少命中 1 个关键词才认定，否则 -1
    return best if best_hits >= 1 else -1


def add_prompt_feature(df, text_col="full_text"):
    """给 DataFrame 增加 prompt_id 列（-1..6）。"""
    df = df.copy()
    df["prompt_id"] = df[text_col].apply(detect_prompt)
    return df


# ----------------------------------------------------------------------------
# 随机种子
# ----------------------------------------------------------------------------
def seed_everything(seed=42):
    """固定 python/random/numpy/torch 以及 NPU 侧随机性。"""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # NPU 侧
        try:
            import torch_npu  # noqa: F401
            torch.npu.manual_seed_all(seed)
        except Exception:
            pass
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:
        pass


# ----------------------------------------------------------------------------
# QWK
# ----------------------------------------------------------------------------
def compute_qwk(y_true, y_pred):
    """二次加权 Kappa（labels 固定为 1..6，避免缺类时报错）。"""
    from sklearn.metrics import cohen_kappa_score
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    return cohen_kappa_score(y_true, y_pred, labels=CLASSES, weights="quadratic")


# ----------------------------------------------------------------------------
# 阈值优化（对应 report 阶段 2/3 后处理：在 OOF 上搜 5 个阈值最大化 QWK）
# 把 6 类概率加权求成连续分: s = sum_k k * p_k  (k=1..6)
# 再用 5 个阈值把 s 切成 1..6。用坐标下降搜索阈值。
# ----------------------------------------------------------------------------
def _score_from_proba(proba):
    """概率 -> 连续得分 s = sum(k * p_k), k 从 1 开始。"""
    k = np.arange(1, proba.shape[1] + 1).astype(np.float64)  # [1,2,3,4,5,6]
    return proba.dot(k)  # (n,)


def proba_to_labels_by_thr(scores, thresholds):
    """连续得分按 5 个升序阈值切成 1..6。"""
    scores = np.asarray(scores, dtype=np.float64)
    thresholds = np.sort(np.asarray(thresholds, dtype=np.float64))
    labels = np.full(scores.shape, SCORE_MAX, dtype=int)  # 默认最高 6
    for i, thr in enumerate(thresholds):
        # score <= thr 的归为 i+1（从低到高切）
        labels = np.where(scores <= thr, np.minimum(labels, i + 1), labels)
    return labels


def optimize_thresholds(proba, y_true, n_classes=N_CLASSES, passes=3):
    """坐标下降搜索最优阈值。

    Args:
        proba   : (n, n_classes) 概率
        y_true  : (n,) 真实 score 1..6
        n_classes: 类别数
        passes  : 坐标下降轮数
    Returns:
        thresholds: (n_classes-1,) 最优阈值（升序）
        best_qwk  : 优化后 QWK
    """
    scores = _score_from_proba(proba)
    y_true = np.asarray(y_true).astype(int)

    # 初始阈值：用 score 的分位数（1->2, 2->3, ... 边界）
    init_edges = np.array([1.5, 2.5, 3.5, 4.5, 5.0], dtype=np.float64)
    # 根据实际连续分范围自适应
    s_min, s_max = scores.min(), scores.max()
    if s_max > s_min:
        init_edges = np.array(
            [s_min + (s_max - s_min) * f for f in [0.2, 0.4, 0.55, 0.7, 0.85]],
            dtype=np.float64,
        )
    thresholds = init_edges.copy()

    best_qwk = compute_qwk(y_true, proba_to_labels_by_thr(scores, thresholds))

    # 候选阈值网格（在连续分范围内均匀采样）
    grid = np.linspace(s_min - 1e-3, s_max + 1e-3, 80)

    for _ in range(passes):
        for i in range(n_classes - 1):
            best_t = thresholds[i]
            cur_best_qwk = best_qwk
            for t in grid:
                cand = thresholds.copy()
                cand[i] = t
                q = compute_qwk(y_true, proba_to_labels_by_thr(scores, cand))
                if q > cur_best_qwk:
                    cur_best_qwk = q
                    best_t = t
            thresholds[i] = best_t
            best_qwk = cur_best_qwk

    return thresholds, best_qwk


# ----------------------------------------------------------------------------
# 模型名 -> 简短别名（用于输出目录命名）
# ----------------------------------------------------------------------------
def model_alias(model_name):
    """把 HF 模型名转成文件系统友好的短名。"""
    return (
        model_name.rstrip("/")
        .split("/")[-1]
        .replace(".", "_")
        .replace("-", "_")
    )
