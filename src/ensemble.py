"""
阶段 4：集成（冲榜核心）
========================
对应 report/report.md 八、完整解决路线 / 阶段 4。

目标：
  - 把多个基模型（Transformer 各骨干 + LightGBM 基线）的 OOF/test 6 类概率
    融合为最终预测，最大化 QWK。
  - 提供两种集成方式并自动择优：
      1. 加权概率平均（权重按 OOF QWK 的 softmax 分配）
      2. Stacking：LightGBM 元学习器，输入 = 各基模型 6 维概率 + 统计特征
  - 集成输出后做一次全局阈值优化（关键步骤）。
  - 生成最终 submission.csv。

多样性来源（report 阶段 4）：
  1. 不同骨干：deberta-v3-large / deberta-v3-base / roberta-large ...
  2. 不同任务头：分类头 / 回归头（由 train_transformer.py --head 控制）
  3. 不同输入长度：512 / 1024 / 1536（由 --max_len 控制）
  4. 不同模态：Transformer + LightGBM(TF-IDF+统计特征)
  各基模型的输出目录不同即可自动纳入。

输入约定（自动发现）：
  基线 LightGBM:
    outputs/oof_baseline_proba.csv          (essay_id, proba_1..6)
    outputs/test_pred_baseline_proba.csv     (essay_id, proba_1..6)
  Transformer 单模（每个骨干一个目录）:
    outputs/transformer/<alias>/oof_transformer.csv
        (essay_id, proba_1..6, score, pred, ...)
    outputs/transformer/<alias>/test_pred_transformer_proba.csv
        (essay_id, proba_1..6)
  其中 <alias> = model_alias(模型名)，如 deberta_v3_large。

  也支持显式 --oof / --test 成对指定基模型文件，可混合自动发现。

输出（outputs/ensemble/）：
  - oof_ensemble_proba.csv      集成 OOF 6 类概率
  - test_ensemble_proba.csv     集成 test 6 类概率
  - submission.csv              最终提交（阈值优化版）
  - ensemble_report.txt         集成报告（各基模型 QWK、权重、融合 QWK）
  - stacking_oof_proba.csv      Stacking 方式 OOF 概率
  - stacking_test_proba.csv     Stacking 方式 test 概率

运行：
  python src/ensemble.py                         # 自动发现所有基模型
  python src/ensemble.py --no_stacking           # 只做加权平均
  python src/ensemble.py --temperature 10        # 调整加权 softmax 温度
  python src/ensemble.py --folds 5 --seed 42

硬件：纯 CPU（LightGBM 元学习器），无需 NPU/GPU。
"""

import os
import sys
import time
import glob
import argparse
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import cohen_kappa_score
import lightgbm as lgb

# 项目内工具
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from utils import (
    SCORE_MIN, SCORE_MAX, CLASSES, N_CLASSES,
    seed_everything, compute_qwk, optimize_thresholds,
    proba_to_labels_by_thr, _score_from_proba, model_alias,
)
from stat_features import build_stat_features

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------
# 路径
# ----------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUT_DIR = os.path.join(BASE_DIR, "outputs")
ENS_DIR = os.path.join(OUT_DIR, "ensemble")
TRAIN_PATH = os.path.join(DATA_DIR, "train.csv")
TEST_PATH = os.path.join(DATA_DIR, "test.csv")

SEED = 42
N_FOLDS = 5
PROBA_COLS = [f"proba_{c}" for c in CLASSES]


# ============================================================================
# 基模型输出发现与加载
# ============================================================================
class BaseModel:
    """一个基模型的 OOF/test 概率及元信息。"""

    def __init__(self, name, oof_proba, test_proba, essay_id_train, essay_id_test):
        self.name = name
        self.oof_proba = oof_proba        # (n_train, 6) aligned to train order
        self.test_proba = test_proba      # (n_test, 6) aligned to test order
        self.essay_id_train = essay_id_train
        self.essay_id_test = essay_id_test
        self.oof_qwk = None              # 计算后填充

    def compute_oof_qwk(self, y_true):
        """y_true: (n_train,) 按 train 顺序的真实 score。"""
        pred = self.oof_proba.argmax(axis=1) + SCORE_MIN
        self.oof_qwk = cohen_kappa_score(y_true, pred, labels=CLASSES,
                                          weights="quadratic")
        return self.oof_qwk


def _align_by_essay_id(proba_df, essay_id_order, proba_cols=PROBA_COLS):
    """把 (essay_id, proba_*) 的 DataFrame 按 essay_id_order 对齐成 (n, 6) 数组。

    缺失的 essay_id 用均匀概率 [1/6]*6 填充（避免崩溃）。
    """
    id2row = {eid: i for i, eid in enumerate(proba_df["essay_id"].values)}
    n = len(essay_id_order)
    arr = np.full((n, N_CLASSES), 1.0 / N_CLASSES, dtype=np.float64)
    n_missing = 0
    for i, eid in enumerate(essay_id_order):
        if eid in id2row:
            arr[i] = proba_df[proba_cols].values[id2row[eid]]
        else:
            n_missing += 1
    if n_missing > 0:
        print(f"  [警告] {n_missing} 条 essay_id 在概率文件中缺失，已用均匀概率填充")
    return arr


def _load_proba_pair(name, oof_path, test_path, train_ids, test_ids):
    """加载一对 OOF/test 概率文件，对齐后返回 BaseModel 或 None（失败时）。"""
    if not (os.path.exists(oof_path) and os.path.exists(test_path)):
        print(f"  [跳过] {name}: 文件缺失 ({oof_path} / {test_path})")
        return None
    try:
        oof_df = pd.read_csv(oof_path)
        te_df = pd.read_csv(test_path)
        # 检查概率列是否存在
        missing = [c for c in PROBA_COLS if c not in oof_df.columns]
        if missing:
            print(f"  [跳过] {name}: OOF 缺少列 {missing}")
            return None
        missing_t = [c for c in PROBA_COLS if c not in te_df.columns]
        if missing_t:
            print(f"  [跳过] {name}: test 缺少列 {missing_t}")
            return None
        oof_arr = _align_by_essay_id(oof_df, train_ids)
        te_arr = _align_by_essay_id(te_df, test_ids)
        return BaseModel(name, oof_arr, te_arr, train_ids, test_ids)
    except Exception as e:
        print(f"  [跳过] {name}: 读取失败 ({e})")
        return None


def discover_base_models(train_ids, test_ids, extra_pairs=None):
    """自动发现所有基模型输出。

    发现顺序：
      1. 显式 --pairs 指定的 (name, oof, test) 三元组
      2. outputs/oof_baseline_proba.csv + outputs/test_pred_baseline_proba.csv
      3. outputs/transformer/*/oof_transformer.csv + test_pred_transformer_proba.csv

    Returns:
        list[BaseModel]
    """
    models = []

    # ---- 1. 显式指定的文件对 ----
    if extra_pairs:
        for name, oof_path, test_path in extra_pairs:
            m = _load_proba_pair(name, oof_path, test_path, train_ids, test_ids)
            if m is not None:
                models.append(m)

    # ---- 2. LightGBM 基线 ----
    base_oof = os.path.join(OUT_DIR, "oof_baseline_proba.csv")
    base_test = os.path.join(OUT_DIR, "test_pred_baseline_proba.csv")
    m = _load_proba_pair("lgbm_baseline", base_oof, base_test,
                         train_ids, test_ids)
    if m is not None:
        models.append(m)

    # ---- 3. Transformer 各骨干 ----
    trans_root = os.path.join(OUT_DIR, "transformer")
    if os.path.isdir(trans_root):
        for d in sorted(os.listdir(trans_root)):
            sub = os.path.join(trans_root, d)
            if not os.path.isdir(sub):
                continue
            # 跳过 logs 目录
            if d in ("logs",):
                continue
            oof_path = os.path.join(sub, "oof_transformer.csv")
            te_path = os.path.join(sub, "test_pred_transformer_proba.csv")
            m = _load_proba_pair(f"transformer_{d}", oof_path, te_path,
                                 train_ids, test_ids)
            if m is not None:
                models.append(m)

    return models


# ============================================================================
# 方法 1：加权概率平均
# ============================================================================
def weighted_average_ensemble(models, y_true, temperature=10.0):
    """按各基模型 OOF QWK 的 softmax 权重做概率加权平均。

    权重 w_i = exp(QWK_i / T) / sum_j exp(QWK_j / T)
    T 越大权重越均匀；T 越小越偏向最强模型。

    Args:
        models      : list[BaseModel]（已计算 oof_qwk）
        y_true      : (n_train,) 真实 score
        temperature : softmax 温度

    Returns:
        oof_proba_avg : (n_train, 6)
        test_proba_avg: (n_test, 6)
        weights       : (n_models,) 归一化权重
    """
    qwks = np.array([m.oof_qwk for m in models], dtype=np.float64)
    # softmax(QWK / T)
    logits = qwks / max(temperature, 1e-6)
    logits = logits - logits.max()
    w = np.exp(logits)
    w = w / w.sum()

    print("\n[加权平均] 各基模型权重：")
    for m, wi in zip(models, w):
        print(f"  {m.name:40s}  QWK={m.oof_qwk:.5f}  weight={wi:.4f}")

    oof_avg = np.zeros_like(models[0].oof_proba)
    te_avg = np.zeros_like(models[0].test_proba)
    for m, wi in zip(models, w):
        oof_avg += wi * m.oof_proba
        te_avg += wi * m.test_proba

    return oof_avg, te_avg, w


def rank_average_ensemble(models):
    """rank averaging：对每类的概率做排名平均（对模型间尺度差异更鲁棒）。

    对每个样本，把每个模型的 6 类概率转换为排名（按类内），再平均。
    实际实现：对每列（类）的概率做 cross-model rank 平均。
    """
    n_models = len(models)
    # OOF: (n_train, 6, n_models)
    oof_stack = np.stack([m.oof_proba for m in models], axis=2)
    te_stack = np.stack([m.test_proba for m in models], axis=2)

    # 对每个类列、每个模型做 rank（在样本维度排名）
    from scipy.stats import rankdata
    oof_rank = np.zeros_like(oof_stack)
    te_rank = np.zeros_like(te_stack)
    for k in range(N_CLASSES):
        for mi in range(n_models):
            oof_rank[:, k, mi] = rankdata(oof_stack[:, k, mi])
            te_rank[:, k, mi] = rankdata(te_stack[:, k, mi])
    # 平均后归一化到概率
    oof_avg = oof_rank.mean(axis=2)
    te_avg = te_rank.mean(axis=2)
    # 行归一化
    oof_avg = oof_avg / oof_avg.sum(axis=1, keepdims=True).clip(min=1e-12)
    te_avg = te_avg / te_avg.sum(axis=1, keepdims=True).clip(min=1e-12)
    return oof_avg, te_avg


# ============================================================================
# 方法 2：Stacking（LightGBM 元学习器）
# ============================================================================
def build_meta_features(models, stat_train=None, stat_test=None):
    """拼接各基模型 6 维概率 + 统计特征，构建元特征矩阵。

    Returns:
        X_meta_train : (n_train, n_models*6 + n_stat)
        X_meta_test  : (n_test,  n_models*6 + n_stat)
        feat_names   : list[str]
    """
    n_models = len(models)
    feat_names = []
    for m in models:
        for c in CLASSES:
            feat_names.append(f"{m.name}_proba_{c}")

    X_meta_train = np.hstack([m.oof_proba for m in models])  # (n_train, n_models*6)
    X_meta_test = np.hstack([m.test_proba for m in models])   # (n_test,  n_models*6)

    if stat_train is not None and stat_test is not None:
        X_meta_train = np.hstack([X_meta_train, stat_train.values.astype(np.float64)])
        X_meta_test = np.hstack([X_meta_test, stat_test.values.astype(np.float64)])
        feat_names += list(stat_train.columns)

    return X_meta_train, X_meta_test, feat_names


def stacking_ensemble(models, y_true, X_meta_train, X_meta_test,
                      n_folds=N_FOLDS, seed=SEED):
    """用 LightGBM 作为 meta-learner 做 Stacking。

    流程（report 阶段 4 Stacking）：
      - 基模型的 OOF 概率已经是 out-of-fold 预测，可直接作为元特征。
      - meta-learner 用 5 折 CV 在 OOF 元特征上训练，得到 meta-OOF 和 meta-test（多折平均）。
      - 返回 6 类概率。

    Args:
        models       : list[BaseModel]（用于参考，此处直接用 X_meta）
        y_true       : (n_train,) 真实 score 1..6
        X_meta_train : (n_train, n_meta_feat)
        X_meta_test  : (n_test,  n_meta_feat)
        n_folds      : 元学习器 CV 折数
        seed         : 随机种子

    Returns:
        oof_proba_meta : (n_train, 6)
        test_proba_meta: (n_test, 6)
        fold_qwk       : list[float]
    """
    print(f"\n[Stacking] LightGBM 元学习器 {n_folds} 折 CV ...")
    print(f"  元特征维度: {X_meta_train.shape[1]} "
          f"(基模型概率 {len(models)*N_CLASSES} + 统计特征 "
          f"{X_meta_train.shape[1] - len(models)*N_CLASSES})")

    y_int = np.asarray(y_true) - SCORE_MIN  # 0..5
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)

    n_train = X_meta_train.shape[0]
    n_test = X_meta_test.shape[0]
    oof_proba_meta = np.zeros((n_train, N_CLASSES), dtype=np.float64)
    test_proba_meta = np.zeros((n_test, N_CLASSES), dtype=np.float64)
    fold_qwk = []

    params = {
        "objective": "multiclass",
        "num_class": N_CLASSES,
        "metric": "multi_logloss",
        "learning_rate": 0.03,
        "num_leaves": 15,            # 较小，防元学习器过拟合
        "max_depth": 4,
        "min_data_in_leaf": 40,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 5,
        "lambda_l1": 0.1,
        "lambda_l2": 1.0,           # 较强 L2 正则
        "verbosity": -1,
        "seed": seed,
        "num_threads": 32,
    }

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_meta_train, y_int)):
        t0 = time.time()
        X_tr, X_va = X_meta_train[tr_idx], X_meta_train[va_idx]
        y_tr, y_va = y_int[tr_idx], y_int[va_idx]

        dtrain = lgb.Dataset(X_tr, label=y_tr)
        dvalid = lgb.Dataset(X_va, label=y_va, reference=dtrain)

        model = lgb.train(
            params,
            dtrain,
            num_boost_round=1000,
            valid_sets=[dvalid],
            callbacks=[
                lgb.early_stopping(stopping_rounds=100, verbose=False),
                lgb.log_evaluation(period=0),
            ],
        )

        va_proba = model.predict(X_va, num_iteration=model.best_iteration)
        oof_proba_meta[va_idx] = va_proba
        test_proba_meta += model.predict(X_meta_test,
                                          num_iteration=model.best_iteration) / n_folds

        va_pred = va_proba.argmax(axis=1) + SCORE_MIN
        q = cohen_kappa_score(y_true[va_idx], va_pred, labels=CLASSES,
                               weights="quadratic")
        fold_qwk.append(q)
        print(f"  Stacking Fold {fold}: QWK={q:.5f}  "
              f"(best_iter={model.best_iteration}, {time.time()-t0:.1f}s)")

    oof_qwk = cohen_kappa_score(y_true, oof_proba_meta.argmax(axis=1) + SCORE_MIN,
                                 labels=CLASSES, weights="quadratic")
    print(f"  Stacking OOF QWK(argmax) = {oof_qwk:.5f}  "
          f"(mean fold = {np.mean(fold_qwk):.5f})")

    return oof_proba_meta, test_proba_meta, fold_qwk


# ============================================================================
# 后处理：阈值优化（report 阶段 4 关键步骤）
# ============================================================================
def apply_threshold_optimization(oof_proba, test_proba, y_true, tag=""):
    """对集成后的概率做阈值优化。

    Returns:
        test_pred_thr : (n_test,) 整数 score
        oof_qwk_thr   : 优化后 OOF QWK
        thresholds    : (5,) 最优阈值
    """
    thr, oof_qwk_thr = optimize_thresholds(oof_proba, y_true)
    te_scores = _score_from_proba(test_proba)
    test_pred_thr = proba_to_labels_by_thr(te_scores, thr)
    if tag:
        print(f"  [{tag}] OOF QWK(阈值优化) = {oof_qwk_thr:.5f}  "
              f"thresholds={np.round(thr, 3)}")
    return test_pred_thr, oof_qwk_thr, thr


# ============================================================================
# 报告
# ============================================================================
def save_report(path, models, weights, avg_qwk, stack_qwk, best_tag,
                best_oof_qwk_thr, final_oof_qwk):
    """保存集成报告到文件。"""
    lines = []
    lines.append("=" * 70)
    lines.append("阶段 4 集成报告 (Ensemble Report)")
    lines.append("=" * 70)
    lines.append("")
    lines.append("【基模型列表】")
    for m, wi in zip(models, weights):
        lines.append(f"  {m.name:40s}  OOF QWK={m.oof_qwk:.5f}  weight={wi:.4f}")
    lines.append(f"\n  基模型数量: {len(models)}")
    lines.append(f"  基模型平均 OOF QWK: {np.mean([m.oof_qwk for m in models]):.5f}")
    lines.append("")
    lines.append("【集成方式对比】")
    lines.append(f"  加权概率平均  OOF QWK(argmax)       = {avg_qwk:.5f}")
    lines.append(f"  Stacking      OOF QWK(argmax)       = {stack_qwk:.5f}")
    lines.append("")
    lines.append(f"【最优方式】 {best_tag}")
    lines.append(f"  最优 OOF QWK(阈值优化) = {best_oof_qwk_thr:.5f}")
    lines.append(f"  最终 OOF QWK(argmax)   = {final_oof_qwk:.5f}")
    lines.append("=" * 70)
    text = "\n".join(lines)
    with open(path, "w") as f:
        f.write(text)
    print(text)


# ============================================================================
# 主流程
# ============================================================================
def parse_extra_pairs(pair_args):
    """解析 --pairs 参数：格式 name:oof_path:test_path，多对用逗号分隔。"""
    if not pair_args:
        return None
    pairs = []
    for p in pair_args:
        parts = p.split(":")
        if len(parts) != 3:
            print(f"[警告] 忽略无效 --pairs 项: {p}（格式应为 name:oof.csv:test.csv）")
            continue
        pairs.append((parts[0], parts[1], parts[2]))
    return pairs if pairs else None


def main():
    p = argparse.ArgumentParser(description="阶段4: 集成 (Ensemble)")
    p.add_argument("--pairs", nargs="*", default=None,
                   help="额外基模型文件对，格式 name:oof.csv:test.csv，可多个")
    p.add_argument("--temperature", type=float, default=10.0,
                   help="加权平均 softmax 温度（越大越均匀）")
    p.add_argument("--no_stacking", action="store_true",
                   help="跳过 Stacking，只做加权平均")
    p.add_argument("--no_stat_features", action="store_true",
                   help="Stacking 不使用统计特征（只用概率）")
    p.add_argument("--use_rank_avg", action="store_true",
                   help="额外计算 rank averaging 方式")
    p.add_argument("--folds", type=int, default=N_FOLDS,
                   help="Stacking 元学习器 CV 折数")
    p.add_argument("--seed", type=int, default=SEED)
    args = p.parse_args()

    seed_everything(args.seed)
    os.makedirs(ENS_DIR, exist_ok=True)
    t_start = time.time()

    # ---- 1. 加载数据 ----
    print("=" * 70)
    print("阶段 4：集成 (Ensemble)")
    print("=" * 70)
    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)
    train_ids = train_df["essay_id"].values
    test_ids = test_df["essay_id"].values
    y_true = train_df["score"].values
    print(f"[数据] train={len(train_df)}, test={len(test_df)}")

    # ---- 2. 发现并加载基模型 ----
    print("\n[发现基模型] ...")
    extra_pairs = parse_extra_pairs(args.pairs)
    models = discover_base_models(train_ids, test_ids, extra_pairs)

    if len(models) < 1:
        print("\n[错误] 未找到任何基模型输出。请先运行阶段 1/3 生成概率文件。")
        print("       期望路径：")
        print("         outputs/oof_baseline_proba.csv + test_pred_baseline_proba.csv")
        print("         outputs/transformer/<alias>/oof_transformer.csv")
        print("           + test_pred_transformer_proba.csv")
        sys.exit(1)

    # 计算各基模型 OOF QWK
    print(f"\n[基模型] 共 {len(models)} 个，OOF QWK：")
    for m in models:
        m.compute_oof_qwk(y_true)
        print(f"  {m.name:40s}  QWK={m.oof_qwk:.5f}")

    # ---- 3. 方法 1：加权概率平均 ----
    oof_avg, te_avg, weights = weighted_average_ensemble(
        models, y_true, temperature=args.temperature
    )
    avg_oof_pred = oof_avg.argmax(axis=1) + SCORE_MIN
    avg_oof_qwk = compute_qwk(y_true, avg_oof_pred)
    print(f"[加权平均] OOF QWK(argmax) = {avg_oof_qwk:.5f}")

    # 阈值优化
    avg_test_thr, avg_oof_qwk_thr, avg_thr = apply_threshold_optimization(
        oof_avg, te_avg, y_true, tag="加权平均"
    )

    # ---- 3b. 可选：rank averaging ----
    avg_te_rank = avg_test_thr  # 默认用加权平均结果
    if args.use_rank_avg and len(models) >= 2:
        oof_rank, te_rank = rank_average_ensemble(models)
        rank_oof_qwk = compute_qwk(y_true, oof_rank.argmax(axis=1) + SCORE_MIN)
        print(f"[Rank平均] OOF QWK(argmax) = {rank_oof_qwk:.5f}")
        rank_test_thr, rank_oof_qwk_thr, _ = apply_threshold_optimization(
            oof_rank, te_rank, y_true, tag="Rank平均"
        )
        avg_te_rank = rank_test_thr

    # ---- 4. 方法 2：Stacking ----
    stack_oof_qwk = -1.0
    stack_test_thr = avg_test_thr  # 默认回退到加权平均
    oof_stack = oof_avg
    te_stack = te_avg
    if not args.no_stacking:
        # 构建统计特征（可选）
        if not args.no_stat_features:
            print("\n[Stacking] 构建统计特征 ...")
            stat_train, stat_test = build_stat_features(train_df, test_df)
        else:
            stat_train = stat_test = None

        X_meta_train, X_meta_test, feat_names = build_meta_features(
            models, stat_train, stat_test
        )
        print(f"[Stacking] 元特征: train={X_meta_train.shape}, test={X_meta_test.shape}")

        oof_stack, te_stack, stack_fold_qwk = stacking_ensemble(
            models, y_true, X_meta_train, X_meta_test,
            n_folds=args.folds, seed=args.seed
        )
        stack_oof_qwk = compute_qwk(y_true, oof_stack.argmax(axis=1) + SCORE_MIN)
        stack_test_thr, stack_oof_qwk_thr, stack_thr = apply_threshold_optimization(
            oof_stack, te_stack, y_true, tag="Stacking"
        )
    else:
        stack_oof_qwk_thr = -1.0

    # ---- 5. 选择最优方式 ----
    candidates = []
    candidates.append(("weighted_avg", avg_oof_qwk_thr, avg_test_thr, oof_avg, te_avg))
    if not args.no_stacking:
        candidates.append(("stacking", stack_oof_qwk_thr, stack_test_thr,
                            oof_stack, te_stack))
    if args.use_rank_avg and len(models) >= 2:
        candidates.append(("rank_avg", rank_oof_qwk_thr, rank_test_thr,
                            oof_rank, te_rank))

    best = max(candidates, key=lambda x: x[1])
    best_tag, best_thr_qwk, best_test_pred, best_oof, best_te = best
    final_oof_qwk = compute_qwk(y_true, best_oof.argmax(axis=1) + SCORE_MIN)

    print(f"\n{'='*70}")
    print(f"[最优集成方式] {best_tag}")
    print(f"  OOF QWK(argmax)     = {final_oof_qwk:.5f}")
    print(f"  OOF QWK(阈值优化)   = {best_thr_qwk:.5f}")
    print(f"{'='*70}")

    # ---- 6. 保存输出 ----
    # 6.1 最优集成 OOF/test 概率
    oof_df = pd.DataFrame(best_oof, columns=PROBA_COLS)
    oof_df.insert(0, "essay_id", train_ids)
    oof_df["score"] = y_true
    oof_df["pred"] = best_oof.argmax(axis=1) + SCORE_MIN
    oof_path = os.path.join(ENS_DIR, "oof_ensemble_proba.csv")
    oof_df.to_csv(oof_path, index=False)
    print(f"[输出] {oof_path}")

    te_df = pd.DataFrame(best_te, columns=PROBA_COLS)
    te_df.insert(0, "essay_id", test_ids)
    te_path = os.path.join(ENS_DIR, "test_ensemble_proba.csv")
    te_df.to_csv(te_path, index=False)
    print(f"[输出] {te_path}")

    # 6.2 Stacking 概率（若计算了）
    if not args.no_stacking:
        pd.DataFrame(oof_stack, columns=PROBA_COLS).assign(
            essay_id=train_ids, score=y_true
        ).to_csv(os.path.join(ENS_DIR, "stacking_oof_proba.csv"), index=False)
        pd.DataFrame(te_stack, columns=PROBA_COLS).assign(
            essay_id=test_ids
        ).to_csv(os.path.join(ENS_DIR, "stacking_test_proba.csv"), index=False)
        print(f"[输出] {ENS_DIR}/stacking_oof_proba.csv, stacking_test_proba.csv")

    # 6.3 最终提交（阈值优化版）
    sub_df = pd.DataFrame({
        "essay_id": test_ids,
        "score": best_test_pred.astype(int),
    })
    sub_path = os.path.join(ENS_DIR, "submission.csv")
    sub_df.to_csv(sub_path, index=False)
    print(f"[输出] {sub_path}")

    # 6.4 报告
    report_path = os.path.join(ENS_DIR, "ensemble_report.txt")
    save_report(report_path, models, weights,
                avg_oof_qwk, stack_oof_qwk,
                best_tag, best_thr_qwk, final_oof_qwk)
    print(f"[输出] {report_path}")

    # 6.5 预测分布
    print(f"\n[最终 test 预测分布 ({best_tag})]:")
    print(pd.Series(best_test_pred).value_counts().sort_index().to_string())

    print(f"\n[总用时] {time.time()-t_start:.1f}s")


if __name__ == "__main__":
    main()
