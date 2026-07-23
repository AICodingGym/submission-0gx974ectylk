"""
阶段 1：Baseline（快速跑通，建立下界）
=========================================
对应 report/report.md 八、完整解决路线 / 阶段 1。

目标：
  - 跑通端到端管线（CV 划分 → 特征 → 训练 → OOF/test 预测 → QWK 评估）。
  - 建立可比较的下界基线，OOF 预测留作后续 stacking 元特征。

设计：
  - 模型：TF-IDF（word 1-3gram + char 3-5gram）+ LightGBM 多分类。
  - 特征：仅 TF-IDF 稀疏向量（word 与 char 拼接）。
  - CV：StratifiedKFold(k=5, 按 score 分层)，固定随机种子。
  - 后处理：argmax 取整数 score（labels 1-6）。
  - 评估：cohen_kappa_score(weights='quadratic')。

输出：
  - 控制台：每折 QWK + OOF QWK。
  - 文件：
      outputs/oof_baseline.csv        (essay_id, score, pred)  OOF 预测
      outputs/test_pred_baseline.csv  (essay_id, score)         test 预测
      outputs/submission.csv          (essay_id, score)         提交格式

运行：
  python src/train_baseline.py
"""

import os
import sys
import time
import argparse

import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import cohen_kappa_score
import lightgbm as lgb


# ----------------------------------------------------------------------------
# 路径
# ----------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

TRAIN_PATH = os.path.join(DATA_DIR, "train.csv")
TEST_PATH = os.path.join(DATA_DIR, "test.csv")

# 评分取值范围（1-6 整数）
SCORE_MIN = 1
SCORE_MAX = 6
CLASSES = np.arange(SCORE_MIN, SCORE_MAX + 1)  # [1, 2, 3, 4, 5, 6]
N_CLASSES = len(CLASSES)

SEED = 42
N_FOLDS = 5


# ----------------------------------------------------------------------------
# 数据加载
# ----------------------------------------------------------------------------
def load_data():
    """加载 train / test，返回 DataFrame。"""
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    print(f"[数据] train: {len(train)} 篇, test: {len(test)} 篇")
    print(f"[数据] train score 分布:\n{train['score'].value_counts().sort_index()}")
    return train, test


# ----------------------------------------------------------------------------
# 特征工程：TF-IDF（word 1-3gram + char 3-5gram）
# ----------------------------------------------------------------------------
def build_tfidf(train_text, test_text, seed=SEED):
    """构建 word + char TF-IDF 拼接特征。

    在全量(train+test)文本上 fit，以利用 test 的无标签信息（常见且合规的实践，
    因为 TF-IDF 仅是词汇统计，不涉及标签）。

    返回:
        X_train, X_test : scipy.sparse 矩阵
    """
    print("[特征] 构建 TF-IDF (word 1-3gram + char 3-5gram) ...")
    t0 = time.time()

    # 合并文本用于 fit（无标签信息，仅统计词频/文档频）
    all_text = pd.concat([train_text, test_text], axis=0).astype(str).values

    # Word-level TF-IDF: 1-3 gram
    word_vec = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 3),
        max_features=50000,
        min_df=2,
        sublinear_tf=True,
        strip_accents="unicode",
        lowercase=True,
        token_pattern=r"(?u)\b\w+\b",
    )
    word_vec.fit(all_text)

    # Char-level TF-IDF: 3-5 gram（对拼写错误、词形变化更鲁棒）
    char_vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        max_features=50000,
        min_df=2,
        sublinear_tf=True,
        lowercase=True,
    )
    char_vec.fit(all_text)

    X_train_word = word_vec.transform(train_text.astype(str).values)
    X_train_char = char_vec.transform(train_text.astype(str).values)
    X_train = hstack([X_train_word, X_train_char]).tocsr()

    X_test_word = word_vec.transform(test_text.astype(str).values)
    X_test_char = char_vec.transform(test_text.astype(str).values)
    X_test = hstack([X_test_word, X_test_char]).tocsr()

    elapsed = time.time() - t0
    print(f"[特征] 完成: train shape={X_train.shape}, test shape={X_test.shape}, "
          f"用时 {elapsed:.1f}s")
    return X_train, X_test


# ----------------------------------------------------------------------------
# LightGBM 多分类训练（5 折）
# ----------------------------------------------------------------------------
def train_lightgbm_kfold(X_train, y_train, X_test, n_folds=N_FOLDS, seed=SEED):
    """5 折 StratifiedKFold 训练 LightGBM 多分类。

    返回:
        oof_proba : (n_train, n_classes) OOF 概率
        test_proba: (n_test, n_classes)  test 平均概率
        fold_qwk  : list[float] 每折 QWK
    """
    print(f"[训练] LightGBM {n_folds} 折交叉验证 ...")
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)

    n_train = X_train.shape[0]
    n_test = X_test.shape[0]
    oof_proba = np.zeros((n_train, N_CLASSES), dtype=np.float64)
    test_proba = np.zeros((n_test, N_CLASSES), dtype=np.float64)

    # LightGBM 参数（CPU，多分类，适度正则避免过拟合）
    # label 需为 0..N_CLASSES-1
    y_train_int = y_train - SCORE_MIN  # 1..6 -> 0..5

    params = {
        "objective": "multiclass",
        "num_class": N_CLASSES,
        "metric": "multi_logloss",
        "learning_rate": 0.05,
        "num_leaves": 31,
        "max_depth": -1,
        "min_data_in_leaf": 30,
        "feature_fraction": 0.7,
        "bagging_fraction": 0.8,
        "bagging_freq": 5,
        "lambda_l1": 0.1,
        "lambda_l2": 0.1,
        "verbosity": -1,
        "seed": seed,
        "num_threads": 32,
    }

    fold_qwk = []
    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_train, y_train)):
        t0 = time.time()
        X_tr, X_va = X_train[tr_idx], X_train[va_idx]
        y_tr, y_va = y_train_int[tr_idx], y_train_int[va_idx]

        dtrain = lgb.Dataset(X_tr, label=y_tr)
        dvalid = lgb.Dataset(X_va, label=y_va, reference=dtrain)

        model = lgb.train(
            params,
            dtrain,
            num_boost_round=500,
            valid_sets=[dvalid],
            callbacks=[
                lgb.early_stopping(stopping_rounds=100, verbose=False),
                lgb.log_evaluation(period=0),
            ],
        )

        # OOF 概率
        va_proba = model.predict(X_va, num_iteration=model.best_iteration)
        oof_proba[va_idx] = va_proba

        # test 概率（累加，最后除以折数）
        test_proba += model.predict(X_test, num_iteration=model.best_iteration)

        # 该折 QWK
        va_pred = va_proba.argmax(axis=1) + SCORE_MIN
        qwk = cohen_kappa_score(y_train[va_idx], va_pred, weights="quadratic")
        fold_qwk.append(qwk)
        elapsed = time.time() - t0
        print(f"  Fold {fold + 1}/{n_folds}: QWK={qwk:.5f}  "
              f"(best_iter={model.best_iteration}, {elapsed:.1f}s)")

    test_proba /= n_folds

    # OOF 整体 QWK
    oof_pred = oof_proba.argmax(axis=1) + SCORE_MIN
    oof_qwk = cohen_kappa_score(y_train, oof_pred, weights="quadratic")
    print(f"[训练] OOF QWK = {oof_qwk:.5f}  (mean fold QWK = {np.mean(fold_qwk):.5f})")

    return oof_proba, test_proba, fold_qwk, oof_qwk


# ----------------------------------------------------------------------------
# 主流程
# ----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Baseline: TF-IDF + LightGBM")
    parser.add_argument("--folds", type=int, default=N_FOLDS, help="CV 折数")
    parser.add_argument("--seed", type=int, default=SEED, help="随机种子")
    args = parser.parse_args()

    t_start = time.time()

    # 1. 加载数据
    train, test = load_data()

    # 2. TF-IDF 特征
    X_train, X_test = build_tfidf(train["full_text"], test["full_text"], seed=args.seed)
    y_train = train["score"].values

    # 3. 5 折 LightGBM 训练
    oof_proba, test_proba, fold_qwk, oof_qwk = train_lightgbm_kfold(
        X_train, y_train, X_test, n_folds=args.folds, seed=args.seed
    )

    # 4. 生成预测（argmax 取整数 score）
    oof_pred = oof_proba.argmax(axis=1) + SCORE_MIN
    test_pred = test_proba.argmax(axis=1) + SCORE_MIN

    # 5. 保存结果
    # 5.1 OOF 预测（供后续 stacking）
    oof_df = pd.DataFrame({
        "essay_id": train["essay_id"].values,
        "score": y_train,
        "pred": oof_pred,
    })
    oof_path = os.path.join(OUT_DIR, "oof_baseline.csv")
    oof_df.to_csv(oof_path, index=False)
    print(f"[输出] OOF 预测 -> {oof_path}")

    # 5.2 OOF 6 类概率（供 stacking 元特征）
    oof_prob_df = pd.DataFrame(
        oof_proba,
        columns=[f"proba_{c}" for c in CLASSES],
    )
    oof_prob_df.insert(0, "essay_id", train["essay_id"].values)
    oof_prob_path = os.path.join(OUT_DIR, "oof_baseline_proba.csv")
    oof_prob_df.to_csv(oof_prob_path, index=False)
    print(f"[输出] OOF 概率 -> {oof_prob_path}")

    # 5.3 test 预测
    test_pred_df = pd.DataFrame({
        "essay_id": test["essay_id"].values,
        "score": test_pred,
    })
    test_pred_path = os.path.join(OUT_DIR, "test_pred_baseline.csv")
    test_pred_df.to_csv(test_pred_path, index=False)
    print(f"[输出] test 预测 -> {test_pred_path}")

    # 5.4 test 6 类概率
    test_prob_df = pd.DataFrame(
        test_proba,
        columns=[f"proba_{c}" for c in CLASSES],
    )
    test_prob_df.insert(0, "essay_id", test["essay_id"].values)
    test_prob_path = os.path.join(OUT_DIR, "test_pred_baseline_proba.csv")
    test_prob_df.to_csv(test_prob_path, index=False)
    print(f"[输出] test 概率 -> {test_prob_path}")

    # 5.5 提交文件（submission.csv，提交格式）
    sub_path = os.path.join(OUT_DIR, "submission.csv")
    test_pred_df.to_csv(sub_path, index=False)
    print(f"[输出] 提交文件 -> {sub_path}")

    # 6. 汇总
    print("\n" + "=" * 60)
    print("阶段 1 Baseline 结果汇总")
    print("=" * 60)
    for i, q in enumerate(fold_qwk):
        print(f"  Fold {i + 1}: QWK = {q:.5f}")
    print(f"  OOF QWK        = {oof_qwk:.5f}")
    print(f"  Mean Fold QWK  = {np.mean(fold_qwk):.5f}")
    print(f"  预测分布(test):")
    print(pd.Series(test_pred).value_counts().sort_index().to_string())
    print(f"\n  总用时: {time.time() - t_start:.1f}s")
    print("=" * 60)


if __name__ == "__main__":
    main()
