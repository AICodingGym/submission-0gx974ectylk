#!/bin/bash
# ============================================================================
# 阶段 3：Transformer 单模 5 折并行训练（昇腾 910B NPU）
# ============================================================================
# 用法：
#   bash src/run_transformer_all_folds.sh [模型名] [额外训练参数...]
#
# 示例：
#   bash src/run_transformer_all_folds.sh                                  # 默认 deberta-v3-base
#   bash src/run_transformer_all_folds.sh microsoft/deberta-v3-large      # large 骨干
#   bash src/run_transformer_all_folds.sh microsoft/deberta-v3-base --awp # 启用 AWP
#
# 说明：
#   - 5 折分别分配到 NPU 0..4 上并行训练（共 8 卡，用 5 卡）。
#   - 每折独立进程，互不干扰；完成后在 outputs/transformer/<alias>/ 下聚合。
#   - 如需顺序单卡训练，直接运行：
#       python src/train_transformer.py --fold all --device 0
# ============================================================================

set -e

# ---- 1. CANN 环境（torch_npu 依赖 libhccl.so 等）----
CANN_SET_ENV="/usr/local/Ascend/ascend-toolkit/cann-8.5.2/set_env.sh"
if [ -f "$CANN_SET_ENV" ]; then
    source "$CANN_SET_ENV"
else
    echo "[WARN] 未找到 $CANN_SET_ENV，尝试 ascend-toolkit 通用路径"
    source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true
fi

# ---- 2. HuggingFace 镜像（本机无法直连 huggingface.co）----
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_ENABLE_HF_TRANSFER=0
export TOKENIZERS_PARALLELISM=false
# 屏蔽 NPU 上的 owner 不匹配告警（不影响功能）
export ASCEND_SLOG_PRINT_TO_STDOUT=0
export ASCEND_GLOBAL_LOG_LEVEL=3  # ERROR

# ---- 3. Python 环境（mindspeedllm 含 torch2.7 + torch_npu + transformers）----
PY=/home/w00906096/miniconda3/envs/mindspeedllm/bin/python
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
TRAIN_SCRIPT="$SCRIPT_DIR/train_transformer.py"

# ---- 4. 参数解析 ----
MODEL="${1:-microsoft/deberta-v3-base}"
shift 2>/dev/null || true
EXTRA_ARGS="$@"

echo "============================================================"
echo " 阶段 3 Transformer 5 折并行训练"
echo "   模型    : $MODEL"
echo "   Python  : $PY"
echo "   脚本    : $TRAIN_SCRIPT"
echo "   额外参数: $EXTRA_ARGS"
echo "============================================================"

# ---- 5. 5 折并行（NPU 0..4）----
PIDS=()
LOG_DIR="$SCRIPT_DIR/../outputs/transformer/logs"
mkdir -p "$LOG_DIR"

for FOLD in 0 1 2 3 4; do
    DEVICE=$FOLD   # 折 i -> NPU i
    LOG_FILE="$LOG_DIR/fold${FOLD}.log"
    echo "[启动] Fold $FOLD -> NPU $DEVICE  (日志: $LOG_FILE)"
    nohup $PY "$TRAIN_SCRIPT" \
        --model "$MODEL" \
        --fold "$FOLD" \
        --device "$DEVICE" \
        $EXTRA_ARGS \
        > "$LOG_FILE" 2>&1 &
    PIDS+=($!)
    # 错开启动，避免同时下载模型/初始化挤占
    sleep 5
done

echo ""
echo "[等待] 5 折训练进行中，PID: ${PIDS[*]}"
echo "       可用 tail -f $LOG_DIR/fold*.log 实时查看进度"

# ---- 6. 等待全部完成 ----
FAIL=0
for i in "${!PIDS[@]}"; do
    if ! wait "${PIDS[$i]}"; then
        echo "[错误] Fold $i (PID ${PIDS[$i]}) 失败，见 $LOG_DIR/fold${i}.log"
        FAIL=1
    fi
done

if [ "$FAIL" -eq 1 ]; then
    echo ""
    echo "[失败] 部分折训练失败，请检查日志。"
    exit 1
fi

echo ""
echo "============================================================"
echo " 5 折全部完成。开始聚合（单卡顺序跑聚合逻辑）..."
echo "============================================================"

# ---- 7. 聚合：再跑一次 --fold all 但用 dummy 方式触发聚合太浪费；
#         改为直接调用一个轻量聚合脚本（复用已有单折输出）。 ----
# 这里采用：每折已保存 oof_proba_fold.csv / test_proba_fold.csv，
# 用一个独立聚合步骤合并 + 阈值优化。
$PY - "$MODEL" "$SCRIPT_DIR" <<'PYAGG'
import sys, os, glob
import numpy as np
import pandas as pd
sys.path.append(sys.argv[2])
from utils import (SCORE_MIN, SCORE_MAX, CLASSES, N_CLASSES,
                   compute_qwk, optimize_thresholds, proba_to_labels_by_thr,
                   _score_from_proba, model_alias)

model = sys.argv[1]
alias = model_alias(model)
base = os.path.dirname(os.path.dirname(os.path.abspath(sys.argv[2])))
out_root = os.path.join(base, "outputs", "transformer", alias)

DATA = os.path.join(base, "data")
train_df = pd.read_csv(os.path.join(DATA, "train.csv"))
test_df  = pd.read_csv(os.path.join(DATA, "test.csv"))

oof_proba = np.zeros((len(train_df), N_CLASSES))
oof_label = np.zeros(len(train_df), dtype=int)
test_proba = np.zeros((len(test_df), N_CLASSES))
fold_qwk = []

for fid in range(5):
    fd = os.path.join(out_root, f"fold{fid}")
    oof_path = os.path.join(fd, "oof_proba_fold.csv")
    te_path  = os.path.join(fd, "test_proba_fold.csv")
    if not os.path.exists(oof_path) or not os.path.exists(te_path):
        print(f"[警告] fold{fid} 输出缺失，跳过"); continue
    oof = pd.read_csv(oof_path)
    te  = pd.read_csv(te_path)
    prob_cols = [f"proba_{c}" for c in CLASSES]
    oof_p = oof[prob_cols].values
    te_p  = te[prob_cols].values
    labels = oof["score"].values
    # 用 essay_id 对齐回主表
    id2idx = {eid: i for i, eid in enumerate(train_df["essay_id"].values)}
    rows = [id2idx[e] for e in oof["essay_id"].values]
    oof_proba[rows] = oof_p
    oof_label[rows] = labels
    test_proba += te_p / 5
    pred = oof_p.argmax(1) + SCORE_MIN
    q = compute_qwk(labels, pred)
    fold_qwk.append(q)
    print(f"  Fold {fid}: QWK={q:.5f}")

oof_pred = oof_proba.argmax(1) + SCORE_MIN
oof_qwk = compute_qwk(oof_label, oof_pred)
thr, oof_qwk_thr = optimize_thresholds(oof_proba, oof_label)
te_scores = _score_from_proba(test_proba)
test_pred_thr = proba_to_labels_by_thr(te_scores, thr)

# 保存
oof_df = pd.DataFrame(oof_proba, columns=prob_cols)
oof_df.insert(0, "essay_id", train_df["essay_id"].values)
oof_df["score"] = oof_label
oof_df["pred"] = oof_pred
oof_df.to_csv(os.path.join(out_root, "oof_transformer.csv"), index=False)

te_df = pd.DataFrame(test_proba, columns=prob_cols)
te_df.insert(0, "essay_id", test_df["essay_id"].values)
te_df.to_csv(os.path.join(out_root, "test_pred_transformer_proba.csv"), index=False)

pd.DataFrame({"essay_id": test_df["essay_id"].values, "score": test_pred_thr}) \
    .to_csv(os.path.join(out_root, "submission.csv"), index=False)

print("\n" + "="*70)
print(f"阶段 3 聚合完成 ({model})")
print("="*70)
for i, q in enumerate(fold_qwk):
    print(f"  Fold {i}: QWK = {q:.5f}")
print(f"  OOF QWK (argmax)   = {oof_qwk:.5f}")
print(f"  OOF QWK (阈值优化) = {oof_qwk_thr:.5f}")
print(f"  Mean Fold QWK      = {np.mean(fold_qwk):.5f}")
print(f"  test 预测分布(阈值优化):")
print(pd.Series(test_pred_thr).value_counts().sort_index().to_string())
print("="*70)
PYAGG

echo ""
echo "[完成] 结果位于: outputs/transformer/$MODEL/"
echo "  - oof_transformer.csv              (OOF 概率+预测)"
echo "  - test_pred_transformer_proba.csv  (test 6类概率, 供 stacking)"
echo "  - submission.csv                   (提交文件)"
