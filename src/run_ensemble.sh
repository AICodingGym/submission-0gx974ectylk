#!/bin/bash
# ============================================================================
# 阶段 4：集成（冲榜核心）运行脚本
# ============================================================================
# 对应 report/report.md 阶段 4。
#
# 用法：
#   bash src/run_ensemble.sh                              # 自动发现所有基模型
#   bash src/run_ensemble.sh --no_stacking                # 只做加权平均
#   bash src/run_ensemble.sh --temperature 5              # 调整加权温度
#   bash src/run_ensemble.sh --pairs "m1:oof.csv:te.csv" # 额外基模型
#
# 说明：
#   - 自动发现以下基模型输出（无需手动指定）：
#       outputs/oof_baseline_proba.csv + test_pred_baseline_proba.csv  (LightGBM)
#       outputs/transformer/*/oof_transformer.csv + test_pred_transformer_proba.csv
#   - Stacking 使用 LightGBM 元学习器（纯 CPU），需 game 环境（含 lightgbm）。
#   - 输出到 outputs/ensemble/ 下，含 submission.csv。
#
# 前置条件：
#   1. 已运行 train_baseline.py（阶段 1）—— 生成 lgbm_baseline 概率
#   2. 已运行 train_transformer.py（阶段 3）—— 生成 transformer 各骨干概率
#      （至少一个基模型即可运行；基模型越多集成效果越好）
# ============================================================================

set -e

# ---- Python 环境（game 环境含 lightgbm/scipy/sklearn）----
PY=${PYTHON:-python}
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ENSEMBLE_SCRIPT="$SCRIPT_DIR/ensemble.py"

echo "============================================================"
echo " 阶段 4 集成 (Ensemble)"
echo "   Python  : $PY"
echo "   脚本    : $ENSEMBLE_SCRIPT"
echo "   参数    : $@"
echo "============================================================"

# ---- 检查基模型输出是否存在 ----
echo "[检查] 已发现的基模型输出："
BASE_OOF="$SCRIPT_DIR/../outputs/oof_baseline_proba.csv"
BASE_TEST="$SCRIPT_DIR/../outputs/test_pred_baseline_proba.csv"
if [ -f "$BASE_OOF" ] && [ -f "$BASE_TEST" ]; then
    echo "  ✓ LightGBM 基线: oof_baseline_proba.csv"
else
    echo "  ✗ LightGBM 基线: 未找到（建议先运行 train_baseline.py）"
fi

TRANS_DIR="$SCRIPT_DIR/../outputs/transformer"
if [ -d "$TRANS_DIR" ]; then
    for d in "$TRANS_DIR"/*/; do
        d=$(basename "$d")
        [ "$d" = "logs" ] && continue
        OOF="$TRANS_DIR/$d/oof_transformer.csv"
        TE="$TRANS_DIR/$d/test_pred_transformer_proba.csv"
        if [ -f "$OOF" ] && [ -f "$TE" ]; then
            echo "  ✓ Transformer ($d): oof_transformer.csv"
        else
            echo "  ✗ Transformer ($d): 概率文件缺失（可能还在训练中）"
        fi
    done
fi
echo ""

# ---- 运行集成 ----
$PY "$ENSEMBLE_SCRIPT" "$@"

echo ""
echo "============================================================"
echo " 集成完成。结果位于 outputs/ensemble/"
echo "   - submission.csv              (最终提交)"
echo "   - oof_ensemble_proba.csv      (OOF 概率)"
echo "   - test_ensemble_proba.csv     (test 概率)"
echo "   - ensemble_report.txt         (集成报告)"
echo "============================================================"
