#!/bin/bash
# =============================================================================
# run_bolt_pipeline.sh — BOLT 独立特征提取、配对、调参训练与打分脚本
# =============================================================================
# 说明：
#   与 O0~O3 主数据集（data/llvm_test_suite/ + train_set/）完全隔离。
#   默认读取 data/bolt_case_study/，输出至 train_set_bolt/，使用
#   PairTransformer 的 `bolt_transformer` 调优预设。
#
# 用法：
#   bash experiments/llvm_test_suite/run_bolt_pipeline.sh
#   VARIANTS="O2-bolt,O2-bolt-opt" bash experiments/llvm_test_suite/run_bolt_pipeline.sh
#   SKIP_TRAIN=1 bash experiments/llvm_test_suite/run_bolt_pipeline.sh
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-$PROJECT_ROOT/.venv/bin/python3}"

DATA_ROOT="${DATA_ROOT:-data/bolt_case_study}"
TRAIN_DIR="${TRAIN_DIR:-train_set_bolt}"
MANIFEST_PREFIX="${MANIFEST_PREFIX:-manifest_bcc}"
VARIANTS="${VARIANTS:-O2-bolt,O2-bolt-opt,O3-bolt,O3-bolt-opt}"
CONFIG_PRESET="${CONFIG_PRESET:-bolt_transformer}"
SCORE_PREFIX="${SCORE_PREFIX:-$TRAIN_DIR/score_tune_fine_variant}"
SEED="${SEED:-42}"
DEVICE="${DEVICE:-}"
SKIP_TRAIN="${SKIP_TRAIN:-0}"
NO_REVERSE="${NO_REVERSE:-0}"

usage() {
    echo "用法: $0 [--data-root DIR] [--output DIR] [--manifest-prefix PREFIX]"
    echo "         [--variants V1,V2,...] [--config PRESET] [--seed N]"
    echo "         [--device DEV] [--skip-train] [--no-reverse]"
    exit 0
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --data-root)       DATA_ROOT="$2"; shift 2 ;;
        --output)          TRAIN_DIR="$2"; shift 2 ;;
        --manifest-prefix) MANIFEST_PREFIX="$2"; shift 2 ;;
        --variants)        VARIANTS="$2"; shift 2 ;;
        --config)          CONFIG_PRESET="$2"; shift 2 ;;
        --seed)            SEED="$2"; shift 2 ;;
        --device)          DEVICE="$2"; shift 2 ;;
        --skip-train)      SKIP_TRAIN=1; shift ;;
        --no-reverse)      NO_REVERSE=1; shift ;;
        -h|--help)         usage ;;
        *) echo "未知参数: $1" >&2; exit 1 ;;
    esac
done

cd "$PROJECT_ROOT"

if [[ ! -x "$PYTHON_BIN" ]]; then
    PYTHON_BIN="$(command -v python3)"
fi

echo "============================================================"
echo "  BOLT 独立训练与打分流水线 (隔离于 O0~O3 train_set/)"
echo "============================================================"
echo "  DATA_ROOT       : $DATA_ROOT"
echo "  TRAIN_DIR       : $TRAIN_DIR"
echo "  MANIFEST_PREFIX : $MANIFEST_PREFIX"
echo "  VARIANTS        : $VARIANTS"
echo "  CONFIG_PRESET   : $CONFIG_PRESET"
echo "  SCORE_PREFIX    : $SCORE_PREFIX"
echo "  SEED            : $SEED"
echo

# 1. 构建运行级特征
"$PYTHON_BIN" scripts/build_run_features.py \
    --data-root "$DATA_ROOT" \
    --manifest-prefix "$MANIFEST_PREFIX" \
    --variants "$VARIANTS" \
    --output "$TRAIN_DIR"

# 2. 构建配对表
PAIR_ARGS=(
    --zscore "$TRAIN_DIR/run_features_zscore.parquet"
    --raw "$TRAIN_DIR/run_features.parquet"
    --variants "$VARIANTS"
    --output "$TRAIN_DIR"
)
if [[ "$NO_REVERSE" -eq 1 ]]; then
    PAIR_ARGS+=(--no-reverse)
fi
"$PYTHON_BIN" scripts/build_pair_table.py "${PAIR_ARGS[@]}"

# 3. 训练 PairTransformer (bolt_transformer 预设)
if [[ "$SKIP_TRAIN" -eq 0 ]]; then
    TRAIN_ARGS=(
        --pairs "$TRAIN_DIR/pairs.parquet"
        --output "$TRAIN_DIR"
        --config "$CONFIG_PRESET"
        --seed "$SEED"
    )
    if [[ -n "$DEVICE" ]]; then
        TRAIN_ARGS+=(--device "$DEVICE")
    fi
    "$PYTHON_BIN" scripts/train_transformer.py "${TRAIN_ARGS[@]}"
else
    echo "[skip] 跳过训练 (SKIP_TRAIN=1)"
fi

# 4. 构建锚点集与时间评分表（以 VARIANTS 首个变体作为基线，默认 O2-bolt）
BASELINE_VARIANT="${VARIANTS%%,*}"
ANCHOR_ARGS=()
IFS=',' read -ra _VAR_ARR <<< "$VARIANTS"
for _v in "${_VAR_ARR[@]}"; do
    ANCHOR_ARGS+=("$_v")
done

"$PYTHON_BIN" scripts/build_anchor_set.py \
    --raw "$TRAIN_DIR/run_features.parquet" \
    --zscore "$TRAIN_DIR/run_features_zscore.parquet" \
    --output "$TRAIN_DIR/anchor_set.parquet" \
    --anchors "${ANCHOR_ARGS[@]}"

"$PYTHON_BIN" scripts/build_time_score_table.py \
    --input "$TRAIN_DIR/run_features.parquet" \
    --baseline "$BASELINE_VARIANT" \
    --output "$TRAIN_DIR/time_scores.parquet" \
    --summary-json "$TRAIN_DIR/time_score_filter_summary.json"

# 5. Pair 校准 + 评分层精调 + 打分与时间外部验证
if [[ -f "$TRAIN_DIR/model_transformer.pt" ]]; then
    CAL_ARGS=(
        --model "$TRAIN_DIR/model_transformer.pt"
        --pairs "$TRAIN_DIR/pairs.parquet"
        --output "$TRAIN_DIR/pair_calibration.json"
        --report "$TRAIN_DIR/pair_calibration_report.json"
        --seed "$SEED"
    )
    if [[ -n "$DEVICE" ]]; then
        CAL_ARGS+=(--device "$DEVICE")
    fi
    "$PYTHON_BIN" scripts/fit_pair_calibration.py "${CAL_ARGS[@]}"

    TUNE_ARGS=(
        --model "$TRAIN_DIR/model_transformer.pt"
        --anchor-set "$TRAIN_DIR/anchor_set.parquet"
        --zscore "$TRAIN_DIR/run_features_zscore.parquet"
        --time-scores "$TRAIN_DIR/time_scores.parquet"
        --output-prefix "$SCORE_PREFIX"
    )
    if [[ -n "$DEVICE" ]]; then
        TUNE_ARGS+=(--device "$DEVICE")
    fi
    "$PYTHON_BIN" scripts/tune_score_program_fine.py "${TUNE_ARGS[@]}"

    SCORE_ARGS=(
        --model "$TRAIN_DIR/model_transformer.pt"
        --anchor-set "$TRAIN_DIR/anchor_set.parquet"
        --zscore "$TRAIN_DIR/run_features_zscore.parquet"
        --output "$TRAIN_DIR/scores.parquet"
        --eval-output "$TRAIN_DIR/score_eval.json"
        --tuned-defaults-json "${SCORE_PREFIX}_best.json"
        --pair-calibration-json "$TRAIN_DIR/pair_calibration.json"
    )
    if [[ -n "$DEVICE" ]]; then
        SCORE_ARGS+=(--device "$DEVICE")
    fi
    "$PYTHON_BIN" scripts/score_program.py "${SCORE_ARGS[@]}"

    "$PYTHON_BIN" scripts/evaluate_score_vs_time.py \
        --scores "$TRAIN_DIR/scores.parquet" \
        --time-scores "$TRAIN_DIR/time_scores.parquet" \
        --output "$TRAIN_DIR/score_time_eval.json"
else
    echo "[warn] 未找到 $TRAIN_DIR/model_transformer.pt，跳过打分"
fi
