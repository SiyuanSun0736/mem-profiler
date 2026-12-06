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

# 4. 生成基准评分
if [[ -f "$TRAIN_DIR/model_transformer.pt" ]]; then
    SCORE_ARGS=(
        --zscore "$TRAIN_DIR/run_features_zscore.parquet"
        --raw "$TRAIN_DIR/run_features.parquet"
        --model "$TRAIN_DIR/model_transformer.pt"
        --output-prefix "$SCORE_PREFIX"
        --variant-aware-anchor
    )
    if [[ -n "$DEVICE" ]]; then
        SCORE_ARGS+=(--device "$DEVICE")
    fi
    "$PYTHON_BIN" scripts/score_program.py "${SCORE_ARGS[@]}"
else
    echo "[warn] 未找到 $TRAIN_DIR/model_transformer.pt，跳过打分"
fi
