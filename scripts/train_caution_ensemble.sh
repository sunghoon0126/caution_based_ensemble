#!/usr/bin/env bash

set -euo pipefail

# ============================================================
# Experiment settings
# ============================================================

SEEDS=(42 43 44 45 46 47 48 49 50 51)

# GPU indices passed as arguments.
# Default: GPU 0 only.
if [[ "$#" -gt 0 ]]; then
    GPUS=("$@")
else
    GPUS=(0)
fi

REWARD_MODEL="OpenAssistant/reward-model-deberta-v3-large-v2"

BATCH_SIZE=8
EPOCHS=5
LR=1e-5
WARMUP_STEPS=50

# ============================================================
# Paths
# ============================================================

PROJECT_ROOT="$HOME/workplace/caution_based_ensemble"
CAUTION_ROOT="$HOME/workplace/Caution"

OUTPUT_ROOT="$PROJECT_ROOT/outputs/caution_ensemble"
CHECKPOINT_ROOT="$OUTPUT_ROOT/checkpoints"

TRAIN_RESPONSES="$OUTPUT_ROOT/data/train_responses.jsonl"

LOG_ROOT="$PROJECT_ROOT/logs/caution_ensemble/training"

mkdir -p "$CHECKPOINT_ROOT" "$LOG_ROOT"

# ============================================================
# Preflight
# ============================================================

if [[ ! -f "$TRAIN_RESPONSES" ]]; then
    echo "Training responses not found:"
    echo "$TRAIN_RESPONSES"
    exit 1
fi

NUM_RESPONSES=$(wc -l < "$TRAIN_RESPONSES")

if [[ "$NUM_RESPONSES" -ne 5000 ]]; then
    echo "Expected 5000 responses, found $NUM_RESPONSES"
    exit 1
fi

cd "$CAUTION_ROOT"

export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$CAUTION_ROOT"

echo "=================================================="
echo "Caution Ensemble Training"
echo "=================================================="
echo "Seeds       : ${SEEDS[*]}"
echo "GPUs        : ${GPUS[*]}"
echo "Responses   : $TRAIN_RESPONSES"
echo "Batch size  : $BATCH_SIZE"
echo "Epochs      : $EPOCHS"
echo "LR          : $LR"
echo "=================================================="

# ============================================================
# Train one predictor
# ============================================================

train_one() {
    local seed="$1"
    local gpu="$2"

    local seed_name
    seed_name=$(printf "seed_%03d" "$seed")

    local output_dir="$CHECKPOINT_ROOT/$seed_name"
    local log_file="$LOG_ROOT/${seed_name}.log"

    # Skip models completed by this script.
    if [[ -f "$output_dir/TRAINING_COMPLETE" ]] && \
       [[ -s "$output_dir/rnd_predictor.pt" ]] && \
       [[ -s "$output_dir/rnd_config.json" ]]; then

        echo "[SKIP] seed=$seed already completed"
        return 0
    fi

    if [[ -d "$output_dir" ]] && \
       [[ -n "$(ls -A "$output_dir")" ]]; then
        echo "[ERROR] Incomplete output directory:"
        echo "$output_dir"
        echo "Inspect or rename it before restarting."
        return 1
    fi

    mkdir -p "$output_dir"

    echo "=================================================="
    echo "[START] seed=$seed GPU=$gpu"
    echo "Output: $output_dir"
    echo "Log   : $log_file"
    echo "=================================================="

    CUDA_VISIBLE_DEVICES="$gpu" \
    python -u train_rnd.py \
        --seed "$seed" \
        --dataset-type gsm8k \
        --reward-model-path "$REWARD_MODEL" \
        --target-layers 10 \
        --predictor-layers 10 \
        --rnd-weight 0.2 \
        --batch-size "$BATCH_SIZE" \
        --num-epochs "$EPOCHS" \
        --learning-rate "$LR" \
        --warmup-steps "$WARMUP_STEPS" \
        --max-examples 5000 \
        --responses-file "$TRAIN_RESPONSES" \
        --output-path "$output_dir" \
        --device cuda \
        --exact-architecture false \
        --embedding-strategy shared_trainable \
        --use-projection true \
        2>&1 | tee "$log_file"

    # Verify expected checkpoint files exist.
    if [[ ! -s "$output_dir/rnd_predictor.pt" ]] || \
       [[ ! -s "$output_dir/rnd_config.json" ]]; then

        echo "[ERROR] Missing checkpoint for seed=$seed"
        return 1
    fi

    sha256sum "$TRAIN_RESPONSES" \
        > "$output_dir/training_data_sha256.txt"

    touch "$output_dir/TRAINING_COMPLETE"

    echo "[DONE] seed=$seed GPU=$gpu"
}

# ============================================================
# GPU worker
# Each GPU trains its assigned models sequentially.
# ============================================================

run_worker() {
    local worker_index="$1"
    local gpu="$2"

    local num_workers="${#GPUS[@]}"
    local num_models="${#SEEDS[@]}"

    for ((i=worker_index; i<num_models; i+=num_workers)); do
        train_one "${SEEDS[$i]}" "$gpu" || return 1
    done
}

# ============================================================
# Start workers
# ============================================================

PIDS=()

for i in "${!GPUS[@]}"; do

    run_worker "$i" "${GPUS[$i]}" &

    PIDS+=("$!")

done

FAILED=0

for pid in "${PIDS[@]}"; do
    if ! wait "$pid"; then
        FAILED=1
    fi
done

if [[ "$FAILED" -ne 0 ]]; then
    echo "One or more training workers failed."
    exit 1
fi

echo "=================================================="
echo "ALL CAUTION PREDICTORS TRAINED"
echo "=================================================="