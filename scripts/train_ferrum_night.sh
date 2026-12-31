
#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname "$0")/.."

mkdir -p logs checkpoints/ferrum/pretrain

export TOKENIZERS_PARALLELISM=false
export RAYON_NUM_THREADS=4
export HF_HOME="$PWD/data/hf-cache"

# Общий бюджет времени — 6 часов.
DEADLINE=$(( $(date +%s) + 21600 ))

echo "=== Ferrum Code Night Training ==="
date

# Проверяем регистрацию модели до скачивания данных.
uv run python src/train.py --help | grep -q ferrum || {
    echo "Ferrum is not registered in train.py"
    exit 1
}

# Запоминаем текущие процессы дистилляции Calcite.
mapfile -t CALCITE_PIDS < <(
    pgrep -f 'python.*src/distill\.py' || true
)

echo "Calcite processes: ${CALCITE_PIDS[*]:-none}"

# Подготовка данных на CPU.
# Максимум 90 минут на первую подготовку.
echo "Preparing Ferrum datasets..."

timeout 90m nice -n 10 \
    uv run python -u scripts/prepare_ferrum.py \
    2>&1 | tee logs/ferrum-data.log

test -s data/ferrum/mix.txt

# Ждём завершения Calcite.
for pid in "${CALCITE_PIDS[@]}"; do
    echo "Waiting for Calcite PID $pid"

    while kill -0 "$pid" 2>/dev/null; do
        if (( $(date +%s) >= DEADLINE )); then
            echo "Night time budget exhausted"
            exit 0
        fi

        sleep 15
    done
done

MIX=$(cat data/ferrum/mix.txt)

echo "Datasets ready: $MIX"
echo "Calcite has stopped"

# Общие параметры обучения.
COMMON=(
    --stage pretrain
    --model ferrum
    --data-dir data/ferrum
    --mix "$MIX"
    --seq-len 1024
    --rope-theta 50000
    --micro-batch 4
    --grad-accum 8
    --lr 3e-4
    --weight-decay 0.1
    --ram-cache-gb 4
    --prefetch 8
    --no-grad-checkpoint
    --no-compile
    --sync-save
)

# Проверяем реальную работоспособность.
echo "Running smoke test..."

uv run python -u src/train.py \
    "${COMMON[@]}" \
    --out-dir checkpoints/ferrum/smoke \
    --steps 5 \
    --warmup 1 \
    --log-every 1 \
    --eval-every 5 \
    --eval-batches 2 \
    --save-every 5 \
    2>&1 | tee logs/ferrum-smoke.log

REMAINING=$(( DEADLINE - $(date +%s) - 300 ))

if (( REMAINING <= 0 )); then
    echo "No time left for training"
    exit 0
fi

echo "Training budget: $REMAINING seconds"

# Основное предобучение.
timeout --signal=INT --kill-after=120s "${REMAINING}s" \
    uv run python -u src/train.py \
    "${COMMON[@]}" \
    --out-dir checkpoints/ferrum/pretrain \
    --tokens 700000000 \
    --warmup 200 \
    --eval-every 250 \
    --eval-batches 4 \
    --save-every 100 \
    --log-every 10 \
    2>&1 | tee logs/ferrum-training.log

echo "Ferrum training finished"
date
