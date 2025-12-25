#!/usr/bin/env bash
set -euo pipefail

cd /home/cs336-2/assignment1-basics
mkdir -p runs

# 自动 run 目录（时间戳 + 实验名）
TS=$(date +%Y%m%d-%H%M%S)
EXP_NAME="batch_probe_ctx256"
RUN_DIR="runs/${TS}_${EXP_NAME}"
mkdir -p "$RUN_DIR"
ln -sfn "$(pwd)/$RUN_DIR" runs/latest_batch_probe

# GPU0 正在跑 longrun；按你的要求：不使用 GPU4/5
GPUS=(1 2 3 6 7)

# 在 40GB A800 上做 batch 探测（同一模型/ctx，短跑即可看显存与稳定性）
# 数量需与 GPUS 一致；这里用更“保守 + 递增”的点，避免一上来就 OOM 秒退
BATCHES=(192 256 320 384 448)

ENTITY="texvan"
PROJECT="cs336-a1-batch-probe"

STEPS=300
EVAL_EVERY=100
EVAL_BATCHES=10

for i in ${!GPUS[@]}; do
  GPU=${GPUS[$i]}
  BS=${BATCHES[$i]}
  RUN_NAME="batch_probe_bs${BS}__${TS}"

  CUDA_VISIBLE_DEVICES=$GPU uv run python -m cs336_basics.train \
    --train_tokens data/tokens/ts_train.bin \
    --valid_tokens data/tokens/ts_valid.bin \
    --token_dtype int32 \
    --vocab_size 10000 \
    --context_length 256 \
    --num_layers 4 --d_model 512 --num_heads 16 --d_ff 1344 --rope_theta 10000 \
    --device cuda:0 \
    --batch_size ${BS} --steps ${STEPS} \
    --max_lr 2e-3 --min_lr 2e-4 --warmup_iters 50 --cosine_cycle_iters ${STEPS} \
    --beta1 0.9 --beta2 0.95 --eps 1e-8 --weight_decay 0.1 --grad_clip 1.0 \
    --eval_every ${EVAL_EVERY} --eval_batches ${EVAL_BATCHES} \
    --amp --amp_dtype bf16 \
    --summary_path "$RUN_DIR/bs${BS}_summary.tsv" \
    --log_path "$RUN_DIR/bs${BS}_metrics.jsonl" --run_name "$RUN_NAME" \
    --wandb --wandb_mode online --wandb_entity "$ENTITY" --wandb_project "$PROJECT" \
    > "$RUN_DIR/bs${BS}_stdout.out" 2>&1 &

  echo "launched batch_probe bs=${BS} on GPU=${GPU} (log: $RUN_DIR/bs${BS}_stdout.out)"
done

echo
echo "全部已启动。run dir: $RUN_DIR"
echo "查看某条日志：tail -f $RUN_DIR/bs320_stdout.out"
echo "短 summary：ls -1 $RUN_DIR/*_summary.tsv"

