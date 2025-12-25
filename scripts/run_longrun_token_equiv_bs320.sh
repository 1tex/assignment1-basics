#!/usr/bin/env bash
set -euo pipefail

cd /home/cs336-2/assignment1-basics
mkdir -p runs

# token 等价对比：保持总 tokens 与原 longrun 一致
# 原 longrun: bs=64, steps=20000, ctx=256 -> tokens = 64*20000*256 = 327,680,000
# 本实验:  bs=320, ctx=256 -> steps = 327,680,000 / (320*256) = 4000

TS=$(date +%Y%m%d-%H%M%S)
EXP_NAME="ts_longrun_token_equiv_bs320_ctx256_s4000"
RUN_DIR="runs/${TS}_${EXP_NAME}"
mkdir -p "$RUN_DIR"
ln -sfn "$(pwd)/$RUN_DIR" runs/latest_longrun_token_equiv

GPU_ID=1

# wandb
ENTITY="texvan"
PROJECT="cs336-a1-longrun"
RUN_NAME="${EXP_NAME}__${TS}"

CUDA_VISIBLE_DEVICES=$GPU_ID uv run python -m cs336_basics.train \
  --train_tokens data/tokens/ts_train.bin \
  --valid_tokens data/tokens/ts_valid.bin \
  --token_dtype int32 \
  --vocab_size 10000 \
  --context_length 256 \
  --num_layers 4 --d_model 512 --num_heads 16 --d_ff 1344 --rope_theta 10000 \
  --device cuda:0 \
  --batch_size 320 --steps 4000 \
  --max_lr 2e-3 --min_lr 2e-4 --warmup_iters 100 --cosine_cycle_iters 4000 \
  --beta1 0.9 --beta2 0.95 --eps 1e-8 --weight_decay 0.1 --grad_clip 1.0 \
  --amp --amp_dtype bf16 \
  --eval_every 200 --eval_batches 20 \
  --summary_path "$RUN_DIR/summary.tsv" \
  --log_path "$RUN_DIR/metrics.jsonl" --run_name "$RUN_NAME" \
  --save_path "$RUN_DIR/ckpt.pt" --save_every 1000 \
  --wandb --wandb_mode online --wandb_entity "$ENTITY" --wandb_project "$PROJECT" \
  > "$RUN_DIR/stdout.out" 2>&1 &

echo "launched token-equivalent longrun on GPU=${GPU_ID}"
echo "run dir: $RUN_DIR"
echo "logs: tail -f $RUN_DIR/stdout.out"
echo "summary: cat $RUN_DIR/summary.tsv"



