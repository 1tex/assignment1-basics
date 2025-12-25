#!/usr/bin/env bash
set -euo pipefail

cd /home/cs336-2/assignment1-basics
mkdir -p runs

# 自动 run 目录（时间戳 + 关键信息）
TS=$(date +%Y%m%d-%H%M%S)
EXP_NAME="ts_longrun_lr2e-3_bs64_ctx256_s20000"
RUN_DIR="runs/${TS}_${EXP_NAME}"
mkdir -p "$RUN_DIR"
ln -sfn "$(pwd)/$RUN_DIR" runs/latest_longrun

# 单卡长跑：先用一张卡把“最终可交付曲线 + checkpoint + 可生成文本的模型”跑出来
# 讲义 TinyStories token 预算：batch 64 * steps 20000 * ctx 256 = 327,680,000 tokens
GPU_ID=0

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
  --batch_size 64 --steps 20000 \
  --max_lr 2e-3 --min_lr 2e-4 --warmup_iters 500 --cosine_cycle_iters 20000 \
  --beta1 0.9 --beta2 0.95 --eps 1e-8 --weight_decay 0.1 --grad_clip 1.0 \
  --amp --amp_dtype bf16 \
  --eval_every 1000 --eval_batches 20 \
  --summary_path "$RUN_DIR/summary.tsv" \
  --log_path "$RUN_DIR/metrics.jsonl" --run_name "$RUN_NAME" \
  --save_path "$RUN_DIR/ckpt.pt" --save_every 5000 \
  --wandb --wandb_mode online --wandb_entity "$ENTITY" --wandb_project "$PROJECT" \
  > "$RUN_DIR/stdout.out" 2>&1 &

echo "launched longrun on GPU=${GPU_ID}"
echo "run dir: $RUN_DIR"
echo "logs: tail -f $RUN_DIR/stdout.out"
echo "metrics: tail -n 2 $RUN_DIR/metrics.jsonl"

