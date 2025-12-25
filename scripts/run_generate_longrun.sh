#!/usr/bin/env bash
set -euo pipefail

cd /home/cs336-2/assignment1-basics
mkdir -p runs

# 用长跑最终 checkpoint 生成文本（作业 1 7.4）
# 说明：生成时用滑动窗口，所以 max_new_tokens 可以 > context_length

TS=$(date +%Y%m%d-%H%M%S)
EXP_NAME="generate_longrun"
RUN_DIR="runs/${TS}_${EXP_NAME}"
mkdir -p "$RUN_DIR"
ln -sfn "$(pwd)/$RUN_DIR" runs/latest_generate

GPU_ID=1
CUDA_VISIBLE_DEVICES=$GPU_ID uv run python -m cs336_basics.generate \
  --checkpoint runs/ts_longrun_ckpt.pt \
  --vocab_json data/tokenizer/ts_vocab.json \
  --merges_txt data/tokenizer/ts_merges.txt \
  --special_token "<|endoftext|>" \
  --vocab_size 10000 \
  --context_length 256 \
  --num_layers 4 --d_model 512 --num_heads 16 --d_ff 1344 --rope_theta 10000 \
  --device cuda:0 \
  --prompt "Once upon a time" \
  --num_samples 3 \
  --max_new_tokens 400 \
  --temperature 0.8 \
  --top_p 0.95 \
  --eos_token "<|endoftext|>" \
  --seed 0 \
  --out "$RUN_DIR/generations.txt"

echo "done. open: $RUN_DIR/generations.txt"


