#!/usr/bin/env bash
set -euo pipefail

cd /home/cs336-2/assignment1-basics
mkdir -p runs

# 6 张卡（不用 4/5）
GPUS=(0 1 2 3 6 7)

# 第二轮：往上探学习率，找“稳定边缘”
LRS=(8e-4 1e-3 1.2e-3 1.5e-3 2e-3 3e-3)

# 你的 wandb entity / project
ENTITY="texvan"
PROJECT="cs336-a1-lr2"

for i in ${!GPUS[@]}; do
  GPU=${GPUS[$i]}
  LR=${LRS[$i]}

  CUDA_VISIBLE_DEVICES=$GPU uv run python -m cs336_basics.train \
    --train_tokens data/tokens/ts_train.bin \
    --valid_tokens data/tokens/ts_valid.bin \
    --token_dtype int32 \
    --vocab_size 10000 \
    --context_length 256 \
    --num_layers 4 --d_model 512 --num_heads 16 --d_ff 1344 --rope_theta 10000 \
    --device cuda:0 \
    --batch_size 64 --steps 1000 \
    --max_lr $LR --min_lr 3e-5 --warmup_iters 100 --cosine_cycle_iters 1000 \
    --beta1 0.9 --beta2 0.95 --eps 1e-8 --weight_decay 0.1 --grad_clip 1.0 \
    --eval_every 200 --eval_batches 20 \
    --log_path runs/ts_lr2_${LR}.jsonl --run_name ts_lr2_${LR}_bs64 \
    --wandb --wandb_mode online --wandb_entity "$ENTITY" --wandb_project "$PROJECT" \
    > runs/ts_lr2_${LR}.out 2>&1 &

  echo "launched lr=${LR} on GPU=${GPU} (log: runs/ts_lr2_${LR}.out)"
done

echo
echo "全部已启动。查看某条日志：tail -f runs/ts_lr2_8e-4.out"



