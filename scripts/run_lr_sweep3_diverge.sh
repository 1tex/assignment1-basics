#!/usr/bin/env bash
set -euo pipefail

cd /home/cs336-2/assignment1-basics
mkdir -p runs

# 6 张卡（不用 4/5）
GPUS=(0 1 2 3 6 7)

# 第三轮：继续提高 max_lr，目标是出现“发散/不稳”的曲线（用于讲义 7.2(b)）
# 说明：如果 1e-2 仍然稳定，就继续往上加（例如 2e-2 / 3e-2）。
LRS=(3e-3 4e-3 6e-3 8e-3 1e-2 1.5e-2)

# wandb entity / project
ENTITY="texvan"
PROJECT="cs336-a1-lr3-diverge"

STEPS=1000
EVAL_EVERY=200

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
    --batch_size 64 --steps ${STEPS} \
    --max_lr ${LR} --min_lr 3e-5 --warmup_iters 100 --cosine_cycle_iters ${STEPS} \
    --beta1 0.9 --beta2 0.95 --eps 1e-8 --weight_decay 0.1 --grad_clip 1.0 \
    --eval_every ${EVAL_EVERY} --eval_batches 20 \
    --log_path runs/ts_lr3_${LR}.jsonl --run_name ts_lr3_${LR}_bs64 \
    --wandb --wandb_mode online --wandb_entity "$ENTITY" --wandb_project "$PROJECT" \
    > runs/ts_lr3_${LR}.out 2>&1 &

  echo "launched lr=${LR} on GPU=${GPU} (log: runs/ts_lr3_${LR}.out)"
done

echo
echo "全部已启动。建议重点观察 1e-2 / 1.5e-2 是否出现 loss/val_loss 爆炸或 NaN。"
echo "查看某条日志：tail -f runs/ts_lr3_1e-2.out"



