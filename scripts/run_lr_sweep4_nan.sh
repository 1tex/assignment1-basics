#!/usr/bin/env bash
set -euo pipefail

cd /home/cs336-2/assignment1-basics
mkdir -p runs

# 6 张卡（不用 4/5）
GPUS=(0 1 2 3 6 7)

# 第四轮：目标是“明确发散/NaN”的曲线（用于讲义 7.2(b)）
# 关键：关闭梯度裁剪，让数值不稳定更容易显现。
LRS=(2e-2 3e-2 5e-2 8e-2 1e-1 2e-1)

# wandb entity / project（保持一致即可）
ENTITY="texvan"
PROJECT="cs336-a1-lr4-nan"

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
    --beta1 0.9 --beta2 0.95 --eps 1e-8 --weight_decay 0.1 --grad_clip 0 \
    --eval_every ${EVAL_EVERY} --eval_batches 20 \
    --log_path runs/ts_lr4_${LR}.jsonl --run_name ts_lr4_${LR}_noclip \
    --wandb --wandb_mode online --wandb_entity "$ENTITY" --wandb_project "$PROJECT" \
    > runs/ts_lr4_${LR}.out 2>&1 &

  echo "launched lr=${LR} (noclip) on GPU=${GPU}  log=runs/ts_lr4_${LR}.out"
done

echo
echo "全部已启动。重点关注是否出现：loss 迅速飙升 / NaN / inf / val_loss 爆炸。"
echo "查看日志：tail -f runs/ts_lr4_2e-2.out"



