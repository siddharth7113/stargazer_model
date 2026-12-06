#!/bin/sh
# Phase 5: the second training run, decided by the owner on 2026-12-06. As rl1 (Inkling-Small, rules prompt, group 8
# at temperature 1.2, learning rate 5e-5, LoRA rank 32, one pass of 25 steps on s98_v3, a checkpoint every 10 steps)
# with two changes: the reward is --reward penalised (a false alarm pays -1; rl1's false alarms rose on the real set
# and on s98_v3), and the test set is the fresh held-out set real_s90_s100_v1 (no star of s98_v3). The rules prompt
# is now d9b3207d (step 4 fixed) and an episode without an answer scores 0. Estimate: about $3 a step and three
# evaluations of the held-out set at about $30 each, so about $165. Owner's standing yes for small models.
cd /home/siddharth899/personal_code/star_finder
until grep -q HELDOUT_BUILD_DONE results/real_s90_s100_v1/progress.log 2>/dev/null; do sleep 60; done
name=rl2_inkling_small_s98_v3_penalised
.venv/bin/stargazer train --episodes data/episodes/s98_v3 --test-episodes data/episodes/real_s90_s100_v1 \
    --model thinkingmachines/Inkling-Small --renderer tml_v0 --prompt rules --reward penalised \
    --batch-size 8 --group-size 8 --temperature 1.2 --learning-rate 5e-5 \
    --steps 25 --eval-every 10 --save-every 10 --seed 0 --wandb-project stargazer \
    --log-path data/train/$name > results/train_$name.log 2>&1
echo "$(date -u +%FT%TZ) finished $name exit $?" >> results/train_rl2.progress
