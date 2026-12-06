#!/bin/sh
# Evaluation of the first training run's final checkpoint (rl1, LOGBOOK 2026-11-14) through TinkerBackend with
# model_path, the rules prompt and the model card's sampling, seed 1. The three-episode check
# (check_s92_v1_first3.json) showed the checkpoint path as the only config difference from the full_v15parity
# rows. Held-out s92_v1 and real s98_real_v2 against full_v15parity and the ebmasked row; s98_v3, the training
# set, against the seed-1 parity row. Three processes at eight workers, about $30.
cd /home/siddharth899/personal_code/star_finder
checkpoint=tinker://b6f1633f-6dbb-51f5-8ac6-b2f58477faeb:train:0/sampler_weights/final
run() {
  out=results/rl1_eval/agent_rl1_final_$1_rules_seed1
  .venv/bin/stargazer agent --episodes data/episodes/$1 --backend tinker --model thinkingmachines/Inkling-Small \
      --model-path $checkpoint --renderer tml_v0 --prompt rules --seed 1 --limit 0 --workers 8 \
      --out $out.json > $out.log 2>&1
  echo "$(date -u +%FT%TZ) finished $out exit $?" >> results/rl1_eval/progress.log
}
run s92_v1 & run s98_real_v2 & run s98_v3 &
wait
echo "$(date -u +%FT%TZ) RL1_EVAL_DONE" >> results/rl1_eval/progress.log
