#!/bin/sh
# Three-episode checks on the held-out set real_s90_s100_v1, rules prompt d9b3207d, seed 1, one per model, side by
# side: Inkling-Small (three seeds follow) and the four large models (owner's explicit yes on 2026-12-06 for all
# four on this set, about $745 at the October rates). The full runs start after these trajectories are read.
cd /home/siddharth899/personal_code/star_finder
until grep -q HELDOUT_BUILD_DONE results/real_s90_s100_v1/progress.log 2>/dev/null; do sleep 60; done
check() {
  out=results/real_s90_s100_v1/check_$1_first3
  .venv/bin/stargazer agent --episodes data/episodes/real_s90_s100_v1 --backend tinker --model $2 \
      --renderer $3 --prompt rules --seed 1 --limit 3 --workers 3 --out $out.json > $out.log 2>&1
  echo "$(date -u +%FT%TZ) check $1 exit $?" >> results/real_s90_s100_v1/progress.log
}
check inkling_small thinkingmachines/Inkling-Small tml_v0 &
check inkling thinkingmachines/Inkling tml_v0 &
check nemotron3_ultra nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16 nemotron3_ultra &
check qwen35_397b Qwen/Qwen3.5-397B-A17B qwen3_5 &
check kimi_k26 moonshotai/Kimi-K2.6 kimi_k26 &
wait
echo "$(date -u +%FT%TZ) CHECKS_DONE" >> results/real_s90_s100_v1/progress.log
