#!/bin/sh
# The reference rows after the fix of 2026-12-06 (rules prompt step 4 in the order of the fold tool, hash d9b3207d;
# an episode without an answer scores 0). The owner decided the fix on 2026-12-06; it breaks the comparison with
# every rules run on file. Inkling-Small, frozen toolbox, seeds 1, 2, 3 on s98_v3, seed 1 on s92_v1 and seed 1 on
# s98_real_v2, against results/full_v15parity/. Five processes at eight workers, about $50. The three-episode check
# (check_s98_v3_first3.json) differs from the full_v15parity config only in the prompt hash.
cd /home/siddharth899/personal_code/star_finder
run() {
  out=results/full_v16alias/agent_inkling_small_$1_rules_seed$2
  .venv/bin/stargazer agent --episodes data/episodes/$1 --backend tinker --model thinkingmachines/Inkling-Small \
      --renderer tml_v0 --prompt rules --seed $2 --limit 0 --workers 8 --out $out.json > $out.log 2>&1
  echo "$(date -u +%FT%TZ) finished $out exit $?" >> results/full_v16alias/progress.log
}
run s98_v3 1 & run s98_v3 2 & run s98_v3 3 & run s92_v1 1 & run s98_real_v2 1 &
wait
echo "$(date -u +%FT%TZ) ALIAS_RUNS_DONE" >> results/full_v16alias/progress.log
