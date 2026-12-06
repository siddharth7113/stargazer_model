#!/bin/sh
# Resume of select_and_fetch.sh and select_and_fetch_null.sh on 2026-12-06: the session of 2026-11-14 ended
# during the sector 97 download, before sectors 99 and 100 and before every null download. The cache keeps the
# light curves already on disk. One fetch at a time, so that two runs never rewrite the cache manifest at once.
cd /home/siddharth899/personal_code/star_finder
for sector in 97 99 100; do
  if [ "$sector" != 97 ]; then
    .venv/bin/stargazer targets --real --sector $sector --out data/targets_s${sector}_real.json \
        > results/real_multi/targets_s${sector}.log 2>&1
    echo "$(date -u +%FT%TZ) targets s$sector exit $?" >> results/real_multi/progress.log
  fi
  [ -f data/targets_s${sector}_real.json ] || continue
  .venv/bin/stargazer fetch --targets data/targets_s${sector}_real.json > results/real_multi/fetch_s${sector}.log 2>&1
  echo "$(date -u +%FT%TZ) fetch s$sector exit $? $(tail -1 results/real_multi/fetch_s${sector}.log)" >> results/real_multi/progress.log
done
echo "$(date -u +%FT%TZ) SELECT_AND_FETCH_DONE" >> results/real_multi/progress.log
for sector in 90 91 93 94 95 96 97 99 100; do
  .venv/bin/stargazer fetch --targets data/targets_s${sector}_null.json > results/real_multi/fetch_null_s${sector}.log 2>&1
  echo "$(date -u +%FT%TZ) null fetch s$sector exit $? $(tail -1 results/real_multi/fetch_null_s${sector}.log)" >> results/real_multi/progress_null.log
done
echo "$(date -u +%FT%TZ) NULL_DONE" >> results/real_multi/progress_null.log
