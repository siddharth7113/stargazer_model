#!/bin/sh
# From about 12:00 UTC on 2026-12-06 MAST reset every download: 41 of the 44 null stars of sector 96 failed, then
# every star of sector 97, each after about 3.5 minutes of retries. This script replaces the null loop of
# resume_fetch.sh after sector 95 and replaces retry_null_s96.sh. Every 20 minutes it downloads one missing null star
# as a probe; when the probe succeeds it fetches the null stars of sectors 96, 97, 99 and 100 (the cache skips the
# stars on disk). A sector is fetched again while it loses more than a tenth of its stars. After twelve hours it
# stops waiting and builds with the stars on disk; the build config records the number of null stars. Then it writes
# NULL_DONE and starts the held-out build, which rl2 and the agent checks wait for.
cd /home/siddharth899/personal_code/star_finder
log=results/real_multi/progress_null.log
deadline=$(( $(date +%s) + 12 * 3600 ))
probe() {
  timeout 300 .venv/bin/python -c "
import json, warnings
warnings.simplefilter('ignore')
from stargazer.data import LightCurveCache
cache = LightCurveCache('data/cache')
for sector in (96, 97, 99, 100):
    for target in json.load(open(f'data/targets_s{sector}_null.json'))['targets']:
        if not cache.has(target['tic'], target['sector']):
            cache.fetch(target['tic'], target['sector'])
            raise SystemExit(0)
" > /dev/null 2>&1
}
until probe; do
  echo "$(date -u +%FT%TZ) MAST probe failed" >> $log
  [ "$(date +%s)" -ge "$deadline" ] && break
  sleep 1200
done
for sector in 96 97 99 100; do
  targets=data/targets_s${sector}_null.json
  total=$(.venv/bin/python -c "import json; print(len(json.load(open('$targets'))['targets']))")
  while :; do
    out=results/real_multi/fetch_null_s${sector}_retry.log
    .venv/bin/stargazer fetch --targets $targets > $out 2>&1
    failed=$(grep -c FAILED $out)
    echo "$(date -u +%FT%TZ) null fetch s$sector retry: failed $failed of $total" >> $log
    [ $((failed * 10)) -le "$total" ] && break
    [ "$(date +%s)" -ge "$deadline" ] && break
    sleep 1200
  done
done
echo "$(date -u +%FT%TZ) NULL_DONE" >> $log
./results/real_s90_s100_v1/build.sh
