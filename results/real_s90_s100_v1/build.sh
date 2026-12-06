#!/bin/sh
# The fresh held-out set of 2026-12-06: confirmed single-planet hosts of sectors 90 to 100 (without 92 and 98; no list
# for 99, its MAST query hung), the flux as observed, null stars from the same sectors, each star once. Every star of
# s98_v3, s92_v1 and s98_real_v2 is left out (--exclude-sets), so no tool, prompt or training run has read any star
# of it. It is the held-out set from this date: never design a tool or a prompt from its failures. The masked context
# is fetched afresh. Public archives only; no API cost.
cd /home/siddharth899/personal_code/star_finder
until grep -q NULL_DONE results/real_multi/progress_null.log 2>/dev/null; do sleep 60; done
set -a; . ./.env; set +a
real=""; nulls=""
for sector in 90 91 93 94 95 96 97 99 100; do
  [ -f data/targets_s${sector}_real.json ] && real="$real data/targets_s${sector}_real.json"
  [ -f data/targets_s${sector}_null.json ] && nulls="$nulls data/targets_s${sector}_null.json"
done
n_null=$(.venv/bin/python -c "
import json, sys
from stargazer.data import LightCurveCache
from stargazer.episodes import EpisodeSet
cache = LightCurveCache('data/cache')
excluded = {r['tic'] for name in ('s98_v3', 's92_v1', 's98_real_v2') for r in EpisodeSet('data/episodes/' + name).truth.values()}
real = {t['tic'] for path in '$real'.split() for t in json.load(open(path))['targets']}
seen = set()
for path in '$nulls'.split():
    for target in json.load(open(path))['targets']:
        if target['tic'] not in excluded | real and cache.has(target['tic'], target['sector']):
            seen.add(target['tic'])
print(len(seen))")
echo "$(date -u +%FT%TZ) distinct cached null stars: $n_null" >> results/real_s90_s100_v1/progress.log
.venv/bin/stargazer build --real --targets $real --null-targets $nulls --n-null $n_null --seed 1 \
    --exclude-sets data/episodes/s98_v3 data/episodes/s92_v1 data/episodes/s98_real_v2 \
    --out data/episodes/real_s90_s100_v1 > results/real_s90_s100_v1/build.log 2>&1
echo "$(date -u +%FT%TZ) build exit $? $(tail -1 results/real_s90_s100_v1/build.log)" >> results/real_s90_s100_v1/progress.log
.venv/bin/stargazer context --episodes data/episodes/real_s90_s100_v1 --targets $real $nulls --mask-tois \
    --gaia-source mast --vizier-server vizier.cfa.harvard.edu \
    --eclipsing-binaries data/catalogues/hlsp_tess-ebs_tess_lcf-ffi_s0001-s0026_tess_v1.0_cat.csv \
    > results/real_s90_s100_v1/context.log 2>&1
echo "$(date -u +%FT%TZ) context exit $? $(tail -1 results/real_s90_s100_v1/context.log)" >> results/real_s90_s100_v1/progress.log
for detector in scripted bls; do
  .venv/bin/stargazer baseline --episodes data/episodes/real_s90_s100_v1 --detector $detector --workers 8 \
      --out results/real_s90_s100_v1/baseline_${detector}.json > results/real_s90_s100_v1/baseline_${detector}.log 2>&1
  echo "$(date -u +%FT%TZ) baseline $detector exit $?" >> results/real_s90_s100_v1/progress.log
done
echo "$(date -u +%FT%TZ) HELDOUT_BUILD_DONE" >> results/real_s90_s100_v1/progress.log
