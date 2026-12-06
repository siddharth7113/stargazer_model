#!/bin/sh
# The FFI product against the 2-minute product on the same stars (2026-12-06). Two real-planet sets from the same
# targets (the confirmed hosts of data/targets_s98_real.json; the null stars of data/targets_s98_v3.json, each once,
# every one cached in both products), the same seed and null draw, one from SPOC 120 s and one from QLP 200 s. The
# masked catalogue context is copied from s98_real_v2. Then the scripted detector and BLS (no API cost) and
# Inkling-Small with the rules prompt at seed 1 (about $5 a set). This compares products, not detectors: the null
# stars are s98_v3 stars, so neither set is held out.
cd /home/siddharth899/personal_code/star_finder
until grep -q FFI_FETCH_DONE results/ffi_check/progress.log 2>/dev/null; do sleep 30; done
n_null=$(.venv/bin/python -c "
import json
from stargazer.data import LightCurveCache
spoc, qlp = LightCurveCache('data/cache'), LightCurveCache('data/cache_ffi', 'qlp')
real = {target['tic'] for target in json.load(open('data/targets_s98_real.json'))['targets']}
nulls = {target['tic'] for target in json.load(open('data/targets_s98_v3.json'))['targets']
         if target['tic'] not in real and spoc.has(target['tic'], target['sector']) and qlp.has(target['tic'], target['sector'])}
print(len(nulls))")
echo "$(date -u +%FT%TZ) null stars cached in both products: $n_null" >> results/ffi_check/progress.log
ebs=data/catalogues/hlsp_tess-ebs_tess_lcf-ffi_s0001-s0026_tess_v1.0_cat.csv
for product in spoc qlp; do
  if [ $product = spoc ]; then cache=data/cache; set=s98_real_spoc_v3; else cache=data/cache_ffi; set=s98_real_qlp_v1; fi
  .venv/bin/stargazer build --real --product $product --cache $cache --targets data/targets_s98_real.json \
      --null-targets data/targets_s98_v3.json --n-null $n_null --seed 1 --out data/episodes/$set \
      > results/ffi_check/build_$set.log 2>&1
  echo "$(date -u +%FT%TZ) build $set exit $? $(tail -1 results/ffi_check/build_$set.log)" >> results/ffi_check/progress.log
  .venv/bin/stargazer context --episodes data/episodes/$set --targets data/targets_s98_real.json data/targets_s98_v3.json \
      --mask-tois --eclipsing-binaries $ebs --reuse data/episodes/s98_real_v2/context.json \
      > results/ffi_check/context_$set.log 2>&1
  echo "$(date -u +%FT%TZ) context $set exit $? $(tail -1 results/ffi_check/context_$set.log)" >> results/ffi_check/progress.log
  .venv/bin/stargazer baseline --episodes data/episodes/$set --detector scripted --workers 8 \
      --out results/ffi_check/scripted_rules_$set.json > results/ffi_check/scripted_rules_$set.log 2>&1
  echo "$(date -u +%FT%TZ) scripted $set exit $?" >> results/ffi_check/progress.log
  .venv/bin/stargazer baseline --episodes data/episodes/$set --detector bls --workers 8 \
      --out results/ffi_check/baseline_bls_$set.json > results/ffi_check/baseline_bls_$set.log 2>&1
  echo "$(date -u +%FT%TZ) bls $set exit $?" >> results/ffi_check/progress.log
done
for set in s98_real_spoc_v3 s98_real_qlp_v1; do
  out=results/ffi_check/agent_inkling_small_${set}_rules_seed1
  .venv/bin/stargazer agent --episodes data/episodes/$set --backend tinker --model thinkingmachines/Inkling-Small \
      --renderer tml_v0 --prompt rules --seed 1 --limit 3 --workers 3 --out ${out}_first3.json > ${out}_first3.log 2>&1
  echo "$(date -u +%FT%TZ) check $set exit $?" >> results/ffi_check/progress.log
done
echo "$(date -u +%FT%TZ) FFI_BUILD_DONE" >> results/ffi_check/progress.log
