#!/bin/sh
# The first use of the FFI product (2026-12-06): the QLP light curves of the stars of s98_real_v2 (the 43 confirmed
# hosts of data/targets_s98_real.json and the null stars of data/targets_s98_v3.json), so that the same stars can be
# compared in the two products. Public archive only; no API cost. A cache directory of its own, so this run and the
# multi-sector downloads never rewrite one manifest at the same time.
cd /home/siddharth899/personal_code/star_finder
for name in s98_real s98_v3; do
  .venv/bin/stargazer fetch --targets data/targets_$name.json --product qlp --cache data/cache_ffi \
      > results/ffi_check/fetch_$name.log 2>&1
  echo "$(date -u +%FT%TZ) qlp fetch $name exit $? $(tail -1 results/ffi_check/fetch_$name.log)" >> results/ffi_check/progress.log
done
echo "$(date -u +%FT%TZ) FFI_FETCH_DONE" >> results/ffi_check/progress.log
