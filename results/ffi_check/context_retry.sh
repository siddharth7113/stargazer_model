#!/bin/sh
# The contexts of build_and_run.sh failed: 14 of the 38 null stars are not in the reused s98_real_v2 context, and their
# queries went to Strasbourg, which returns 404. Retry through the Harvard Vizier mirror, Gaia from MAST.
cd /home/siddharth899/personal_code/star_finder
set -a; . ./.env; set +a
for set in s98_real_spoc_v3 s98_real_qlp_v1; do
  .venv/bin/stargazer context --episodes data/episodes/$set --targets data/targets_s98_real.json data/targets_s98_v3.json \
      --mask-tois --gaia-source mast --vizier-server vizier.cfa.harvard.edu \
      --eclipsing-binaries data/catalogues/hlsp_tess-ebs_tess_lcf-ffi_s0001-s0026_tess_v1.0_cat.csv \
      --reuse data/episodes/s98_real_v2/context.json > results/ffi_check/context_retry_$set.log 2>&1
  echo "$(date -u +%FT%TZ) context retry $set exit $? $(tail -1 results/ffi_check/context_retry_$set.log)" >> results/ffi_check/progress.log
done
