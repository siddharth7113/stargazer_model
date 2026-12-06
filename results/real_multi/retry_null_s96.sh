#!/bin/sh
# 37 of the 44 null stars of sector 96 failed on MAST connection resets during resume_fetch.sh (2026-12-06). Retry
# them once the other downloads end, then start the held-out build. The cache skips stars already on disk.
cd /home/siddharth899/personal_code/star_finder
until grep -q NULL_DONE results/real_multi/progress_null.log 2>/dev/null; do sleep 60; done
.venv/bin/stargazer fetch --targets data/targets_s96_null.json > results/real_multi/fetch_null_s96_retry.log 2>&1
echo "$(date -u +%FT%TZ) null fetch s96 retry exit $? $(tail -1 results/real_multi/fetch_null_s96_retry.log)" >> results/real_multi/progress_null.log
./results/real_s90_s100_v1/build.sh
