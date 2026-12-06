"""QLP loader variants on the stars of s98_real_qlp_v1 (2026-12-06), scored by the scripted detector.

Each variant is a LightCurveProduct: a QLP flux column and a quality mask. The light curves and the episode
sets are built in the scratch directory below (not committed); each results file goes to
results/ffi_check/variants/. The sets have no catalogue context, the same for every variant. No API cost.
"""

import shutil
import sys
import warnings
from pathlib import Path

from stargazer.data import PRODUCTS, LightCurveCache, LightCurveProduct
from stargazer.episodes import EpisodeSet
from stargazer.evaluate import evaluate
from stargazer.scripted import ScriptedRulesDetector
from stargazer.targets import load_targets

SCRATCH = Path("/tmp/claude-1000/s/289127032679/scratchpad/variants")
ALL_CLEAR = 2**31 - 1
VARIANTS = (
    LightCurveProduct("sys_q0", "QLP", "sys_rm_flux", ALL_CLEAR, None, "_sys_q0"),
    LightCurveProduct("det_q0", "QLP", "det_flux", ALL_CLEAR, None, "_det_q0"),
    LightCurveProduct("sys_default", "QLP", "sys_rm_flux", "default", None, "_sys_default"),
    LightCurveProduct("det_default", "QLP", "det_flux", "default", None, "_det_default"),
)


def main() -> None:
    """Fetch, build and score each variant; print one summary line for each."""
    warnings.simplefilter("ignore")
    real = load_targets(Path("data/targets_s98_real.json"))
    reference = EpisodeSet(Path("data/episodes/s98_real_qlp_v1"))
    kept = {record["tic"] for record in reference.truth.values()}
    every_null = load_targets(Path("data/targets_s98_v3.json"))["targets"]
    nulls = {"targets": [target for target in every_null if target["tic"] in kept]}
    for product in VARIANTS:
        PRODUCTS[product.name] = product
        cache = LightCurveCache(SCRATCH / "cache", product.name)
        for target in real["targets"] + nulls["targets"]:
            try:
                cache.fetch(target["tic"], target["sector"])
            except Exception as error:
                print(product.name, "fetch failed", target["tic"], error, file=sys.stderr)
        out = SCRATCH / f"set_{product.name}"
        shutil.rmtree(out, ignore_errors=True)
        episodes = EpisodeSet.build_real(real, nulls, cache, out, seed=1, n_null=len(nulls["targets"]))
        results = evaluate(ScriptedRulesDetector(), episodes, workers=8)
        results.save(Path(f"results/ffi_check/variants/scripted_{product.name}.json"))
        summary = results.summary
        print(
            f"{product.name} episodes {len(episodes)} planets {summary['n_transit']} "
            f"nulls {summary['n_null']} "
            f"FA {100 * summary['false_alarm_rate']:.1f} comp {100 * summary['completeness_exact']:.1f} "
            f"mean {summary['mean_score']:.3f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
