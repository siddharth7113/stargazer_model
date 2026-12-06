"""Unit tests for stargazer.episodes: building, reading and verifying an episode set on a fake cache."""

import json
from pathlib import Path

import numpy as np
import pytest

from stargazer.context import BTJD_OFFSET
from stargazer.episodes import BuildConfig, EpisodeSet, catalogue_transit
from stargazer.inject import inject, make_truth


def _build(fake_cache, tmp_path, name="a", **kwargs):
    """Build a small set in ``tmp_path/name`` with 6 episodes and seed 1 unless overridden."""
    cache, targets, targets_path = fake_cache
    cfg = BuildConfig(**{"n_episodes": 6, "seed": 1, **kwargs})
    return EpisodeSet.build(targets, cache, tmp_path / name, cfg, targets_path)


def _episode_hashes(episodes):
    """Hashes of the episode and truth files, excluding config.json which carries a timestamp."""
    files = json.loads((episodes.root / "manifest.json").read_text())["files"]
    return {key: value for key, value in files.items() if key != "config.json"}


def test_same_seed_gives_identical_files(fake_cache, tmp_path):
    """Two builds with the same inputs and seed produce identical episode and truth files."""
    first = _build(fake_cache, tmp_path, "a", seed=7)
    second = _build(fake_cache, tmp_path, "b", seed=7)
    assert _episode_hashes(first) == _episode_hashes(second)


def test_different_seed_gives_different_files(fake_cache, tmp_path):
    """The seed must change the draws, or the determinism test above would be vacuous."""
    first = _build(fake_cache, tmp_path, "a", seed=1)
    second = _build(fake_cache, tmp_path, "b", seed=2)
    assert _episode_hashes(first) != _episode_hashes(second)


def test_episode_file_holds_only_arrays_in_relative_time(fake_cache, tmp_path):
    """The detector-facing file carries nothing that identifies the star, and time starts at zero."""
    episodes = _build(fake_cache, tmp_path)
    with np.load(episodes.root / "episodes" / "ep_0000.npz") as archive:
        assert set(archive.files) == {"time", "flux", "flux_err"}
        assert archive["time"].min() == 0.0


def test_truth_record_fields(fake_cache, tmp_path):
    """A transit record names the host, stores the SNR and transit count, and the epoch in relative time."""
    truth = _build(fake_cache, tmp_path, n_episodes=5, null_frac=0.0).truth
    assert len(truth) == 5
    for record in truth.values():
        assert record["kind"] == "transit" and record["tic"] in (1000, 1001, 1002)
        assert record["snr"] > 0 and record["n_transits"] >= 0
        assert 0 <= record["transit"]["t0"] < record["transit"]["period"]


def test_null_fraction_one_gives_only_nulls(fake_cache, tmp_path):
    """``null_frac`` of 1.0 injects nothing; a null record has no transit key."""
    truth = _build(fake_cache, tmp_path, n_episodes=10, null_frac=1.0).truth
    assert all(record["kind"] == "null" and "transit" not in record for record in truth.values())


def test_injected_flux_differs_from_cache(fake_cache, tmp_path):
    """A transit episode's flux is not the cached flux; a null episode's flux is exactly the cached flux."""
    cache, _, _ = fake_cache
    episodes = _build(fake_cache, tmp_path, n_episodes=10, null_frac=0.5, depth_range=(0.01, 0.02))
    for episode_id, record in episodes.truth.items():
        _, flux, _ = episodes.load(episode_id)
        cached = cache.load(record["tic"], record["sector"]).flux
        assert np.array_equal(flux, cached) == (record["kind"] == "null")


def test_config_records_seed_git_and_targets_hash(fake_cache, tmp_path):
    """config.json holds what a reader needs to rebuild the set."""
    config = _build(fake_cache, tmp_path, seed=7).config
    assert config["build"]["seed"] == 7 and config["build"]["n_episodes"] == 6
    assert len(config["targets_sha256"]) == 64 and config["git_commit"]


def test_ids_len_and_load(fake_cache, tmp_path):
    """Episode ids are zero-padded and sorted; ``load`` returns three arrays of one length."""
    episodes = _build(fake_cache, tmp_path, n_episodes=4)
    assert episodes.ids == ["ep_0000", "ep_0001", "ep_0002", "ep_0003"] and len(episodes) == 4
    time, flux, flux_err = episodes.load("ep_0002")
    assert time.shape == flux.shape == flux_err.shape and time.size > 1000


def test_verify_passes_on_fresh_set(fake_cache, tmp_path):
    """A set that has just been built verifies cleanly."""
    assert _build(fake_cache, tmp_path).verify() == []


def test_verify_detects_changed_file(fake_cache, tmp_path):
    """A 0.01 percent change to one episode is caught and named."""
    episodes = _build(fake_cache, tmp_path, n_episodes=4)
    time, flux, flux_err = episodes.load("ep_0001")
    np.savez_compressed(
        episodes.root / "episodes" / "ep_0001.npz", time=time, flux=flux * 1.0001, flux_err=flux_err
    )
    assert episodes.verify() == ["hash mismatch: episodes/ep_0001.npz"]


def test_hash_is_the_manifest_digest(fake_cache, tmp_path):
    """The set hash is the SHA-256 of manifest.json, and reopening the directory gives the same hash."""
    episodes = _build(fake_cache, tmp_path)
    import hashlib

    expected = hashlib.sha256((episodes.root / "manifest.json").read_bytes()).hexdigest()
    assert episodes.hash == expected == EpisodeSet(episodes.root).hash


def test_open_requires_manifest(tmp_path):
    """A directory without a manifest is not an episode set."""
    with pytest.raises(FileNotFoundError):
        EpisodeSet(tmp_path)


def test_build_skips_hosts_with_nan_parameters(fake_cache, tmp_path):
    """A host with NaN logg is left out of every episode and listed in config.json."""
    cache, targets, _ = fake_cache
    targets["targets"][0]["logg"] = float("nan")
    episodes = EpisodeSet.build(targets, cache, tmp_path / "a", BuildConfig(n_episodes=6, seed=1))
    assert episodes.config["hosts_skipped_missing_params"] == [1000]
    assert all(record["tic"] != 1000 for record in episodes.truth.values())


def test_build_without_cached_hosts_raises(fake_cache, tmp_path):
    """A targets file whose stars are not in the cache cannot be built, and the error says to fetch."""
    cache, _, _ = fake_cache
    targets = {"targets": [{"tic": 999, "sector": 98, "logg": 4.4, "radius_rsun": 1.0}]}
    with pytest.raises(RuntimeError, match="fetch"):
        EpisodeSet.build(targets, cache, tmp_path / "a", BuildConfig(n_episodes=1, seed=1))


def test_build_real_writes_catalogue_truth_and_the_flux_as_observed(fake_cache, tmp_path):
    """A real host's episode keeps the cached flux unchanged, its truth holds the TOI period with the epoch
    moved into the window, and the null episodes come from the other targets file; the context must be
    masked separately. The catalogue depth is faint, so the ephemeris check keeps the planet on the
    catalogue's word although the cached flux holds no transit.
    """
    cache, targets, _ = fake_cache
    host = dict(targets["targets"][0])
    lc = cache.load(host["tic"], host["sector"])
    host["planet"] = {
        "toi": "100.01",
        "period": 3.0,
        "epoch_bjd": float(lc.time.min()) + BTJD_OFFSET - 2.0 * 3.0 + 1.0,
        "duration_hours": 2.4,
        "depth_ppm": 100.0,
        "disposition": "CP",
        "alerted": "2019-06-01",
    }
    real = {"real": True, "targets": [host], "toi_csv": {"sha256": "abc"}}
    nulls = {"targets": targets["targets"][1:]}
    episodes = EpisodeSet.build_real(real, nulls, cache, tmp_path / "real", seed=1, n_null=2)
    truth = episodes.truth
    assert len(episodes) == 3 and truth["ep_0000"]["kind"] == "transit"
    transit = truth["ep_0000"]["transit"]
    assert transit["period"] == 3.0 and transit["t0"] == pytest.approx(1.0) and transit["source"] == "toi"
    assert transit["duration"] == pytest.approx(0.1) and transit["depth"] == pytest.approx(1e-4)
    assert truth["ep_0000"]["n_transits"] == 9 and truth["ep_0000"]["snr"] > 0
    assert transit["ephemeris"] == "confirmed" and episodes.config["absent_ephemerides"] == []
    _, flux, _ = episodes.load("ep_0000")
    assert np.allclose(flux, lc.flux)
    assert all(truth[f"ep_000{index}"]["kind"] == "null" for index in (1, 2))
    assert all(truth[f"ep_000{index}"]["tic"] != host["tic"] for index in (1, 2))
    assert episodes.config["build"]["real"] is True


def _catalogue_entry(lc_time, period, t0_relative, depth_ppm, duration_hours):
    """A TOI entry whose epoch is two periods before the start of the data plus ``t0_relative``."""
    return {
        "toi": "1.01",
        "period": period,
        "epoch_bjd": float(lc_time.min()) + BTJD_OFFSET - 2 * period + t0_relative,
        "duration_hours": duration_hours,
        "depth_ppm": depth_ppm,
        "disposition": "CP",
        "alerted": "2019-06-01",
    }


def test_catalogue_transit_confirms_an_ephemeris_that_lands_on_the_dip(lc, star):
    """A 1 percent planet at 3 days with epoch 1.3 is injected; the catalogue entry names the same epoch,
    so the check reads confirmed with the fitted epoch within the duration and the truth keeps the epoch.
    """
    time, flux, _ = lc
    truth = make_truth(period=3.0, t0=float(time.min()) + 1.3, depth=0.01, b=0.0, star=star)
    flux = inject(time, flux, truth)
    entry = _catalogue_entry(time, 3.0, 1.3, 10000.0, truth.duration * 24)
    record, n_transits, snr = catalogue_transit(time, flux, entry, float(time.min()))
    assert record["ephemeris"] == "confirmed" and abs(record["epoch_shift_days"]) < truth.duration
    assert record["t0"] == pytest.approx(1.3, abs=1e-6) and record["depth_snr"] > 5
    assert n_transits == 8 and snr > 10


def test_catalogue_transit_moves_a_shifted_epoch_to_the_dip(lc, star):
    """The planet is at epoch 1.3 but the catalogue says 1.8, half a day off, more than the duration: the
    check reads shifted, the truth epoch becomes the fitted one near 1.3 and the catalogue epoch is kept.
    """
    time, flux, _ = lc
    truth = make_truth(period=3.0, t0=float(time.min()) + 1.3, depth=0.01, b=0.0, star=star)
    flux = inject(time, flux, truth)
    entry = _catalogue_entry(time, 3.0, 1.8, 10000.0, truth.duration * 24)
    record, _, _ = catalogue_transit(time, flux, entry, float(time.min()))
    assert record["ephemeris"] == "shifted"
    assert abs(record["t0"] - 1.3) < 0.02 and record["t0_catalogue"] == pytest.approx(1.8, abs=1e-6)


def test_catalogue_transit_calls_a_strong_ephemeris_absent_when_the_data_show_nothing(lc):
    """No transit is injected and the catalogue claims a 1 percent dip, which would be obvious: the check
    reads absent, so the build leaves the host out; a faint catalogue depth is kept on the catalogue's word.
    """
    time, flux, _ = lc
    record, _, _ = catalogue_transit(
        time, flux, _catalogue_entry(time, 3.0, 1.3, 10000.0, 2.4), float(time.min())
    )
    assert record["ephemeris"] == "absent"
    faint, _, _ = catalogue_transit(
        time, flux, _catalogue_entry(time, 3.0, 1.3, 100.0, 2.4), float(time.min())
    )
    assert faint["ephemeris"] == "confirmed"


def test_catalogue_transit_does_not_check_a_planet_with_no_transit_in_the_data(lc):
    """A 100-day planet whose next transit falls after the data cannot be verified: the word is no_transit,
    the epoch is the catalogue's and the check fields are empty, so a fit on noise never moves it.
    """
    time, flux, _ = lc
    record, n_transits, _ = catalogue_transit(
        time, flux, _catalogue_entry(time, 100.0, 40.0, 10000.0, 3.0), float(time.min())
    )
    assert record["ephemeris"] == "no_transit" and n_transits == 0
    assert record["t0"] == pytest.approx(40.0, abs=1e-6) and record["depth_snr"] is None


def test_config_records_the_light_curve_product(fake_cache, tmp_path):
    """A set built from 2-minute light curves and one built from FFI light curves must say which they are,
    because the cadence and the noise differ and the two sets are not interchangeable.
    """
    config = _build(fake_cache, tmp_path).config
    assert config["light_curve_product"]["name"] == "spoc"
    assert config["light_curve_product"]["flux_column"] == "pdcsap_flux"


def _real_and_nulls(fake_cache):
    """The first synthetic host with a faint TOI entry as the real target; the other two as null targets."""
    cache, targets, _ = fake_cache
    host = dict(targets["targets"][0])
    start = float(cache.load(host["tic"], host["sector"]).time.min())
    host["planet"] = {
        "toi": "100.01",
        "period": 3.0,
        "epoch_bjd": start + BTJD_OFFSET - 5.0,
        "duration_hours": 2.4,
        "depth_ppm": 100.0,
        "disposition": "CP",
        "alerted": "2019-06-01",
    }
    return {"real": True, "targets": [host, dict(host)]}, {"targets": targets["targets"][1:]}


def test_build_real_draws_each_null_star_once(fake_cache, tmp_path):
    """Null episodes on distinct stars, so a false-alarm rate does not count one star several times, and a
    host listed twice gives one episode.
    """
    real, nulls = _real_and_nulls(fake_cache)
    episodes = EpisodeSet.build_real(real, nulls, fake_cache[0], tmp_path / "real", seed=1, n_null=2)
    null_tics = [record["tic"] for record in episodes.truth.values() if record["kind"] == "null"]
    assert len(episodes) == 3 and sorted(null_tics) == [1001, 1002]
    assert (
        episodes.config["build"]["n_null_stars"] == 2 and episodes.config["build"]["null_draw"] == "distinct"
    )


def test_build_real_refuses_more_distinct_nulls_than_stars(fake_cache, tmp_path):
    """Asking for three distinct null stars out of two must fail, not repeat a star in silence."""
    real, nulls = _real_and_nulls(fake_cache)
    with pytest.raises(ValueError):
        EpisodeSet.build_real(real, nulls, fake_cache[0], tmp_path / "real", seed=1, n_null=3)


class TrainingSetStub:
    """The three attributes of an episode set that the exclusion reads: truth, root and hash."""

    truth = {"ep_0000": {"tic": 1001}}
    root = Path("train")
    hash = "f" * 64


def test_build_real_leaves_out_the_stars_of_an_excluded_set(fake_cache, tmp_path):
    """A held-out set must share no star with the training set; the excluded star never appears and the
    config names the excluded set by its hash.
    """
    real, nulls = _real_and_nulls(fake_cache)
    episodes = EpisodeSet.build_real(
        real,
        nulls,
        fake_cache[0],
        tmp_path / "real",
        seed=1,
        n_null=1,
        exclude_sets=[TrainingSetStub()],
    )
    assert {record["tic"] for record in episodes.truth.values()} == {1000, 1002}
    assert episodes.config["excluded_sets"][0]["hash"] == "f" * 64
