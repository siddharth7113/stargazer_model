"""Unit tests for stargazer.data: the products, the cache layout and loading. A download runs against a
stand-in for lightkurve, because the real one needs MAST.
"""

import json
import sys
import types

import numpy as np
import pytest

from stargazer.data import LightCurve, LightCurveCache


def test_path_layout(tmp_path):
    """The file name encodes the TIC id and the zero-padded sector."""
    assert LightCurveCache(tmp_path).path(123, 7).name == "tic123_s0007.npz"


def test_has_is_false_before_fetch(tmp_path):
    """An empty cache has nothing."""
    assert not LightCurveCache(tmp_path).has(1, 1)


def test_load_returns_arrays_and_meta(tmp_path):
    """A cached file loads into a LightCurve with its metadata and a span in days."""
    cache = LightCurveCache(tmp_path)
    np.savez_compressed(
        cache.path(1, 1),
        time=np.array([1.0, 2.0]),
        flux=np.array([1.0, 1.0]),
        flux_err=np.array([0.1, 0.1]),
        meta=json.dumps({"tic": 1, "teff": 5000.0}),
    )
    lc = cache.load(1, 1)
    assert isinstance(lc, LightCurve) and lc.meta["teff"] == 5000.0 and lc.span == 1.0


def test_load_missing_raises(tmp_path):
    """Loading a target that was never fetched is an error, not an empty light curve."""
    with pytest.raises(FileNotFoundError):
        LightCurveCache(tmp_path).load(5, 5)


def test_fetch_returns_cached_path_without_download(tmp_path, monkeypatch):
    """If the file exists, ``fetch`` must not import lightkurve; any download attempt here fails loudly."""
    cache = LightCurveCache(tmp_path)
    cache.path(1, 1).write_bytes(b"x")
    monkeypatch.setitem(sys.modules, "lightkurve", None)
    assert cache.fetch(1, 1) == cache.path(1, 1)


def test_ffi_product_has_its_own_cache_file(tmp_path):
    """The QLP light curve of a star must never overwrite or be read as its 2-minute light curve."""
    assert LightCurveCache(tmp_path, "qlp").path(123, 98) != LightCurveCache(tmp_path).path(123, 98)


def test_unknown_product_is_refused(tmp_path):
    """A misspelt product name fails at once instead of falling back to the 2-minute product."""
    with pytest.raises(KeyError):
        LightCurveCache(tmp_path, "qpl")


class SearchResult(list):
    """A list of products with the ``exptime`` column of a lightkurve search result."""

    def __init__(self, product, exptime_s):
        super().__init__([product])
        self.exptime = [types.SimpleNamespace(value=exptime_s)]


class FakeLightkurve(types.ModuleType):
    """A stand-in for :mod:`lightkurve` that records the search and the download options and returns a
    two-point light curve at 200-second cadence.
    """

    def __init__(self):
        super().__init__("lightkurve")
        self.searches = []
        self.downloads = []

    def search_lightcurve(self, target, **search):
        self.searches.append(search)
        return SearchResult(types.SimpleNamespace(download=self.download), 200.0)

    def download(self, **options):
        self.downloads.append(options)
        curve = types.SimpleNamespace(
            time=types.SimpleNamespace(value=np.array([1.0, 2.0])),
            flux=types.SimpleNamespace(value=np.array([1.0, 1.0])),
            flux_err=types.SimpleNamespace(value=np.array([0.1, 0.1])),
            meta={"TEFF": 3500.0},
        )
        curve.remove_nans = lambda: curve
        curve.normalize = lambda: curve
        return curve


def test_qlp_fetch_reads_the_systematics_removed_flux_of_clean_cadences(tmp_path, monkeypatch):
    """The FFI product must search QLP at any cadence, read ``sys_rm_flux`` with every flagged cadence
    dropped, and record the product and the cadence it found, so a set built from it is traceable.
    """
    fake = FakeLightkurve()
    monkeypatch.setitem(sys.modules, "lightkurve", fake)
    cache = LightCurveCache(tmp_path, "qlp")
    with np.load(cache.fetch(123, 98)) as archive:
        meta = json.loads(str(archive["meta"]))
    assert fake.searches == [{"sector": 98, "author": "QLP"}]
    assert fake.downloads == [{"flux_column": "sys_rm_flux", "quality_bitmask": 2**31 - 1}]
    assert meta["product"] == "qlp" and meta["exptime_s"] == 200.0 and meta["teff"] == 3500.0
