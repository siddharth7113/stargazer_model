"""Download and cache TESS light curves as ``.npz`` files.

A light curve product is one pipeline's light curves of one kind. The default product
is the 2-minute light curves of the Science Processing Operations Center (SPOC)
pipeline [1]_, which exist only for the stars that were chosen as 2-minute targets.
The Full Frame Images (FFI) record every star in the field of view, and the
Quick-Look Pipeline (QLP) [2]_ [3]_ [4]_ makes light curves from them for all stars of TESS
magnitude 13.5 or brighter, at 200-second cadence from sector 56 on. Most stars that
no pipeline has vetted closely are in the FFI only.

Each cached file holds ``time`` in BTJD days, ``flux`` normalised to a median of one,
``flux_err``, and a JSON ``meta`` string. The ``meta`` string holds the TIC ID, the
sector, the product, the cadence and the stellar parameters from the FITS header.

References
----------
.. [1] Jenkins, J. M., et al. (2016). The TESS science processing operations center.
   Proc. SPIE 9913, 99133E. doi:10.1117/12.2233418
.. [2] Huang, C. X., et al. (2020). Photometry of 10 million stars from the first two
   years of TESS Full Frame Images: Part I. RNAAS 4, 204.
   doi:10.3847/2515-5172/abca2e
.. [3] Kunimoto, M., Tey, E., Fong, W., Hesse, K., & Shporer, A. (2022). QLP data
   release notes 002: improved detrending algorithm. RNAAS 6(11), 235.
   arXiv:2211.04387 (the detrending of ``det_flux`` from sector 56 on)
.. [4] QLP data release notes 004: TESS-Gaia Light Curve photometry implementation
   (2026). arXiv:2603.22236 (the photometry of sector 94 on, and quality bit 30)
"""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

META_KEYS = {
    "RADIUS": "radius_rsun",
    "TEFF": "teff",
    "LOGG": "logg",
    "TESSMAG": "tmag",
    "RA_OBJ": "ra",
    "DEC_OBJ": "dec",
}


@dataclass
class LightCurve:
    """One star's brightness over time, with the stellar parameters.

    A light curve is a time series of the brightness of one star. TESS measures a
    2-minute target every two minutes, and every star in the field every 200 seconds
    in the Full Frame Images, for about 27 days, one sector. The benchmark injects
    synthetic transits into light curves of stars with no known planet. The stellar
    radius and surface gravity in ``meta`` set the transit geometry.

    Parameters
    ----------
    time, flux, flux_err : ndarray
        Arrays of equal length. ``flux`` is normalised to a median of one.
    meta : dict
        TIC, sector, and stellar parameters when available.
    """

    time: np.ndarray
    flux: np.ndarray
    flux_err: np.ndarray
    meta: dict

    @property
    def span(self) -> float:
        """Total baseline in days."""
        return float(self.time.max() - self.time.min())


@dataclass(frozen=True)
class LightCurveProduct:
    """One pipeline's light curves of one kind, and how to read them.

    Parameters
    ----------
    name : str
        Short name, used in the cache file name and on the command line.
    author : str
        The pipeline's name in the MAST archive, for example ``SPOC`` or ``QLP``.
    flux_column : str
        The column read as the flux.
    quality_bitmask : str or int
        The cadences to drop, in the form :mod:`lightkurve` takes: a named mask or
        an integer whose set bits drop a cadence.
    exptime_s : float or None
        The cadence to search for. None takes the cadence of the sector's product.
    file_suffix : str
        Added to the cache file name, so two products of one star never share a file.

    Notes
    -----
    QLP sets a quality bit on about half the cadences of a recent sector, mostly the
    scattered-light flags (bit 30 from sector 94 and bit 12) and its own low-precision
    flag (bit 31). On TIC 4070275 in sector 98 the flagged cadences have 3.4 times the
    robust scatter of the clean ones. The QLP product keeps only cadences with
    QUALITY 0, the integer mask ``2**31 - 1``, and reads ``det_flux``, QLP's flux
    detrended with splines and the spacecraft quaternions [3]_, from sector 56 on.

    The choice was measured on 2026-12-06 with the scripted detector on the stars
    of s98_real_spoc_v3 (``results/ffi_check/qlp_variants.py``). The SPOC 2-minute
    light curves of the same stars give 74.3 percent completeness at 2.3 percent
    false alarms. QLP ``sys_rm_flux`` (systematics removed, stellar variability
    kept, the counterpart of PDCSAP) gives 47.2 percent: its red noise makes
    ``secondary_eclipse`` read dips at other phases on real planets. ``det_flux``
    gives 61.8 percent at 4.5 percent, and its detrending removes three shallow
    planets (TOI-480.01 at 334 ppm among them). The lightkurve default mask keeps
    the scattered-light cadences and gives 25 percent or less.
    """

    name: str
    author: str
    flux_column: str
    quality_bitmask: str | int
    exptime_s: float | None
    file_suffix: str

    @property
    def record(self) -> dict:
        """The fields as a dictionary, for the configuration of an episode set."""
        return {
            "name": self.name,
            "author": self.author,
            "flux_column": self.flux_column,
            "quality_bitmask": self.quality_bitmask,
            "exptime_s": self.exptime_s,
        }


PRODUCTS: dict[str, LightCurveProduct] = {
    product.name: product
    for product in (
        LightCurveProduct("spoc", "SPOC", "pdcsap_flux", "default", 120.0, ""),
        LightCurveProduct("qlp", "QLP", "det_flux", 2**31 - 1, None, "_qlp_det"),
    )
}
"""The light curve products by name. ``spoc`` is the 2-minute product of every set
built before 2026-12-06; ``qlp`` is the FFI product."""


class LightCurveCache:
    """Download TESS light curves once and read them from disk after that.

    The cache is a directory of ``.npz`` files. The key of a file is the TESS Input
    Catalog (TIC) identifier of the star, the sector number and the product.
    ``fetch`` downloads a light curve from the Mikulski Archive for Space Telescopes
    (MAST) if the file does not exist. ``load`` reads a cached file. A manifest of
    file hashes makes the cache verifiable.

    Parameters
    ----------
    root : Path
        Directory holding ``ticNNN_sSSSS.npz`` files, with the product's suffix for a
        product other than ``spoc``.
    product : str
        A key of :data:`PRODUCTS`.

    Raises
    ------
    KeyError
        If ``product`` is not a key of :data:`PRODUCTS`.
    """

    def __init__(self, root: Path, product: str = "spoc"):
        self.root = Path(root)
        if product not in PRODUCTS:
            raise KeyError(f"unknown light curve product {product!r}; known: {sorted(PRODUCTS)}")
        self.product = PRODUCTS[product]

    def path(self, tic: int, sector: int) -> Path:
        """Return the cache file path for a target. The file does not have to exist."""
        return self.root / f"tic{tic}_s{sector:04d}{self.product.file_suffix}.npz"

    def has(self, tic: int, sector: int) -> bool:
        """Return True if the target is cached."""
        return self.path(tic, sector).exists()

    def load(self, tic: int, sector: int) -> LightCurve:
        """Load a cached light curve.

        Raises
        ------
        FileNotFoundError
            If the target has not been fetched.
        """
        with np.load(self.path(tic, sector)) as archive:
            meta = json.loads(str(archive["meta"])) if "meta" in archive else {}
            return LightCurve(archive["time"], archive["flux"], archive["flux_err"], meta)

    def fetch(self, tic: int, sector: int, overwrite: bool = False) -> Path:
        """Download one light curve of the cache's product from MAST and cache it.

        Parameters
        ----------
        tic, sector : int
            Target and TESS sector.
        overwrite : bool
            Download again if the file exists.

        Returns
        -------
        Path
            The cache file.

        Raises
        ------
        FileNotFoundError
            If MAST has no light curve of the product for the target in the sector.
        """
        out = self.path(tic, sector)
        if out.exists() and not overwrite:
            return out
        product = self.product
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            import lightkurve as lk

            search = {"sector": sector, "author": product.author}
            if product.exptime_s is not None:
                search["exptime"] = product.exptime_s
            found = lk.search_lightcurve(f"TIC {tic}", **search)
            if len(found) == 0:
                raise FileNotFoundError(f"no {product.author} light curve for TIC {tic} sector {sector}")
            exptime_s = float(found.exptime[0].value)
            lc = found[0].download(flux_column=product.flux_column, quality_bitmask=product.quality_bitmask)
        lc = lc.remove_nans().normalize()
        meta = {
            "tic": int(tic),
            "sector": int(sector),
            "author": product.author,
            "product": product.name,
            "flux_column": product.flux_column,
            "quality_bitmask": product.quality_bitmask,
            "exptime_s": exptime_s,
        }
        for header_key, name in META_KEYS.items():
            value = lc.meta.get(header_key)
            meta[name] = None if value is None else float(value)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out,
            time=np.asarray(lc.time.value, dtype=np.float64),
            flux=np.asarray(lc.flux.value, dtype=np.float64),
            flux_err=np.asarray(lc.flux_err.value, dtype=np.float64),
            meta=json.dumps(meta),
        )
        return out
