"""Offline DE440 geometric Earth-centred Sun/Moon states via CSPICE and jplephem."""

from __future__ import annotations

from contextlib import AbstractContextManager
from hashlib import sha256
from pathlib import Path
from threading import RLock

import numpy as np
from astropy.time import Time, TimeDelta
from jplephem.spk import SPK
from tudatpy.interface import spice

from orbitforecast.infrastructure.numeric_validation import reject_boolean_input
from orbitforecast.infrastructure.time_frames import TimeFrames


J2000_JD = 2451545.0
SECONDS_PER_DAY = 86400.0
DE440_SHA256 = "a4ce9bf9b3282becc9f4b2ac3cebe03a2ae7599981aabd7265fd8482fff7c4b5"
GM_DE431_SHA256 = "15756c162151853f329d473fa00c38d35e62d83c3e25ddceece6516bbd98738b"
SUN_MU_M3_S2 = 1.3271244004193938e20
MOON_MU_M3_S2 = 4.9028000661637961e12

_SPICE_LOCK = RLock()
_TARGETS = {"sun", "moon"}


def _sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_path(path: str | Path, *, name: str, expected_sha256: str | None = None) -> Path:
    candidate = Path(path)
    if not candidate.is_file():
        raise FileNotFoundError(f"{name} is missing: {candidate}")
    if expected_sha256 is not None and _sha256(candidate) != expected_sha256:
        raise ValueError(f"{name} SHA-256 does not match the frozen input")
    return candidate


def _validate_utc(epoch_utc: Time) -> Time:
    if not isinstance(epoch_utc, Time) or not epoch_utc.isscalar or epoch_utc.scale != "utc":
        raise ValueError("epoch_utc must be a scalar UTC Astropy Time")
    if epoch_utc.location is not None:
        raise ValueError("epoch_utc must be geocentre/default-location free")
    if not np.isfinite(epoch_utc.jd1) or not np.isfinite(epoch_utc.jd2):
        raise ValueError("epoch_utc must be finite")
    return Time(float(epoch_utc.jd1), float(epoch_utc.jd2), format="jd", scale="utc")


def tdb_seconds_from_time(epoch_utc: Time, *, frames: TimeFrames) -> float:
    """Convert a scalar UTC instant to J2000 TDB seconds using a double JD."""
    epoch = _validate_utc(epoch_utc)
    with frames.context():
        tdb = Time(float(epoch.jd1), float(epoch.jd2), format="jd", scale="utc").tdb
    seconds = ((float(tdb.jd1) - J2000_JD) + float(tdb.jd2)) * SECONDS_PER_DAY
    if not np.isfinite(seconds):
        raise RuntimeError("Astropy returned a non-finite TDB epoch")
    return float(seconds)


class SolarSystemEphemeris(AbstractContextManager):
    """A clean-pool, offline DE440 CSPICE context with a jplephem reference.

    The public states are geometric ICRF-axis, Earth(399)-centred SI vectors.
    This object refuses a pre-populated CSPICE pool so its own ``close`` can
    release exactly the kernels it loaded without clearing another caller's
    resources.  Use one instance at a time per Python process.
    """

    def __init__(
        self,
        de440_path: str | Path,
        lsk_path: str | Path,
        gm_path: str | Path,
        *,
        de440_sha256: str = DE440_SHA256,
        gm_sha256: str = GM_DE431_SHA256,
        lsk_sha256: str | None = "678e32bdb5a744117a467cd9601cd6b373f0e9bc9bbde1371d5eee39600a039b",
        frames: TimeFrames | None = None,
    ) -> None:
        if de440_sha256 != DE440_SHA256 or gm_sha256 != GM_DE431_SHA256:
            raise ValueError("DE440/GM hash parameters cannot override the frozen model")
        frozen_lsk = "678e32bdb5a744117a467cd9601cd6b373f0e9bc9bbde1371d5eee39600a039b"
        if lsk_sha256 is None:
            lsk_sha256 = frozen_lsk
        if lsk_sha256 != frozen_lsk:
            raise ValueError("LSK hash parameter cannot override the frozen model")
        self.de440_path = _validate_path(de440_path, name="DE440", expected_sha256=DE440_SHA256)
        self.lsk_path = _validate_path(lsk_path, name="LSK", expected_sha256=frozen_lsk)
        self.gm_path = _validate_path(gm_path, name="GM", expected_sha256=GM_DE431_SHA256)
        self.frames = frames or TimeFrames()
        self._entered = False
        self._lsk_sha256 = _sha256(self.lsk_path)
        with SPK.open(str(self.de440_path)) as kernel:
            segments = [{"center": segment.center, "target": segment.target, "type": segment.data_type, "start_jd": float(segment.start_jd), "end_jd": float(segment.end_jd)} for segment in kernel.segments]
        self.manifest = {
            "de440": {"name": self.de440_path.name, "sha256": _sha256(self.de440_path), "bytes": self.de440_path.stat().st_size},
            "lsk": {"name": self.lsk_path.name, "sha256": self._lsk_sha256, "bytes": self.lsk_path.stat().st_size},
            "gm": {"name": self.gm_path.name, "sha256": _sha256(self.gm_path), "bytes": self.gm_path.stat().st_size},
            "kernel_loading": "exclusive empty CSPICE pool; explicitly load LSK, GM text kernel, then DE440; close clears only this owned pool",
            "frame": "SPICE J2000 label / DE440 ICRF axes; no EME2000 bias or apparent correction",
            "state": "geometric Earth(399)-centred ICRF-axis PV, SI, NONE aberration",
            "segment_chains": {"earth": "0->3 + 3->399", "moon": "3->301 - 3->399", "sun": "0->10 - (0->3 + 3->399)"},
            "spk_segments": segments,
            "spk_valid_jd": {"start": min(item["start_jd"] for item in segments), "end": max(item["end_jd"] for item in segments)},
        }

    def __enter__(self):
        with _SPICE_LOCK:
            if spice.get_total_count_of_kernels_loaded() != 0:
                raise RuntimeError("CSPICE pool must be empty; refusing unknown kernel pollution")
            try:
                for path in (self.lsk_path, self.gm_path, self.de440_path):
                    spice.load_kernel(str(path))
                if spice.get_total_count_of_kernels_loaded() != 3:
                    raise RuntimeError("CSPICE did not load exactly the frozen three-kernel set")
            except Exception:
                spice.clear_kernels()
                raise
            self._entered = True
        return self

    def close(self) -> None:
        with _SPICE_LOCK:
            if self._entered:
                if spice.get_total_count_of_kernels_loaded() != 3:
                    raise RuntimeError("CSPICE pool changed while owned; refusing to clear unknown kernels")
                spice.clear_kernels()
                self._entered = False

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
        return False

    def _require_entered(self) -> None:
        if not self._entered:
            raise RuntimeError("SolarSystemEphemeris must be used as a context manager")

    @staticmethod
    def _spice_state(target: str, observer: str, tdb_seconds: float) -> np.ndarray:
        state = np.asarray(
            spice.get_body_cartesian_state_at_epoch(target, observer, "J2000", "NONE", tdb_seconds),
            dtype=np.float64,
        )
        if state.shape != (6,) or not np.isfinite(state).all():
            raise RuntimeError("CSPICE returned an invalid geometric state")
        return state

    def _earth_barycentric_spice(self, tdb_seconds: float) -> np.ndarray:
        return self._spice_state("3", "0", tdb_seconds) + self._spice_state("399", "3", tdb_seconds)

    def state(self, target: str, epoch_utc: Time) -> np.ndarray:
        """Return Sun or Moon geometric Earth-centred ICRF-axis PV in SI."""
        self._require_entered()
        if target not in _TARGETS:
            raise ValueError("target must be exactly 'sun' or 'moon'")
        tdb_seconds = tdb_seconds_from_time(epoch_utc, frames=self.frames)
        earth = self._earth_barycentric_spice(tdb_seconds)
        if target == "moon":
            # DE440 is Earth-Moon barycentre -> Moon and EMB -> Earth.
            result = self._spice_state("301", "3", tdb_seconds) - self._spice_state("399", "3", tdb_seconds)
        else:
            result = self._spice_state("10", "0", tdb_seconds) - earth
        if result.shape != (6,) or result.dtype != np.float64 or not np.isfinite(result).all():
            raise RuntimeError("invalid Earth-centred geometric state")
        return result.copy()

    def state_at_elapsed(self, target: str, epoch_utc: Time, elapsed_seconds: float) -> np.ndarray:
        """Map an SI/TAI elapsed offset through UTC before computing TDB PV."""
        reject_boolean_input(elapsed_seconds, "elapsed_seconds")
        if isinstance(elapsed_seconds, np.ndarray) or not np.isscalar(elapsed_seconds):
            raise ValueError("elapsed_seconds must be a scalar")
        if hasattr(elapsed_seconds, "unit") or not np.isfinite(float(elapsed_seconds)):
            raise ValueError("elapsed_seconds must be a finite unitless SI scalar")
        return self.state(target, self.frames.utc_after_tai_seconds(_validate_utc(epoch_utc), float(elapsed_seconds)))

    def spice_tdb_seconds(self, epoch_utc: Time) -> float:
        """LSK-driven CSPICE UTC parse, retained for independent time checks."""
        self._require_entered()
        epoch = _validate_utc(epoch_utc)
        # ``Time.isot`` follows the mutable display precision (milliseconds by
        # default).  CSPICE must instead receive a fixed high-precision UTC
        # representation, otherwise fractional-second regression epochs are
        # silently rounded before the independent LSK conversion.
        formatted = epoch.copy()
        formatted.precision = 9
        value = spice.convert_date_string_to_ephemeris_time(formatted.isot.replace("T", " ") + " UTC")
        if not np.isfinite(value):
            raise RuntimeError("CSPICE returned a non-finite TDB epoch")
        return float(value)

    def reference_state(self, target: str, epoch_utc: Time) -> np.ndarray:
        """Independently evaluate the frozen SPK Type-2 Chebyshev segments.

        jplephem reports km and km/day; this boundary converts them to SI.
        """
        if target not in _TARGETS:
            raise ValueError("target must be exactly 'sun' or 'moon'")
        epoch = _validate_utc(epoch_utc)
        with self.frames.context():
            tdb = Time(float(epoch.jd1), float(epoch.jd2), format="jd", scale="utc").tdb
        with SPK.open(str(self.de440_path)) as kernel:
            def segment(center: int, body: int) -> np.ndarray:
                position_km, velocity_km_day = kernel[center, body].compute_and_differentiate(tdb.jd1, tdb.jd2)
                return np.r_[np.asarray(position_km, dtype=np.float64) * 1000.0, np.asarray(velocity_km_day, dtype=np.float64) * 1000.0 / SECONDS_PER_DAY]

            earth = segment(0, 3) + segment(3, 399)
            result = segment(3, 301) - segment(3, 399) if target == "moon" else segment(0, 10) - earth
        if result.shape != (6,) or not np.isfinite(result).all():
            raise RuntimeError("jplephem returned an invalid geometric state")
        return np.asarray(result, dtype=np.float64)
