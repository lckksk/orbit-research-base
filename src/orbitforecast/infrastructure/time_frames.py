"""Offline Astropy boundary with explicit Earth-orientation quality policy.

The context temporarily changes Astropy/ERFA globals and restores them. Calls
through this module are serialized; do not interleave other threads changing
Astropy global tables. No astronomical transformation is reimplemented here.
"""
from contextlib import contextmanager
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from threading import RLock

import erfa
import numpy as np
from astropy import units as u
from astropy.coordinates import CartesianDifferential, CartesianRepresentation, GCRS, ITRS, TEME
from astropy.coordinates.builtin_frames import intermediate_rotation_transforms as _rotation_transforms
from astropy.time import Time, TimeDelta
from astropy.utils import iers
from astropy_iers_data import IERS_A_FILE, IERS_LEAP_SECOND_FILE

from orbitforecast.infrastructure.numeric_validation import reject_boolean_input

_LOCK = RLock()
SCALES = {"utc", "tai", "tt", "ut1", "tdb"}


def check_status(status, *, quantity: str, allow_prediction: bool) -> None:
    """Validate official statuses separately for UT1 and polar motion."""
    values = np.asarray(status)
    allowed = [iers.FROM_IERS_B, iers.FROM_IERS_A]
    if allow_prediction:
        allowed.append(iers.FROM_IERS_A_PREDICTION)
    if not np.isin(values, allowed).all():
        raise ValueError(f"{quantity}: rejected IERS status {values.tolist()} (prediction={allow_prediction})")


class TimeFrames:
    def __init__(self, *, iers_path=IERS_A_FILE, leap_path=IERS_LEAP_SECOND_FILE,
                 allow_prediction=False):
        if not isinstance(allow_prediction, bool):
            raise ValueError("allow_prediction requires an explicit boolean")
        self.iers_path, self.leap_path = Path(iers_path), Path(leap_path)
        self.table = iers.IERS_A.open(str(self.iers_path))
        self.leaps = iers.LeapSeconds.open(str(self.leap_path))
        self.allow_prediction = allow_prediction
        self.manifest = {
            "iers": {"name": self.iers_path.name, "sha256": sha256(self.iers_path.read_bytes()).hexdigest()},
            "leap_seconds": {"name": self.leap_path.name, "sha256": sha256(self.leap_path.read_bytes()).hexdigest()},
            "versions": {p: version(p) for p in ("astropy", "astropy-iers-data", "numpy", "pyerfa")},
            "allow_prediction": self.allow_prediction,
        }

    @contextmanager
    def context(self):
        with _LOCK:
            old_leaps = iers.LeapSeconds.from_erfa()
            try:
                with iers.conf.set_temp("auto_download", False), iers.conf.set_temp("auto_max_age", None), \
                     iers.earth_orientation_table.set(self.table):
                    # Complete Astropy's one-time lazy leap initialization
                    # offline BEFORE installing our pinned table. Otherwise
                    # that initialization could supersede it from a cache.
                    _ = Time("2000-01-01", format="iso", scale="utc").tai
                    # Reset to the locked ERFA baseline (including pre-1972
                    # drift entries), then apply the fixed local leap snapshot.
                    self.leaps.update_erfa_leap_seconds(initialize_erfa=True)
                    yield
            finally:
                erfa.leap_seconds.set(old_leaps)

    @staticmethod
    def _validate_time(t):
        if not isinstance(t, Time) or t.scale not in SCALES or t.ndim > 1 or t.size == 0:
            raise ValueError("time must be scalar or 1-D Astropy Time in UTC/TAI/TT/UT1/TDB")
        if not np.isfinite(t.jd1).all() or not np.isfinite(t.jd2).all():
            raise ValueError("time must be finite")

    def time(self, value, *, format: str, scale: str) -> Time:
        if scale not in SCALES:
            raise ValueError(f"unsupported time scale: {scale}")
        with self.context():
            t = Time(value, format=format, scale=scale)
            self._validate_time(t)
            if scale == "ut1":
                self._check_eop(t)
            return t

    def _check_eop(self, t):
        self._validate_time(t)
        t = self._fresh_time(t)
        mjd = t.utc.mjd
        # Range protection is independent of the status protection below.
        lo, hi = u.Quantity(self.table["MJD"]).to_value(u.day)[[0, -1]]
        for quantity in ("UT1-UTC", "polar_motion"):
            if np.any(mjd < lo) or np.any(mjd > hi):
                raise ValueError(f"{quantity}: MJD outside fixed IERS range [{lo}, {hi}]")
        _, ut_status = t.get_delta_ut1_utc(iers_table=self.table, return_status=True)
        _, _, pm_status = self.table.pm_xy(t.utc, return_status=True)
        check_status(ut_status, quantity="UT1-UTC", allow_prediction=self.allow_prediction)
        check_status(pm_status, quantity="polar_motion", allow_prediction=self.allow_prediction)
        return {"ut1_status": np.asarray(ut_status).tolist(), "polar_motion_status": np.asarray(pm_status).tolist()}

    def check_eop(self, t):
        with self.context():
            return self._check_eop(t)

    @staticmethod
    def _fresh_time(t):
        # Reconstruct the same instant representation, excluding caller caches
        # (notably delta_ut1_utc and previously computed scale conversions).
        return Time(np.array(t.jd1, copy=True), np.array(t.jd2, copy=True), format="jd", scale=t.scale)

    def convert(self, t: Time, *, scale: str) -> Time:
        self._validate_time(t)
        if scale not in SCALES:
            raise ValueError(f"unsupported time scale: {scale}")
        with self.context():
            t = self._fresh_time(t)
            if "ut1" in (t.scale, scale):
                self._check_eop(t)
            return getattr(t, scale).copy()

    def elapsed_seconds(self, later: Time, earlier: Time):
        self._validate_time(later)
        self._validate_time(earlier)
        with self.context():
            later, earlier = self._fresh_time(later), self._fresh_time(earlier)
            for t in (later, earlier):
                if t.scale == "ut1":
                    self._check_eop(t)
            return (later.tai - earlier.tai).to_value(u.s)

    def utc_after_tai_seconds(self, epoch_utc: Time, elapsed_seconds: float) -> Time:
        """Map a scalar UTC epoch and an SI/TAI offset back to UTC.

        This deliberately does not add a UTC duration: an elapsed integration
        second is a TAI/SI second, including across a leap second.
        """
        self._validate_time(epoch_utc)
        if not epoch_utc.isscalar or epoch_utc.scale != "utc":
            raise ValueError("epoch_utc must be a scalar UTC Time")
        reject_boolean_input(elapsed_seconds, "elapsed_seconds")
        if hasattr(elapsed_seconds, "unit"):
            raise ValueError("elapsed_seconds must be a unitless SI scalar")
        seconds = float(elapsed_seconds)
        if not np.isfinite(seconds):
            raise ValueError("elapsed_seconds must be finite")
        with self.context():
            result = (self._fresh_time(epoch_utc).tai + TimeDelta(seconds, format="sec", scale="tai")).utc
            self._check_eop(result)
            return result.copy()

    def itrs_to_gcrs_rotation(self, epoch_utc: Time) -> np.ndarray:
        """Return the active ITRS-to-GCRS position rotation at a UTC instant."""
        self._validate_time(epoch_utc)
        if not epoch_utc.isscalar or epoch_utc.scale != "utc":
            raise ValueError("epoch_utc must be a scalar UTC Time")
        # Use Astropy's own GCRS/CIRS and CIRS/ITRS matrix constructors rather
        # than reimplementing any Earth-orientation astronomy.  This is the
        # position block of Astropy's native GCRS<->ITRS transformation; the
        # public ``transform`` method remains the kinematic PV boundary.
        with self.context():
            epoch = self._fresh_time(epoch_utc)
            self._check_eop(epoch)
            gcrs_to_itrs = (
                _rotation_transforms.cirs_to_itrs_mat(epoch)
                @ _rotation_transforms.gcrs_to_cirs_mat(epoch)
            )
        matrix = np.asarray(gcrs_to_itrs, dtype=np.float64).T
        if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
            raise RuntimeError("Astropy returned an invalid ITRS-to-GCRS rotation")
        return matrix

    def transform(self, position, velocity, epoch: Time, *, source: str, target: str):
        """Return (position[m], velocity[m/s]) with shape (...,3).

        Supported: (3,) plus scalar epoch, or (N,3) plus (N,) epochs.
        """
        classes = {"GCRS": GCRS, "TEME": TEME, "ITRS": ITRS}
        if source not in classes or target not in classes:
            raise ValueError("only GCRS, TEME, and ITRS are supported")
        self._validate_time(epoch)
        # The new inertial boundary is intentionally UTC-only, matching the
        # Orekit GCRF comparison and making its EOP quality policy explicit.
        # Keep the pre-existing TEME/ITRS interface's broader time support.
        if "GCRS" in (source, target) and epoch.scale != "utc":
            raise ValueError("GCRS transformations require UTC epochs")
        if not isinstance(position, u.Quantity) or not isinstance(velocity, u.Quantity):
            raise ValueError("position and velocity require explicit units")
        r, v = position.to(u.m), velocity.to(u.m / u.s)
        expected = (3,) if epoch.isscalar else (epoch.size, 3)
        if r.shape != expected or v.shape != expected:
            raise ValueError(f"position/velocity shape must be {expected} for epoch shape {epoch.shape}")
        if not np.isfinite(r.value).all() or not np.isfinite(v.value).all():
            raise ValueError("position/velocity must be finite")
        with self.context():
            epoch = self._fresh_time(epoch)
            self._check_eop(epoch)
            representation = CartesianRepresentation(r, xyz_axis=-1,
                differentials=CartesianDifferential(v, xyz_axis=-1))
            result = classes[source](representation, obstime=epoch).transform_to(classes[target](obstime=epoch))
            return (result.cartesian.xyz.to(u.m).T,
                    result.cartesian.differentials["s"].d_xyz.to(u.m/u.s).T)
