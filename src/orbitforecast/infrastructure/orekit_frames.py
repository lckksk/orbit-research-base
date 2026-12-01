"""Offline Orekit boundary for independent TEME/ITRS and time checks.

Orekit reads the exact ``finals2000A.all`` used by :mod:`astropy_iers_data`.
The Astropy leap-second table has the same records as Orekit's IERS loader but
uses a different text layout, so this module performs a field-only mapping to
``UTC-TAI.history``.  Orekit remains responsible for all time-scale and frame
computations.

The JVM is process-global and cannot be restarted.  It is initialized from the
project environment's ``jdk4py`` runtime and is never shut down here.
"""

from __future__ import annotations

from hashlib import sha256
from importlib.metadata import version
import os
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
from threading import RLock
from typing import Any

import jpype
import numpy as np
from astropy import units as u
from astropy.time import Time
from astropy_iers_data import IERS_A_FILE, IERS_LEAP_SECOND_FILE
import jdk4py
import orekit_jpype

from orbitforecast.infrastructure.time_frames import TimeFrames


_LOCK = RLock()
_LEAP_ROW = re.compile(
    r"^\s*(?P<mjd>\d+(?:\.\d+)?)\s+(?P<day>\d+)\s+(?P<month>\d+)\s+"
    r"(?P<year>\d+)\s+(?P<offset>[+-]?\d+(?:\.\d+)?)\s*$"
)
_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
_SUPPORTED_SCALES = {"utc", "tai", "tt"}
_SUPPORTED_FRAMES = {"GCRS", "TEME", "ITRS"}


def _file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _render_utc_tai_history(leap_path: Path) -> str:
    """Map Astropy's leap rows to Orekit's official IERS history format."""
    rows: list[tuple[int, int, int, float, float]] = []
    for line in leap_path.read_text(encoding="ascii").splitlines():
        match = _LEAP_ROW.match(line)
        if match:
            rows.append(
                (
                    int(match["year"]),
                    int(match["month"]),
                    int(match["day"]),
                    float(match["mjd"]),
                    float(match["offset"]),
                )
            )
    if not rows:
        raise ValueError(f"leap-second source contains no records: {leap_path.name}")
    if rows[0][:3] != (1972, 1, 1) or rows[0][4] != 10.0:
        raise ValueError("only the post-1972 Astropy leap-second table is supported")
    for previous, current in zip(rows, rows[1:]):
        if current[3] <= previous[3] or current[4] != previous[4] + 1.0:
            raise ValueError("post-1972 records require increasing MJD and one-second positive leaps")
    if any(not offset.is_integer() for *_, offset in rows):
        raise ValueError("post-1972 leap-second offsets must be integral seconds")

    lines = [
        "# Derived only by field mapping from Astropy Leap_Second.dat.",
        "# Limits of validity (at 0h UTC)                         TAI-UTC",
    ]
    for index, (year, month, day, _mjd, offset) in enumerate(rows):
        start = f"{year:04d} {_MONTHS[month - 1]}. {day:2d}"
        if index + 1 < len(rows):
            next_year, next_month, next_day, *_ = rows[index + 1]
            end = f"{next_year:04d} {_MONTHS[next_month - 1]}. {next_day:2d}"
        else:
            end = " " * 14
        lines.append(f"{start} - {end} {int(offset):2d}s")
    return "\n".join(lines) + "\n"


def _init_project_jvm() -> None:
    java_home = Path(jdk4py.JAVA_HOME).resolve()
    jvm_path = java_home / "bin" / "server" / "jvm.dll"
    if not jvm_path.is_file():
        raise FileNotFoundError(f"jdk4py JVM is missing: {jvm_path.name}")

    with _LOCK:
        if not jpype.isJVMStarted():
            prior_java_home = os.environ.get("JAVA_HOME")
            try:
                # orekit_jpype.initVM logs jpype.getDefaultJVMPath even when an
                # explicit DLL is supplied, so isolate it from a stale system JDK.
                os.environ["JAVA_HOME"] = str(java_home)
                orekit_jpype.initVM(
                    vmargs="--enable-native-access=ALL-UNNAMED",
                    jvmpath=jvm_path,
                )
            finally:
                if prior_java_home is None:
                    os.environ.pop("JAVA_HOME", None)
                else:
                    os.environ["JAVA_HOME"] = prior_java_home

        System = jpype.JClass("java.lang.System")
        actual = Path(str(System.getProperty("java.home"))).resolve()
        if actual != java_home:
            raise RuntimeError("running JVM is not the jdk4py runtime from the project environment")


def _validate_time(epoch: Time, *, scales: set[str]) -> None:
    if not isinstance(epoch, Time) or epoch.scale not in scales or epoch.ndim > 1 or epoch.size == 0:
        expected = "/".join(sorted(scales))
        raise ValueError(f"time must be scalar or 1-D Astropy Time in {expected}")
    if not np.isfinite(epoch.jd1).all() or not np.isfinite(epoch.jd2).all():
        raise ValueError("time must be finite")


class OrekitFrames:
    """Independent Java implementation with fixed local EOP/leap data.

    Positions are SI metres, velocities are SI metres per second, and frame
    transforms require UTC epochs.  ``simple_eop=True`` matches the Astropy
    comparison convention by ignoring Orekit's sub-daily tidal EOP correction;
    Orekit still uses its native degree-3 EOP interpolation.
    """

    def __init__(
        self,
        *,
        iers_path: str | Path = IERS_A_FILE,
        leap_path: str | Path = IERS_LEAP_SECOND_FILE,
        allow_prediction: bool = False,
        simple_eop: bool = True,
    ) -> None:
        if not isinstance(allow_prediction, bool) or not isinstance(simple_eop, bool):
            raise ValueError("allow_prediction and simple_eop require explicit booleans")
        self.iers_path = Path(iers_path).resolve()
        self.leap_path = Path(leap_path).resolve()
        for label, path in (("IERS", self.iers_path), ("leap-second", self.leap_path)):
            if not path.is_file():
                raise FileNotFoundError(f"{label} data file is missing: {path}")
        self.allow_prediction = allow_prediction
        self.simple_eop = simple_eop
        self._quality = TimeFrames(
            iers_path=self.iers_path,
            leap_path=self.leap_path,
            allow_prediction=allow_prediction,
        )

        derived = _render_utc_tai_history(self.leap_path)
        self._data_directory = TemporaryDirectory(prefix="orbitforecast-orekit-")
        data_directory = self._data_directory
        try:
            data_path = Path(data_directory.name)
            shutil.copyfile(self.iers_path, data_path / "finals2000A.all")
            (data_path / "UTC-TAI.history").write_text(derived, encoding="ascii", newline="\n")

            _init_project_jvm()
            File = jpype.JClass("java.io.File")
            DirectoryCrawler = jpype.JClass("org.orekit.data.DirectoryCrawler")
            LazyLoadedDataContext = jpype.JClass("org.orekit.data.LazyLoadedDataContext")
            UTCTAIHistoryFilesLoader = jpype.JClass("org.orekit.time.UTCTAIHistoryFilesLoader")
            IERSConventions = jpype.JClass("org.orekit.utils.IERSConventions")

            self._context = LazyLoadedDataContext()
            manager = self._context.getDataProvidersManager()
            manager.clearProviders()
            manager.addProvider(DirectoryCrawler(File(str(data_path))))
            self._time_scales = self._context.getTimeScales()
            self._time_scales.clearUTCTAIOffsetsLoaders()
            self._time_scales.addUTCTAIOffsetsLoader(UTCTAIHistoryFilesLoader(manager))
            self._utc = self._time_scales.getUTC()
            self._tai = self._time_scales.getTAI()
            self._tt = self._time_scales.getTT()

            self._frames = self._context.getFrames()
            self._frames.clearEOPHistoryLoaders()
            never = r"(?!)"
            self._frames.addDefaultEOP2000HistoryLoaders(
                r"^finals2000A\.all$", never, never, never, never, never
            )
            self._conventions = IERSConventions.IERS_2010
            self._eop = self._frames.getEOPHistory(self._conventions, self.simple_eop)
            self._java_frames = {
                # GCRF is Orekit's native geocentric celestial frame.  It is the
                # independent Orekit counterpart for the Astropy GCRS boundary;
                # it is deliberately not labelled EME2000/J2000.
                "GCRS": self._frames.getGCRF(),
                "TEME": self._frames.getTEME(),
                "ITRS": self._frames.getITRF(self._conventions, self.simple_eop),
            }

            orekit_package = Path(orekit_jpype.__file__).resolve().parent
            jar_manifest = [
                {"name": path.name, "sha256": _file_sha256(path)}
                for path in sorted((orekit_package / "jars").glob("*.jar"))
            ]
            jvm_dll = Path(jdk4py.JAVA_HOME).resolve() / "bin" / "server" / "jvm.dll"
            self.manifest: dict[str, Any] = {
                "data": {
                    "iers": {"name": self.iers_path.name, "sha256": _file_sha256(self.iers_path)},
                    "leap_seconds": {"name": self.leap_path.name, "sha256": _file_sha256(self.leap_path)},
                    "derived_utc_tai": {
                        "name": "UTC-TAI.history",
                        "sha256": sha256(derived.encode("ascii")).hexdigest(),
                        "mapping": "MJD/date/TAI-UTC fields only; no astronomical computation",
                    },
                    "orekit_loader": {
                        "provider": "org.orekit.data.DirectoryCrawler",
                        "registered_files": ["UTC-TAI.history", "finals2000A.all"],
                        "eop_supported_names": r"^finals2000A\.all$",
                        "utc_tai_supported_name": "UTC-TAI.history",
                        "network_provider_registered": False,
                    },
                },
                "versions": {
                    name: version(name) for name in ("orekit-jpype", "jpype1", "jdk4py", "astropy", "astropy-iers-data", "numpy")
                },
                "runtime": {
                    "java_version": str(jpype.JClass("java.lang.System").getProperty("java.version")),
                    "jvm_dll_sha256": _file_sha256(jvm_dll),
                    "jars": jar_manifest,
                },
                "eop": {
                    "conventions": "IERS_2010",
                    "simple_eop": self.simple_eop,
                    "tidal_corrections": not self.simple_eop,
                    "sub_daily_tidal_eop_corrections_applied": not self.simple_eop,
                    "interpolation": "Orekit native degree-3; Astropy native linear",
                    "cip_corrections": {
                        "astropy_gcrs_uses_iers_dx_dy": False,
                        "astropy_gcrs_method": "Astropy 7.2 GCRS/CIRS path calls ERFA c2i06a model CIP; it does not consume observed IERS dX/dY",
                        "orekit_gcrf_uses_iers_dx_dy": True,
                        "orekit_gcrf_method": "Orekit native GCRF/ITRF IERS_2010 EOP chain consumes observed IERS dX/dY",
                        "simple_eop_scope": "Controls Orekit sub-daily tidal EOP corrections only; it does not enable or disable IERS dX/dY CIP corrections",
                    },
                    "allow_prediction": self.allow_prediction,
                    "quality_gate": "Astropy IERS_A flags checked separately for UT1-UTC and polar motion",
                    "teme_tree": "TEME -> TOD/1996 without EOP -> MOD/1996 without EOP; no empty IERS_1996 history",
                },
            }
        except BaseException:
            # A partially constructed instance must not leak its private data
            # directory.  Keep the original exception and traceback intact.
            data_directory.cleanup()
            self._data_directory = None
            raise

    def close(self) -> None:
        if self._data_directory is not None:
            self._data_directory.cleanup()
            self._data_directory = None

    def _absolute_date(self, epoch: Time):
        _validate_time(epoch, scales=_SUPPORTED_SCALES)
        if not epoch.isscalar:
            raise ValueError("absolute-date conversion requires a scalar time")
        scale = {"utc": self._utc, "tai": self._tai, "tt": self._tt}[epoch.scale]
        parts = epoch.ymdhms
        AbsoluteDate = jpype.JClass("org.orekit.time.AbsoluteDate")
        return AbsoluteDate(
            int(parts.year), int(parts.month), int(parts.day),
            int(parts.hour), int(parts.minute), float(parts.second), scale,
        )

    def elapsed_seconds(self, later: Time, earlier: Time) -> float:
        """Return SI elapsed seconds using Orekit's independent time scales."""
        return float(self._absolute_date(later).durationFrom(self._absolute_date(earlier)))

    def absolute_date(self, epoch: Time):
        """Expose the isolated-context native AbsoluteDate conversion."""
        _validate_time(epoch, scales={"utc"})
        if not epoch.isscalar:
            raise ValueError("absolute_date requires a scalar UTC Time")
        self.check_eop(epoch)
        return self._absolute_date(epoch)

    def utc_after_tai_seconds(self, epoch_utc: Time, elapsed_seconds: float) -> Time:
        """Map an integration SI second offset with the fixed leap-second table."""
        return self._quality.utc_after_tai_seconds(epoch_utc, elapsed_seconds)

    def frame(self, name: str):
        """Return a native frame from this instance's isolated data context."""
        if name not in {"GCRF", "ITRF"}:
            raise ValueError("only GCRF and ITRF native frames are exposed")
        return self._java_frames["GCRS" if name == "GCRF" else "ITRS"]

    def check_eop(self, epoch: Time) -> dict[str, Any]:
        """Reject missing/out-of-range/predicted UT1 and polar-motion inputs."""
        _validate_time(epoch, scales={"utc"})
        status = self._quality.check_eop(epoch)
        values = [epoch] if epoch.isscalar else list(epoch)
        for value in values:
            date = self._absolute_date(value)
            if date.compareTo(self._eop.getStartDate()) < 0 or date.compareTo(self._eop.getEndDate()) > 0:
                raise ValueError("Orekit EOP date outside fixed loader range")
        return status

    def transform(self, position, velocity, epoch: Time, *, source: str, target: str):
        """Transform SI position/velocity and return Quantities shaped like input."""
        if source not in _SUPPORTED_FRAMES or target not in _SUPPORTED_FRAMES:
            raise ValueError("only GCRS, TEME, and ITRS are supported")
        _validate_time(epoch, scales={"utc"})
        if not isinstance(position, u.Quantity) or not isinstance(velocity, u.Quantity):
            raise ValueError("position and velocity require explicit units")
        try:
            r = position.to_value(u.m)
            v = velocity.to_value(u.m / u.s)
        except u.UnitConversionError as error:
            raise ValueError("position must be length and velocity must be length/time") from error
        expected = (3,) if epoch.isscalar else (epoch.size, 3)
        if r.shape != expected or v.shape != expected:
            raise ValueError(f"position/velocity shape must be {expected} for epoch shape {epoch.shape}")
        if not np.isfinite(r).all() or not np.isfinite(v).all():
            raise ValueError("position/velocity must be finite")
        self.check_eop(epoch)

        Vector3D = jpype.JClass("org.hipparchus.geometry.euclidean.threed.Vector3D")
        PVCoordinates = jpype.JClass("org.orekit.utils.PVCoordinates")
        scalar = epoch.isscalar
        rows_r = r.reshape((-1, 3))
        rows_v = v.reshape((-1, 3))
        times = [epoch] if scalar else list(epoch)
        output_r: list[list[float]] = []
        output_v: list[list[float]] = []
        java_source, java_target = self._java_frames[source], self._java_frames[target]
        for row_r, row_v, time in zip(rows_r, rows_v, times):
            date = self._absolute_date(time)
            pv = PVCoordinates(Vector3D(*map(float, row_r)), Vector3D(*map(float, row_v)))
            transformed = java_source.getTransformTo(java_target, date).transformPVCoordinates(pv)
            result_r, result_v = transformed.getPosition(), transformed.getVelocity()
            output_r.append([result_r.getX(), result_r.getY(), result_r.getZ()])
            output_v.append([result_v.getX(), result_v.getY(), result_v.getZ()])
        shaped_r = np.asarray(output_r, dtype=np.float64).reshape(expected)
        shaped_v = np.asarray(output_v, dtype=np.float64).reshape(expected)
        return shaped_r * u.m, shaped_v * (u.m / u.s)
