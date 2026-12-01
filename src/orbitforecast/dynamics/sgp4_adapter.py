"""Strict near-Earth TLE/OMM boundary; SGP4 produces TEME in SI.

SGP4 time uses UTC Julian-date differences / nominal 1440 min days, as in
python-sgp4; these are not SI elapsed seconds across a leap second. dSGP4
comparison uses the exact same minutes-from-elements epoch.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
import math
import re
import numpy as np
import torch
from astropy.time import Time
from sgp4.api import Satrec, WGS72, SGP4_ERRORS
from sgp4 import omm


@dataclass
class Elements:
    satellite: Satrec
    source_sha256: str
    tle_lines: tuple[str, str] | None = None

    @property
    def object_id(self):
        return str(self.satellite.satnum)

    @property
    def epoch(self):
        return Time(self.satellite.jdsatepoch, self.satellite.jdsatepochF, format="jd", scale="utc")

    @property
    def metadata(self):
        return {"object_id": self.object_id, "frame": "TEME", "center": "Earth",
                "time_scale": "utc", "gravity_constants": "wgs-72", "dtype": "float64",
                "position_unit": "m", "velocity_unit": "m/s", "source_sha256": self.source_sha256}


def _validate(satellite):
    values = [satellite.ecco, satellite.no_kozai, satellite.inclo, satellite.bstar]
    if not np.isfinite(values).all() or not 0 <= satellite.ecco < 1 or satellite.no_kozai <= 0 or not 0 <= satellite.inclo <= math.pi:
        raise ValueError("invalid mean elements")
    if satellite.method != "n":
        raise ValueError("only near-Earth SGP4 (period <225 minutes) is supported")
    if satellite.error:
        raise ValueError(f"SGP4 initialization error {satellite.error}: {SGP4_ERRORS.get(satellite.error)}")


def parse_tle(line1: str, line2: str) -> Elements:
    for number, line in enumerate((line1, line2), 1):
        if len(line) != 69 or not line.startswith(f"{number} ") or not line[68].isdigit():
            raise ValueError(f"malformed TLE line {number}: fixed-width 69 characters required")
        if not re.fullmatch(r"(?:[0-9]{5}|[A-HJ-NP-Z][0-9]{4})", line[2:7]):
            raise ValueError("invalid TLE catalog identifier")
        checksum = sum(int(c) if c.isdigit() else 1 if c == "-" else 0 for c in line[:68]) % 10
        if checksum != int(line[68]):
            raise ValueError(f"TLE line {number} checksum mismatch")
    if line1[2:7] != line2[2:7]:
        raise ValueError("TLE catalog identifiers differ")
    # Strict Python parser checks column placement that the accelerated parser tolerates.
    from sgp4.io import twoline2rv
    from sgp4.earth_gravity import wgs72
    try:
        twoline2rv(line1, line2, wgs72)
        satellite = Satrec.twoline2rv(line1, line2, WGS72)
        _validate(satellite)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f"invalid TLE: {exc}") from exc
    return Elements(satellite, sha256((line1+"\n"+line2+"\n").encode()).hexdigest(), (line1,line2))


def parse_omm(fields: dict) -> Elements:
    for key, value in {"CENTER_NAME":"EARTH", "REF_FRAME":"TEME", "TIME_SYSTEM":"UTC", "MEAN_ELEMENT_THEORY":"SGP4"}.items():
        if fields.get(key) != value:
            raise ValueError(f"OMM {key} must explicitly be {value}")
    try:
        catalog = str(fields["NORAD_CAT_ID"])
        if not catalog.isdigit() or not 1 <= int(catalog) <= 339999:
            raise ValueError("OMM catalog identifier outside python-sgp4 supported range")
        satellite = Satrec()
        omm.initialize(satellite, fields, WGS72)
        _validate(satellite)
    except (KeyError, ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f"invalid OMM: {exc}") from exc
    return Elements(satellite, sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest())


def _minutes(value):
    minutes = np.asarray(value, dtype=np.float64)
    if minutes.ndim != 1 or not minutes.size or not np.isfinite(minutes).all():
        raise ValueError("minutes_since_epoch must be finite nonempty 1-D")
    return minutes


def propagate_sgp4(elements: Elements, minutes_since_epoch):
    minutes = _minutes(minutes_since_epoch)
    output = []
    for minute in minutes:
        code, r, v = elements.satellite.sgp4_tsince(float(minute))
        if code:
            raise ValueError(f"SGP4 {elements.object_id} at minute {minute}: error {code}: {SGP4_ERRORS.get(code, 'unknown')}")
        output.append([*r,*v])
    result = np.asarray(output, dtype=np.float64)*1000
    if not np.isfinite(result).all():
        raise ValueError("SGP4 returned nonfinite state")
    return result


def propagate_dsgp4(elements: Elements, minutes_since_epoch):
    if elements.tle_lines is None:
        raise ValueError("this dSGP4 adapter requires TLE input")
    minutes = _minutes(minutes_since_epoch)
    # Check the authoritative implementation's error codes for every requested time.
    propagate_sgp4(elements, minutes)
    old_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        import dsgp4
        tle = dsgp4.TLE(list(elements.tle_lines))
        dsgp4.initialize_tle(tle, gravity_constant_name="wgs-72")
        result = dsgp4.propagate(tle, torch.tensor(minutes, dtype=torch.float64)).reshape(-1,6)*1000
    finally:
        torch.set_default_dtype(old_dtype)
    if result.dtype != torch.float64 or not torch.isfinite(result).all():
        raise ValueError("dSGP4 returned invalid dtype/state")
    if hasattr(tle, "_error") and torch.as_tensor(tle._error).ne(0).any():
        raise ValueError(f"dSGP4 propagation error {tle._error}")
    return result
