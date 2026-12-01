"""Strict offline loading for the fixed EGM96 gravity-field resource.

The public boundary uses SI scalars and fully normalized coefficient arrays.
This module only reads and validates coefficients; force evaluation belongs to
the independent Tudat and Orekit backends.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np


EXPECTED_EGM96_SHA256 = "32269774b3e23506e6d65bb9b3142d825cfd14b710ebebd797d879f459355771"
EXPECTED_MU_M3_S2 = 398600441800000.0
EXPECTED_REFERENCE_RADIUS_M = 6378137.0
MAXIMUM_DEGREE = 8
MAXIMUM_ORDER = 8
EARTH_ROTATION_RATE_RAD_S = 7.2921150e-5


def _file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_truncation(degree: int, order: int) -> None:
    if isinstance(degree, bool) or not isinstance(degree, int):
        raise ValueError("degree must be an integer")
    if isinstance(order, bool) or not isinstance(order, int):
        raise ValueError("order must be an integer")
    if degree < 0 or degree > MAXIMUM_DEGREE:
        raise ValueError(f"degree must be in [0, {MAXIMUM_DEGREE}]")
    if order < 0 or order > degree or order > MAXIMUM_ORDER:
        raise ValueError("order must be in [0, degree]")


def _canonical_coefficient_hash(
    mu_m3_s2: float,
    reference_radius_m: float,
    cosine: np.ndarray,
    sine: np.ndarray,
    degree: int,
    order: int,
) -> str:
    records = []
    for n in range(degree + 1):
        for m in range(min(n, order) + 1):
            records.append([n, m, float(cosine[n, m]).hex(), float(sine[n, m]).hex()])
    payload = {
        "mu_m3_s2": float(mu_m3_s2).hex(),
        "reference_radius_m": float(reference_radius_m).hex(),
        "normalization": "fully_normalized_geodesy",
        "degree": degree,
        "order": order,
        "coefficients": records,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("ascii")
    return sha256(encoded).hexdigest()


@dataclass(frozen=True)
class GravityField:
    """Validated EGM96 coefficients through degree/order 8.

    ``cosine`` and ``sine`` are float64 square arrays indexed ``[degree,
    order]``. Coefficients are fully normalized. ``C00`` and all degree-one
    entries are explicit even though the source starts at degree two.
    """

    mu_m3_s2: float
    reference_radius_m: float
    cosine: np.ndarray
    sine: np.ndarray
    source_name: str
    source_sha256: str
    coefficient_sha256: str
    maximum_degree: int = MAXIMUM_DEGREE
    maximum_order: int = MAXIMUM_ORDER
    normalization: str = "fully_normalized_geodesy"

    def truncated(self, degree: int, order: int) -> tuple[np.ndarray, np.ndarray]:
        """Return independent float64 copies for an explicit truncation."""
        _validate_truncation(degree, order)
        cosine = np.zeros((degree + 1, degree + 1), dtype=np.float64)
        sine = np.zeros_like(cosine)
        for n in range(degree + 1):
            upper = min(n, order)
            cosine[n, : upper + 1] = self.cosine[n, : upper + 1]
            sine[n, : upper + 1] = self.sine[n, : upper + 1]
        return cosine, sine

    def truncation_sha256(self, degree: int, order: int) -> str:
        cosine, sine = self.truncated(degree, order)
        return _canonical_coefficient_hash(
            self.mu_m3_s2,
            self.reference_radius_m,
            cosine,
            sine,
            degree,
            order,
        )

    def manifest(self) -> dict[str, object]:
        return {
            "source_name": self.source_name,
            "source_sha256": self.source_sha256,
            "mu_m3_s2": self.mu_m3_s2,
            "reference_radius_m": self.reference_radius_m,
            "maximum_degree": self.maximum_degree,
            "maximum_order": self.maximum_order,
            "normalization": self.normalization,
            "coefficient_sha256": self.coefficient_sha256,
            "synthetic_entries": {
                "C00": 1.0,
                "degree_1": "all cosine and sine coefficients are zero",
            },
        }


def default_egm96_path() -> Path:
    """Locate EGM96 through Tudat's public resource-path interface."""
    try:
        from tudatpy import data
    except ImportError as error:
        raise RuntimeError("Tudat is required to locate the bundled EGM96 resource") from error
    return Path(data.get_gravity_models_path()) / "Earth" / "egm96.txt"


def _parse_egm96(path: Path) -> tuple[float, float, np.ndarray, np.ndarray]:
    try:
        lines = path.read_text(encoding="ascii").splitlines()
    except UnicodeDecodeError as error:
        raise ValueError("EGM96 resource must be ASCII text") from error
    if not lines:
        raise ValueError("EGM96 resource is empty")
    header = lines[0].replace(",", " ").split()
    if len(header) < 2:
        raise ValueError("EGM96 header must contain mu and reference radius")
    try:
        mu_m3_s2, reference_radius_m = map(float, header[:2])
    except ValueError as error:
        raise ValueError("EGM96 header contains invalid numeric values") from error
    if not math.isfinite(mu_m3_s2) or not math.isfinite(reference_radius_m):
        raise ValueError("EGM96 header values must be finite")
    if mu_m3_s2 != EXPECTED_MU_M3_S2 or reference_radius_m != EXPECTED_REFERENCE_RADIUS_M:
        raise ValueError("EGM96 mu/reference radius do not match the frozen resource")

    coefficients: dict[tuple[int, int], tuple[float, float]] = {}
    for line_number, line in enumerate(lines[1:], start=2):
        fields = line.replace(",", " ").split()
        if not fields:
            continue
        if len(fields) < 4:
            raise ValueError(f"EGM96 coefficient row {line_number} has fewer than four fields")
        try:
            degree, order = int(fields[0]), int(fields[1])
            cosine, sine = float(fields[2]), float(fields[3])
        except ValueError as error:
            raise ValueError(f"EGM96 coefficient row {line_number} is invalid") from error
        if degree < 0 or order < 0 or order > degree:
            raise ValueError(f"EGM96 coefficient row {line_number} has invalid degree/order")
        if not math.isfinite(cosine) or not math.isfinite(sine):
            raise ValueError(f"EGM96 coefficient row {line_number} is non-finite")
        key = (degree, order)
        if key in coefficients:
            raise ValueError(f"EGM96 coefficient ({degree}, {order}) is duplicated")
        coefficients[key] = (cosine, sine)

    required = {
        (degree, order)
        for degree in range(2, MAXIMUM_DEGREE + 1)
        for order in range(degree + 1)
    }
    missing = sorted(required.difference(coefficients))
    if missing:
        raise ValueError(f"EGM96 is missing required coefficient {missing[0]}")
    if any(key[0] in (0, 1) for key in coefficients):
        raise ValueError("EGM96 source must start at degree two; low-degree terms are explicit")

    cosine = np.zeros((MAXIMUM_DEGREE + 1, MAXIMUM_DEGREE + 1), dtype=np.float64)
    sine = np.zeros_like(cosine)
    cosine[0, 0] = 1.0
    for (degree, order), values in coefficients.items():
        if degree <= MAXIMUM_DEGREE:
            cosine[degree, order], sine[degree, order] = values
    if not np.isfinite(cosine).all() or not np.isfinite(sine).all():
        raise ValueError("truncated EGM96 coefficients must be finite")
    cosine.setflags(write=False)
    sine.setflags(write=False)
    return mu_m3_s2, reference_radius_m, cosine, sine


def load_egm96(gravity_file: str | Path | None = None) -> GravityField:
    """Load the frozen local EGM96 file without network fallback.

    ``gravity_file`` is an explicit local path. When omitted, Tudat's public
    resource locator is used. Every path is checked against the frozen source
    SHA-256 before coefficients are accepted.
    """
    path = default_egm96_path() if gravity_file is None else Path(gravity_file)
    if not path.is_file():
        raise FileNotFoundError(f"EGM96 gravity resource is missing: {path.name}")
    source_hash = _file_sha256(path)
    if source_hash != EXPECTED_EGM96_SHA256:
        raise ValueError(
            f"EGM96 SHA-256 mismatch: expected {EXPECTED_EGM96_SHA256}, got {source_hash}"
        )
    mu_m3_s2, reference_radius_m, cosine, sine = _parse_egm96(path)
    coefficient_hash = _canonical_coefficient_hash(
        mu_m3_s2,
        reference_radius_m,
        cosine,
        sine,
        MAXIMUM_DEGREE,
        MAXIMUM_ORDER,
    )
    return GravityField(
        mu_m3_s2=mu_m3_s2,
        reference_radius_m=reference_radius_m,
        cosine=cosine,
        sine=sine,
        source_name=path.name,
        source_sha256=source_hash,
        coefficient_sha256=coefficient_hash,
    )
