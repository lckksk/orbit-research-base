"""Offline CelesTrak space-weather snapshots with explicit availability gates.

This module deliberately models *snapshot* availability, not the historical
publication time of individual rows or fields.  It is an offline data boundary;
it neither downloads data nor constructs atmospheric-density or drag inputs.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import csv
import json
import math
from pathlib import Path
import re
from types import MappingProxyType
from typing import Iterable, Mapping, Sequence
import warnings

from astropy.time import Time
from astropy.utils import iers
from erfa import ErfaWarning


FLUX_TYPES = frozenset({"OBS", "INT", "PRD", "PRM"})
AP_FIELDS = tuple([f"AP{index}" for index in range(1, 9)] + ["AP_AVG"])
FLUX_FIELDS = (
    "F10.7_OBS",
    "F10.7_ADJ",
    "F10.7_OBS_CENTER81",
    "F10.7_OBS_LAST81",
    "F10.7_ADJ_CENTER81",
    "F10.7_ADJ_LAST81",
)
FORWARD_LOOKING_FIELDS = frozenset({"F10.7_OBS_CENTER81", "F10.7_ADJ_CENTER81"})
REQUIRED_FIELDS = ("DATE", *AP_FIELDS, *FLUX_FIELDS[:2], "F10.7_DATA_TYPE", *FLUX_FIELDS[2:])
NUMERIC_FIELDS = frozenset((*AP_FIELDS, *FLUX_FIELDS))
_UTC_TIMESTAMP = re.compile(
    r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:(?P<second>\d{2})(?:\.\d+)?(?:Z|\+00:00)$"
)
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_METADATA_REQUIRED = frozenset(
    {
        "schema_version",
        "source_url",
        "data_sha256",
        "retrieved_at",
        "availability_time",
        "availability_basis",
        "source_updated_at",
        "synthetic",
    }
)
_METADATA_ALLOWED = _METADATA_REQUIRED | {"availability_evidence"}


class SpaceWeatherError(ValueError):
    """Raised for invalid offline inputs or an unavailable causal value."""


@dataclass(frozen=True)
class SpaceWeatherMetadata:
    """Validated snapshot metadata; original UTC strings are retained for audit."""

    source_url: str
    data_sha256: str
    retrieved_at: str
    availability_time: str
    availability_basis: str
    source_updated_at: str | None
    synthetic: bool
    availability_evidence: str | None
    metadata_sha256: str
    _retrieved_time: Time
    _availability_time: Time
    _source_updated_time: Time | None


@dataclass(frozen=True)
class SpaceWeatherSnapshot:
    """One parsed CSV plus its explicit availability metadata."""

    csv_path: Path
    metadata_path: Path
    csv_sha256: str
    metadata: SpaceWeatherMetadata
    _rows: Mapping[str, Mapping[str, float | str | None]]

    @property
    def dates(self) -> tuple[str, ...]:
        return tuple(sorted(self._rows))


@dataclass(frozen=True)
class SpaceWeatherQueryResult:
    """A detached query result; mutating its dictionary cannot alter a snapshot."""

    mode: str
    date: str
    field: str
    value: float | None
    unit: str
    flux_data_type: str | None
    csv_sha256: str
    metadata_sha256: str
    availability_time: str
    retrieved_at: str
    synthetic: bool
    not_for_causal_input: bool

    def as_dict(self) -> dict[str, object]:
        return {
            "mode": self.mode,
            "date": self.date,
            "field": self.field,
            "value": self.value,
            "unit": self.unit,
            "flux_data_type": self.flux_data_type,
            "csv_sha256": self.csv_sha256,
            "metadata_sha256": self.metadata_sha256,
            "availability_time": self.availability_time,
            "retrieved_at": self.retrieved_at,
            "synthetic": self.synthetic,
            "not_for_causal_input": self.not_for_causal_input,
        }


def _sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for part in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(part)
    return digest.hexdigest()


def _parse_date(value: object, *, label: str = "DATE") -> str:
    if not isinstance(value, str) or not _DATE.fullmatch(value):
        raise SpaceWeatherError(f"{label} must be strict YYYY-MM-DD")
    try:
        # Astropy accepts the leap-year calendar rules and gives a single source
        # of date validation without introducing a local-time conversion.
        parsed = Time(value, format="iso", scale="utc")
    except ValueError as error:
        raise SpaceWeatherError(f"{label} is not a valid UTC calendar date: {value!r}") from error
    if parsed.isot[:10] != value:
        raise SpaceWeatherError(f"{label} is not a valid calendar date: {value!r}")
    return value


def parse_utc_timestamp(value: object, *, label: str) -> Time:
    """Parse one explicit UTC ISO-8601 scalar, retaining leap seconds exactly."""
    match = _UTC_TIMESTAMP.fullmatch(value) if isinstance(value, str) else None
    if match is None:
        raise SpaceWeatherError(f"{label} must be an ISO-8601 UTC timestamp ending in Z or +00:00")
    if int(match["second"]) > 60:
        raise SpaceWeatherError(f"{label} is not a valid UTC timestamp: {value!r}")
    normalized = value[:-1] if value.endswith("Z") else value[:-6]
    try:
        if match["second"] != "60":
            # A legal future UTC scalar can emit Astropy's ``dubious year``
            # warning when bundled leap-second knowledge ends.  It remains a
            # valid value under this contract, so leave that warning visible.
            return Time(normalized, format="isot", scale="utc")
        # ERFA emits ``time is after end of day`` and normalizes a normal day's
        # ``:60``.  Only for the leap-second spelling do we promote that signal
        # to an error; actual UTC leap seconds parse without an ErfaWarning.
        with warnings.catch_warnings():
            warnings.filterwarnings("error", category=ErfaWarning)
            return Time(normalized, format="isot", scale="utc")
    except (ValueError, ErfaWarning) as error:
        raise SpaceWeatherError(f"{label} is not a valid UTC timestamp: {value!r}") from error


def _same_instant(left: Time, right: Time) -> bool:
    return _instant_key(left) == _instant_key(right)


def _instant_key(value: Time) -> tuple[float, float]:
    """Comparable Astropy-Time instant without requesting Earth-orientation data."""
    # Keep this local to the conversion: importing this small data module must
    # not mutate an application's global Astropy configuration.  Empty URL
    # settings also prevent the leap-second helper from merely probing a user
    # cache for remote resources.
    with iers.conf.set_temp("auto_download", False), iers.conf.set_temp("iers_leap_second_auto_url", ""), iers.conf.set_temp("ietf_leap_second_auto_url", ""):
        tai = value.tai
    return float(tai.jd1), float(tai.jd2)


def _parse_number(value: str, *, row_number: int, field: str) -> float | None:
    stripped = value.strip()
    if not stripped:
        return None
    if stripped.lower() in {"true", "false"}:
        raise SpaceWeatherError(f"row {row_number} {field} must not be a boolean")
    try:
        number = float(stripped)
    except ValueError as error:
        raise SpaceWeatherError(f"row {row_number} {field} is not numeric") from error
    if not math.isfinite(number) or number < 0:
        raise SpaceWeatherError(f"row {row_number} {field} must be finite and non-negative")
    return number


def _load_metadata(metadata_path: Path, csv_sha256: str) -> SpaceWeatherMetadata:
    try:
        raw = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise SpaceWeatherError(f"cannot read metadata JSON: {metadata_path}") from error
    if not isinstance(raw, dict):
        raise SpaceWeatherError("metadata must be a JSON object")
    unknown = set(raw) - _METADATA_ALLOWED
    missing = _METADATA_REQUIRED - set(raw)
    if unknown or missing:
        raise SpaceWeatherError(f"metadata keys invalid; unknown={sorted(unknown)}, missing={sorted(missing)}")
    if not isinstance(raw["schema_version"], int) or isinstance(raw["schema_version"], bool) or raw["schema_version"] != 1:
        raise SpaceWeatherError("metadata schema_version must be integer 1")
    source_url = raw["source_url"]
    if not isinstance(source_url, str) or not source_url.strip():
        raise SpaceWeatherError("metadata source_url must be a non-empty string")
    supplied_hash = raw["data_sha256"]
    if not isinstance(supplied_hash, str) or supplied_hash != csv_sha256:
        raise SpaceWeatherError("metadata data_sha256 does not match the original CSV")
    if not isinstance(raw["synthetic"], bool):
        raise SpaceWeatherError("metadata synthetic must be boolean")
    retrieved = parse_utc_timestamp(raw["retrieved_at"], label="retrieved_at")
    availability = parse_utc_timestamp(raw["availability_time"], label="availability_time")
    updated_raw = raw["source_updated_at"]
    updated = None if updated_raw is None else parse_utc_timestamp(updated_raw, label="source_updated_at")
    if updated is not None and _instant_key(updated) > _instant_key(retrieved):
        raise SpaceWeatherError("source_updated_at must not be later than retrieved_at")
    basis = raw["availability_basis"]
    if basis not in {"retrieval", "archived_publication"}:
        raise SpaceWeatherError("availability_basis must be retrieval or archived_publication")
    evidence = raw.get("availability_evidence")
    if evidence is not None and (not isinstance(evidence, str) or not evidence.strip()):
        raise SpaceWeatherError("availability_evidence must be a non-empty string when present")
    if basis == "retrieval":
        if not _same_instant(availability, retrieved):
            raise SpaceWeatherError("retrieval availability_time must equal retrieved_at")
        if evidence is not None:
            raise SpaceWeatherError("availability_evidence is only valid for archived_publication")
    else:
        if not isinstance(evidence, str) or not evidence.strip():
            raise SpaceWeatherError("archived_publication requires availability_evidence")
        if _instant_key(availability) > _instant_key(retrieved):
            raise SpaceWeatherError("archived_publication availability_time must not exceed retrieved_at")
    return SpaceWeatherMetadata(
        source_url=source_url,
        data_sha256=supplied_hash,
        retrieved_at=raw["retrieved_at"],
        availability_time=raw["availability_time"],
        availability_basis=basis,
        source_updated_at=updated_raw,
        synthetic=raw["synthetic"],
        availability_evidence=evidence,
        metadata_sha256=_sha256(metadata_path),
        _retrieved_time=retrieved,
        _availability_time=availability,
        _source_updated_time=updated,
    )


def load_space_weather_snapshot(csv_path: str | Path, metadata_path: str | Path) -> SpaceWeatherSnapshot:
    """Load one local CSV and metadata JSON, rejecting malformed rows explicitly."""
    csv_file, metadata_file = Path(csv_path), Path(metadata_path)
    if not csv_file.is_file() or not metadata_file.is_file():
        raise SpaceWeatherError("CSV and metadata JSON must both be existing files")
    csv_hash = _sha256(csv_file)
    metadata = _load_metadata(metadata_file, csv_hash)
    try:
        with csv_file.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.reader(handle)
            header = next(reader, None)
            if header is None:
                raise SpaceWeatherError("CSV must include a header")
            if len(header) != len(set(header)):
                raise SpaceWeatherError("CSV contains duplicate columns")
            missing = set(REQUIRED_FIELDS) - set(header)
            if missing:
                raise SpaceWeatherError(f"CSV missing required columns: {sorted(missing)}")
            index = {name: position for position, name in enumerate(header)}
            rows: dict[str, Mapping[str, float | str | None]] = {}
            for row_number, row in enumerate(reader, start=2):
                if len(row) != len(header):
                    raise SpaceWeatherError(f"row {row_number} has {len(row)} cells; expected {len(header)}")
                date = _parse_date(row[index["DATE"]], label=f"row {row_number} DATE")
                if date in rows:
                    raise SpaceWeatherError(f"CSV contains duplicate DATE {date}")
                data_type = row[index["F10.7_DATA_TYPE"]].strip()
                if data_type not in FLUX_TYPES:
                    raise SpaceWeatherError(f"row {row_number} F10.7_DATA_TYPE must be one of {sorted(FLUX_TYPES)}")
                parsed: dict[str, float | str | None] = {"DATE": date, "F10.7_DATA_TYPE": data_type}
                for field in NUMERIC_FIELDS:
                    parsed[field] = _parse_number(row[index[field]], row_number=row_number, field=field)
                rows[date] = MappingProxyType(parsed)
    except OSError as error:
        raise SpaceWeatherError(f"cannot read CSV: {csv_file}") from error
    return SpaceWeatherSnapshot(
        csv_path=csv_file,
        metadata_path=metadata_file,
        csv_sha256=csv_hash,
        metadata=metadata,
        _rows=MappingProxyType(rows),
    )


def _validate_field(field: object, *, causal: bool) -> str:
    if not isinstance(field, str) or field not in NUMERIC_FIELDS:
        raise SpaceWeatherError("field must be one of the numeric CelesTrak fields supported by this boundary")
    if causal and field in FORWARD_LOOKING_FIELDS:
        raise SpaceWeatherError(f"{field} is a CENTER81 forward-looking field and cannot be used causally")
    return field


def _validate_allowed_flux_types(allowed_flux_types: Iterable[str]) -> frozenset[str]:
    if isinstance(allowed_flux_types, (str, bytes)):
        raise SpaceWeatherError("allowed_flux_types must be an explicit non-string collection")
    try:
        permitted = frozenset(allowed_flux_types)
    except TypeError as error:
        raise SpaceWeatherError("allowed_flux_types must be iterable") from error
    if not permitted or not permitted <= FLUX_TYPES:
        raise SpaceWeatherError(f"allowed_flux_types must be a non-empty subset of {sorted(FLUX_TYPES)}")
    return permitted


def _result(snapshot: SpaceWeatherSnapshot, date: str, field: str, *, mode: str) -> SpaceWeatherQueryResult:
    row = snapshot._rows[date]
    flux_type = row["F10.7_DATA_TYPE"] if field in FLUX_FIELDS else None
    return SpaceWeatherQueryResult(
        mode=mode,
        date=date,
        field=field,
        value=row[field],  # type: ignore[arg-type]
        unit="sfu" if field in FLUX_FIELDS else "Ap source index",
        flux_data_type=flux_type if isinstance(flux_type, str) else None,
        csv_sha256=snapshot.csv_sha256,
        metadata_sha256=snapshot.metadata.metadata_sha256,
        availability_time=snapshot.metadata.availability_time,
        retrieved_at=snapshot.metadata.retrieved_at,
        synthetic=snapshot.metadata.synthetic,
        not_for_causal_input=(mode == "retrospective"),
    )


def query_causal(
    snapshots: Sequence[SpaceWeatherSnapshot],
    *,
    date: str,
    field: str,
    as_of: str,
    allowed_flux_types: Iterable[str],
) -> SpaceWeatherQueryResult:
    """Select a non-missing value only from snapshots available at ``as_of``.

    ``allowed_flux_types`` is intentionally required even for Ap fields.  It
    constrains F10.7 fields only; Ap values remain governed solely by snapshot
    availability and therefore never inherit a flux-quality qualifier.
    """
    date = _parse_date(date)
    field = _validate_field(field, causal=True)
    as_of_time = parse_utc_timestamp(as_of, label="as_of")
    permitted = _validate_allowed_flux_types(allowed_flux_types)
    available = [snapshot for snapshot in snapshots if _instant_key(snapshot.metadata._availability_time) <= _instant_key(as_of_time)]
    by_time: dict[tuple[float, float], list[SpaceWeatherSnapshot]] = {}
    for snapshot in available:
        # TAI keys identify instants across format differences (Z/+00:00).
        by_time.setdefault(_instant_key(snapshot.metadata._availability_time), []).append(snapshot)
    for _, group in sorted(by_time.items(), reverse=True):
        identities = {(item.csv_sha256, item.metadata.metadata_sha256) for item in group}
        if len(identities) > 1:
            raise SpaceWeatherError("ambiguous snapshots with the same availability_time")
        snapshot = group[0]
        row = snapshot._rows.get(date)
        if row is None or row[field] is None:
            continue
        if field in FLUX_FIELDS and row["F10.7_DATA_TYPE"] not in permitted:
            continue
        return _result(snapshot, date, field, mode="causal")
    raise SpaceWeatherError("no causally available non-missing value matches this query")


def query_retrospective(snapshot: SpaceWeatherSnapshot, *, date: str, field: str) -> SpaceWeatherQueryResult:
    """Return one snapshot's raw value, including CENTER81, marked non-causal."""
    date = _parse_date(date)
    field = _validate_field(field, causal=False)
    if date not in snapshot._rows:
        raise SpaceWeatherError(f"snapshot has no row for {date}")
    return _result(snapshot, date, field, mode="retrospective")
