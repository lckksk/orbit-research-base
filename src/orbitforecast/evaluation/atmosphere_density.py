"""Evaluation-only Orekit NRLMSISE reflection bridge; never used by production."""
from __future__ import annotations

import math
from importlib.metadata import version
from pathlib import Path
from typing import Sequence

import jpype

from orbitforecast.infrastructure.nrlmsise00 import Nrlmsise00Error
from orbitforecast.infrastructure.orekit_frames import _init_project_jvm


def orekit_runtime_metadata() -> dict[str, str]:
    """Return the installed evaluation-only Orekit runtime identity."""
    _init_project_jvm()
    import orekit_jpype

    jars = sorted((Path(orekit_jpype.__file__).resolve().parent / "jars").glob("orekit-*.jar"))
    if len(jars) != 1:
        raise RuntimeError("installed Orekit runtime has no unique orekit-*.jar identity")
    jar = jars[0]
    return {
        "orekit_jar_version": jar.stem.removeprefix("orekit-"),
        "orekit_jar_filename": jar.name,
        "orekit_jpype_version": version("orekit-jpype"),
        "jpype1_version": version("jpype1"),
    }


def orekit_density(*, year: int, doy: int, seconds_of_day: float, altitude_m: float, geodetic_latitude_rad: float, longitude_rad: float, local_solar_time_hours: float, f107_daily: float, f107_average: float, ap_mode: str, ap_daily: float, ap_history: Sequence[float] | None, include_anomalous_oxygen: bool) -> float:
    """Invoke Orekit's installed private legacy kernel for independent checks."""
    if ap_mode not in {"daily", "storm"} or not isinstance(include_anomalous_oxygen, bool):
        raise Nrlmsise00Error("invalid Orekit comparison mode")
    ap = [float(ap_daily)] * 7 if ap_mode == "daily" else list(ap_history or ())
    if len(ap) != 7:
        raise Nrlmsise00Error("storm Orekit comparison requires seven Ap values")
    _init_project_jvm()
    Model = jpype.JClass("org.orekit.models.earth.atmosphere.NRLMSISE00")
    Output = jpype.JClass("org.orekit.models.earth.atmosphere.NRLMSISE00$Output")
    try:
        TAI = jpype.JClass("org.orekit.time.TimeScalesFactory").getTAI()
        outer = Model(None, None, None, TAI)
        # Orekit retains the Ap selection switch on the enclosing model.  The
        # Output constructor only receives the seven values, so storm mode
        # must use the immutable model returned by the public switch API.
        if ap_mode == "storm":
            outer = outer.withSwitch(9, -1)
        constructors = Output.class_.getDeclaredConstructors()
        constructor = next(item for item in constructors if len(item.getParameterTypes()) == 9)
        constructor.setAccessible(True)
        JDoubleArray = jpype.JArray(jpype.JDouble)
        model = constructor.newInstance(outer, jpype.JInt(doy), jpype.JDouble(seconds_of_day), jpype.JDouble(math.degrees(geodetic_latitude_rad)), jpype.JDouble(math.degrees(longitude_rad)), jpype.JDouble(local_solar_time_hours), jpype.JDouble(f107_average), jpype.JDouble(f107_daily), JDoubleArray(ap))
        method = Output.class_.getDeclaredMethod("gtd7d" if include_anomalous_oxygen else "gtd7", jpype.JDouble.class_)
        method.setAccessible(True)
        method.invoke(model, jpype.JDouble(altitude_m / 1000.0))
        density = float(model.getDensity(5))
    except Exception as error:
        raise RuntimeError("installed Orekit private NRLMSISE reflection interface is unavailable") from error
    if not math.isfinite(density) or density <= 0:
        raise RuntimeError("Orekit returned invalid density")
    return density
