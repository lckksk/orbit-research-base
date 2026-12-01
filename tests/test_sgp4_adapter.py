import json
from pathlib import Path
import numpy as np
import pytest
import torch
from orbitforecast.dynamics.sgp4_adapter import parse_tle, parse_omm, propagate_sgp4, propagate_dsgp4

FIXTURE = json.loads((Path(__file__).parent/"fixtures/near_earth.json").read_text())


def checksum(line):
    return line[:68]+str(sum(int(c) if c.isdigit() else c=="-" for c in line[:68])%10)


def test_near_earth_independent_comparison():
    elements = parse_tle(FIXTURE["line1"],FIXTURE["line2"])
    times = [-60., 0., 20., 90., 1440.]
    previous_dtype = torch.get_default_dtype()
    error = propagate_sgp4(elements,times)-propagate_dsgp4(elements,times).detach().numpy()
    assert torch.get_default_dtype() == previous_dtype
    assert np.linalg.norm(error[:,:3],axis=1).max() <= 1
    assert np.linalg.norm(error[:,3:],axis=1).max() <= 1e-3
    assert elements.metadata["frame"] == "TEME" and elements.epoch.scale == "utc"


def test_alpha5_and_omm():
    lines = [checksum(line[:2]+"E8493"+line[7:]) for line in (FIXTURE["line1"],FIXTURE["line2"])]
    assert parse_tle(*lines).object_id == "148493"
    omm = parse_omm(FIXTURE["omm"])
    assert omm.object_id == "148493"
    assert np.isfinite(propagate_sgp4(omm,[0,10,20])).all()


def test_errors():
    elements = parse_tle(FIXTURE["line1"],FIXTURE["line2"])
    with pytest.raises(ValueError, match="error 1"):
        propagate_sgp4(elements,[1e8])
    with pytest.raises(ValueError):
        parse_tle("bad", FIXTURE["line2"])
    with pytest.raises(ValueError, match="checksum"):
        parse_tle(FIXTURE["line1"][:-1]+"0", FIXTURE["line2"])
    with pytest.raises(ValueError):
        parse_omm({**FIXTURE["omm"], "REF_FRAME":"GCRF"})
    with pytest.raises(ValueError):
        parse_omm({**FIXTURE["omm"], "ECCENTRICITY":"1.2"})
    with pytest.raises(ValueError, match="near-Earth"):
        parse_omm({**FIXTURE["omm"], "MEAN_MOTION":"1.0027"})
    class FailedSatellite:
        satnum = 148493
        def sgp4_tsince(self, _):
            return 6, (0,0,0), (0,0,0)
    from orbitforecast.dynamics.sgp4_adapter import Elements
    with pytest.raises(ValueError, match="error 6"):
        propagate_sgp4(Elements(FailedSatellite(), "test"),[0])
