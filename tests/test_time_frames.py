import socket
import erfa
import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import CartesianRepresentation, CartesianDifferential, GCRS, TEME, ITRS
from astropy.time import Time
from astropy.utils import iers
from orbitforecast.infrastructure.time_frames import TimeFrames, check_status


@pytest.fixture(scope="module")
def frames():
    return TimeFrames()


@pytest.mark.parametrize("status", [iers.FROM_IERS_B, iers.FROM_IERS_A])
@pytest.mark.parametrize("quantity", ["UT1-UTC", "polar_motion"])
def test_final_statuses(status,quantity):
    check_status(status, quantity=quantity, allow_prediction=False)


@pytest.mark.parametrize("quantity", ["UT1-UTC", "polar_motion"])
def test_prediction_and_out_of_range_status(quantity):
    check_status(iers.FROM_IERS_A_PREDICTION, quantity=quantity, allow_prediction=True)
    with pytest.raises(ValueError):
        check_status(iers.FROM_IERS_A_PREDICTION, quantity=quantity, allow_prediction=False)
    for status in (iers.TIME_BEFORE_IERS_RANGE, iers.TIME_BEYOND_IERS_RANGE, 999):
        with pytest.raises(ValueError):
            check_status(status, quantity=quantity, allow_prediction=True)


def test_offline_times_leapsecond_restore(frames, monkeypatch):
    def no_network(*args, **kwargs):
        raise AssertionError("network access prohibited")
    monkeypatch.setattr(socket, "create_connection", no_network)
    old = erfa.leap_seconds.get().copy()
    old_expiry = erfa.leap_seconds.expires
    old_download = iers.conf.auto_download
    t = frames.time("2016-12-31T23:59:59",format="isot",scale="utc")
    end = frames.time("2017-01-01T00:00:00",format="isot",scale="utc")
    leap = frames.time("2016-12-31T23:59:60",format="isot",scale="utc")
    assert abs(frames.elapsed_seconds(end,t)-2) <= 1e-8
    assert abs(frames.elapsed_seconds(leap,t)-1) <= 1e-8
    for scale in ("utc","tai","tt","ut1","tdb"):
        assert abs(frames.elapsed_seconds(frames.convert(t,scale=scale),t)) <= 1e-8
    assert frames.convert(end,scale="tai").isot == "2017-01-01T00:00:37.000"
    assert frames.convert(end,scale="tt").isot == "2017-01-01T00:01:09.184"
    np.testing.assert_array_equal(erfa.leap_seconds.get(), old)
    assert erfa.leap_seconds.expires == old_expiry
    assert iers.conf.auto_download == old_download
    assert len(frames.manifest["iers"]["sha256"]) == 64
    assert len(frames.manifest["leap_seconds"]["sha256"]) == 64


def test_real_table_bounds_and_predictions(frames):
    lo,hi = u.Quantity(frames.table["MJD"]).to_value(u.day)[[0,-1]]
    permissive = TimeFrames(allow_prediction=True)
    # The first table row has no earlier bracketing row; official status remains
    # authoritative at this exact endpoint. Test success or explicit rejection.
    for mjd in (lo, lo+1, hi-1, hi):
        t = Time(mjd,format="mjd",scale="utc")
        with permissive.context():
            _,ut = permissive.table.ut1_utc(t,return_status=True)
            _,_,pm = permissive.table.pm_xy(t,return_status=True)
        if ut < 0 or pm < 0:
            with pytest.raises(ValueError):
                permissive.check_eop(t)
        else:
            permissive.check_eop(t)
    for mjd in (lo-1e-5, hi+1e-5):
        with pytest.raises(ValueError,match="range"):
            permissive.check_eop(Time(mjd,format="mjd",scale="utc"))
    for column in ("UT1Flag", "PolPMFlag"):
        indices = np.flatnonzero(np.asarray(frames.table[column]) == "P")
        assert len(indices) > 2
        t = Time(frames.table["MJD"][indices[len(indices)//2]].to_value(u.day),format="mjd",scale="utc")
        with pytest.raises(ValueError,match="status"):
            frames.check_eop(t)
        permissive.check_eop(t)


@pytest.mark.parametrize("channel", ["ut1", "polar_motion"])
def test_quality_channels_cannot_mask_each_other(frames, monkeypatch, channel):
    t = frames.time("2024-02-29T12:00:00",format="isot",scale="utc")
    baseline = frames.check_eop(t)
    assert baseline["ut1_status"] == iers.FROM_IERS_B
    assert baseline["polar_motion_status"] == iers.FROM_IERS_B
    method = "ut1_utc" if channel == "ut1" else "pm_xy"
    original = getattr(frames.table,method)
    def predictive(*args, **kwargs):
        values = original(*args, **kwargs)
        if kwargs.get("return_status"):
            return (*values[:-1],iers.FROM_IERS_A_PREDICTION)
        return values
    monkeypatch.setattr(frames.table,method,predictive)
    with pytest.raises(ValueError,match="UT1-UTC" if channel=="ut1" else "polar_motion"):
        frames.check_eop(t)


def test_teme_itrs_vector_and_official_interface(frames):
    t = frames.time(["2024-02-29T12:00:00", "2024-03-01T12:00:00"],format="isot",scale="utc")
    r = np.array([[7000.,100.,200.], [-2000,6000,3000]])*u.km
    v = np.array([[0.,6.,4.], [-7.,-1.,2.]])*u.km/u.s
    a,b = frames.transform(r,v,t,source="TEME",target="ITRS")
    rr,vv = frames.transform(a,b,t,source="ITRS",target="TEME")
    assert np.linalg.norm((rr-r).to_value(u.m),axis=1).max() <= 1e-5
    assert np.linalg.norm((vv-v).to_value(u.m/u.s),axis=1).max() <= 1e-8
    with frames.context():
        rep = CartesianRepresentation(r.T,differentials=CartesianDifferential(v.T))
        official = TEME(rep,obstime=t).transform_to(ITRS(obstime=t))
        assert "s" in official.cartesian.differentials
        assert (official.obstime == t).all()
        np.testing.assert_allclose(a.value,official.cartesian.xyz.to_value(u.m).T,rtol=0,atol=1e-8)
    scalar = frames.transform(r[0],v[0],t[0],source="TEME",target="ITRS")
    np.testing.assert_allclose(scalar[0].value,a[0].value,rtol=0,atol=1e-8)


def test_gcrs_velocity_differential_matches_official_interface(frames, monkeypatch):
    monkeypatch.setattr(socket, "create_connection", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("network prohibited")))
    old_table = iers.earth_orientation_table._value
    epoch = frames.time("2024-02-29T12:34:56", format="isot", scale="utc")
    position = np.asarray([6378137.0, 0.0, 0.0]) * u.m
    velocity = np.zeros(3) * (u.m / u.s)
    transformed_r, transformed_v = frames.transform(
        position, velocity, epoch, source="ITRS", target="GCRS"
    )
    with frames.context():
        representation = CartesianRepresentation(
            position, differentials=CartesianDifferential(velocity)
        )
        official = ITRS(representation, obstime=epoch).transform_to(GCRS(obstime=epoch))
    np.testing.assert_allclose(transformed_r, official.cartesian.xyz.to(u.m), rtol=0, atol=1e-7 * u.m)
    np.testing.assert_allclose(
        transformed_v,
        official.cartesian.differentials["s"].d_xyz.to(u.m / u.s),
        rtol=0,
        atol=1e-7 * u.m / u.s,
    )
    assert 400.0 <= np.linalg.norm(transformed_v.to_value(u.m / u.s)) <= 500.0
    assert iers.earth_orientation_table._value is old_table


def test_no_foreign_ut1_cache(frames):
    t = frames.time("2024-02-29T12:00:00",format="isot",scale="utc")
    reference = frames.convert(t,scale="ut1")
    foreign_table = frames.table.copy()
    foreign_table["UT1_UTC"] += 10.0*u.s
    with iers.earth_orientation_table.set(foreign_table):
        _ = t.ut1  # Populate both offset and scale cache from another real table.
    actual = frames.convert(t,scale="ut1")
    assert abs((actual-reference).to_value(u.s)) < 1e-8


def test_bad_inputs_and_restore_on_failure(frames):
    old_table = iers.earth_orientation_table._value
    with pytest.raises(ValueError):
        frames.convert(Time("1900-01-01",format="iso",scale="utc"),scale="ut1")
    assert iers.earth_orientation_table._value is old_table
    with pytest.raises(ValueError):
        frames.time(1,format="jd",scale="tcb")
    with pytest.raises(ValueError):
        frames.transform(np.ones(3),np.ones(3),frames.time("2024-01-01",format="iso",scale="utc"),source="TEME",target="ITRS")
