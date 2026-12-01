import numpy as np
import pytest
import torch
from orbitforecast.dynamics.reduced_force import ForceConfig, acceleration, acceleration_terms, propagate_rk4
from orbitforecast.evaluation.rtn import inertial_to_rtn_matrix, to_rtn, from_rtn


def test_force_axes_batch_and_gradcheck():
    r = torch.tensor([[7e6,0.,0.], [0.,0.,7e6]], dtype=torch.float64, requires_grad=True)
    cfg = ForceConfig()
    terms = acceleration_terms(r, cfg)
    assert terms["j2"][0,0] < 0 and terms["j2"][1,2] > 0
    assert torch.equal(acceleration_terms(r, ForceConfig(enable_j2=False))["j2"], torch.zeros_like(r))
    assert torch.autograd.gradcheck(acceleration, (r,), eps=1.0, atol=1e-12, rtol=1e-5)
    assert np.isclose(terms["central"][0,0].item(), -cfg.mu_m3_s2/7e6**2)


def test_rtn_axes_roundtrip_gradient():
    r = torch.tensor([[1.,0,0], [1,2,3]], dtype=torch.float64, requires_grad=True)
    v = torch.tensor([[0.,1,0], [-2,1,4]], dtype=torch.float64, requires_grad=True)
    mat = inertial_to_rtn_matrix(r,v)
    eye = torch.eye(3, dtype=torch.float64)
    torch.testing.assert_close(mat[0], eye, rtol=0, atol=1e-12)
    torch.testing.assert_close(mat@mat.transpose(-1,-2), eye.expand(2,3,3), rtol=0, atol=1e-12)
    torch.testing.assert_close(torch.linalg.det(mat), torch.ones(2,dtype=torch.float64), rtol=0, atol=1e-12)
    a = torch.tensor([[.2,.3,.4], [.6,.8,0]], dtype=torch.float64)
    torch.testing.assert_close(from_rtn(r,v,to_rtn(r,v,a)), a, rtol=0, atol=1e-12)
    to_rtn(r,v,a).sum().backward()
    assert torch.isfinite(r.grad).all() and torch.isfinite(v.grad).all()


def test_invalid_and_rollout_graph():
    r = torch.zeros(3, dtype=torch.float64)
    with pytest.raises(ValueError):
        acceleration(r)
    with pytest.raises(ValueError):
        inertial_to_rtn_matrix(r, r)
    with pytest.raises(ValueError):
        inertial_to_rtn_matrix(torch.ones_like(r), 2*torch.ones_like(r))
    with pytest.raises(ValueError):
        acceleration(torch.ones(3,dtype=torch.float32))
    x = torch.tensor([7e6,0.,0.,0.,7400.,1000.], dtype=torch.float64, requires_grad=True)
    propagate_rk4(x,[0,5,10])[-1].sum().backward()
    assert torch.isfinite(x.grad).all()
    for times in ([1,2], [0,0], [0,-1], [0,float("nan")]):
        with pytest.raises(ValueError):
            propagate_rk4(x,times)
