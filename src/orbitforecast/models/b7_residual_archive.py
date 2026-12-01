"""Fixed B7 position mapping over the accepted archive closure dynamics."""
import math
import torch
import torchsde
from orbitforecast.evaluation.rtn import inertial_to_rtn_matrix
from orbitforecast.models.swarm_archive import ArchiveModel, validate, initial_noise as _noise, rollout as _rollout
from orbitforecast.models.sgp4_closure import entropy


class QuantizedBrownian:
    """Use the underlying zero-interval contract after tolerance collapse."""
    def __init__(self,interval,endpoint):
        self.interval=interval
        self.endpoint=endpoint

    def __getattr__(self,name):
        return getattr(self.interval,name)

    def __call__(self,ta,tb=None,return_U=False,return_A=False):
        if tb is not None:
            left,right=float(ta),float(tb)
            if 0<=left<=right<=self.endpoint and round(left,8)==round(right,8):
                ta=tb=round(left,8)
        return self.interval(ta,tb,return_U=return_U,return_A=return_A)


def legacy(inputs):
    if set(inputs) != {"context", "times", "base_si", "axes_si"}:
        raise ValueError("input-only context/times/B7 cache keys required")
    base, axes = inputs["base_si"], inputs["axes_si"]
    if base.shape != axes.shape or not torch.isfinite(base).all():
        raise ValueError("matching finite B7 base/axis caches required")
    return {"context":inputs["context"], "times":inputs["times"], "p_future_si":axes}


def brownian(inputs, members, seed, stream=0, draw=0):
    h,times,_=validate(legacy(inputs))
    # Cached coarse predictions are compared with later fine predictions.
    # A halfway tree makes a recreated path independent of query order.
    endpoint=math.ceil(float(times[-1]/86400)*1e8)/1e8
    interval=torchsde.BrownianInterval(t0=0.,t1=endpoint,size=(len(h)*members,3),dtype=h.dtype,device=h.device,entropy=entropy(seed,stream,draw,role="brownian"),levy_area_approximation="space-time",tol=1e-8,halfway_tree=True)
    return QuantizedBrownian(interval,endpoint)


def initial_noise(inputs, *args, **kwargs):
    return _noise(legacy(inputs), *args, **kwargs)


def rollout(model, inputs, **kwargs):
    if model.variant=="NSDE" and kwargs.get("bm") is None:
        kwargs["bm"]=brownian(inputs,kwargs.get("members",16),kwargs.get("seed",4101),kwargs.get("stream",0),kwargs.get("draw",0))
    result = _rollout(model, legacy(inputs), **kwargs)
    axis = inputs["axes_si"]
    q = inertial_to_rtn_matrix(axis[..., :3], axis[..., 3:]).detach()
    result["positions"] = inputs["base_si"][..., :3].unsqueeze(2) + (
        q.transpose(-1,-2).unsqueeze(2) @ (model.scale*result["z"][1:]).unsqueeze(-1)).squeeze(-1)
    return result
