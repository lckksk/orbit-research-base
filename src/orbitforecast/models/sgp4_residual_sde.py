"""Route-v2: dimensionless, day-clock position residual; fixed P stays external."""
import copy
import math
import torch
import torchsde
from torch import nn
from orbitforecast.evaluation.rtn import inertial_to_rtn_matrix

DAY = 86400.
SCALE = 757.9137422690932


class ResidualModel(nn.Module):
    def __init__(self, variant="NSDE", seed=4101):
        super().__init__()
        if variant not in {"DET", "NSDE"}: raise ValueError("unknown residual variant")
        self.variant = variant
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.initial = nn.Linear(8, 3, dtype=torch.float64)
            self.mean = nn.Sequential(nn.Linear(12,16,dtype=torch.float64), nn.Tanh(), nn.Linear(16,3,dtype=torch.float64))
        raw=torch.full((3,), math.log((.1-.0001)/(2.-.1)), dtype=torch.float64)
        if variant=="NSDE": self.raw=nn.Parameter(raw)
        else:self.register_buffer("raw",raw)

    def sigma(self):
        return .0001 + (2.-.0001)*self.raw.sigmoid() if self.variant=="NSDE" else torch.zeros_like(self.raw)

    def shared_parameters(self):
        return list(self.initial.parameters()) + list(self.mean.parameters())

    def zero_diagnostic(self):
        result=copy.deepcopy(self); result.variant="NSDE-Z"; return result


class BoundSDE(nn.Module):
    noise_type="diagonal"
    sde_type="ito"
    def __init__(self, model, context, zero=False):
        super().__init__(); self.model=model; self.context=context; self.zero=zero

    def f(self,u,z):
        x=torch.cat((self.context,z,(u/7).expand(len(z),1)),dim=-1)
        return self.model.mean(x)-z

    def g(self,u,z):
        return torch.zeros_like(z) if self.zero or self.model.variant!="NSDE" else self.model.sigma().expand_as(z)


def validate(inputs):
    h,t,p=(inputs[k] for k in ("context","times","p_future_si"))
    if h.ndim!=2 or h.shape[1]!=8 or t.ndim!=1 or len(t)<2 or p.shape!=(len(t)-1,len(h),6): raise ValueError("context[B,8], times[T], P[T-1,B,6] required")
    if t[0]!=0 or not torch.all(t[1:]>t[:-1]) or t[-1]>604800: raise ValueError("actual increasing seven-day grid required")
    if any(x.dtype!=torch.float64 or x.device!=h.device or not torch.isfinite(x).all() for x in (h,t,p)): raise ValueError("finite shared-device float64 required")
    return h,t,p


def entropy(seed, stream=0, draw=0):
    if seed not in (4101,4102) or stream not in (0,1) or not isinstance(draw,int) or not 0<=draw<100000: raise ValueError("fixed seed, stream and draw required")
    return seed*1000000+stream*100000+draw


def brownian(inputs,members,seed,stream=0,draw=0):
    h,t,_=validate(inputs)
    return torchsde.BrownianInterval(t0=0.,t1=float(t[-1]/DAY),size=(len(h)*members,3),dtype=h.dtype,device=h.device,entropy=entropy(seed,stream,draw),levy_area_approximation="space-time")


def rollout(model,inputs,*,members=16,dt_s=180.,seed=4101,stream=0,draw=0,bm=None,zero=False):
    h,t,p=validate(inputs)
    if torchsde.__version__!="0.2.6": raise RuntimeError("requires torchsde 0.2.6")
    if members<1 or not isinstance(members,int) or dt_s not in (180.,90.): raise ValueError("fixed members/step required")
    if model.variant!="NSDE" or zero: members=1
    z=model.initial(h).repeat_interleave(members,0)
    h=h.repeat_interleave(members,0); sde=BoundSDE(model,h,zero)
    bm=brownian(inputs,members,seed,stream,draw) if bm is None else bm
    u=t/DAY
    # End the non-aligned first lead exactly; retain global time/state/Brownian.
    first=torchsde.sdeint(sde,z,u[:2],bm=bm,method="srk",dt=dt_s/DAY,adaptive=False)
    if len(u)>2:
        rest=torchsde.sdeint(sde,first[-1],u[1:],bm=bm,method="srk",dt=dt_s/DAY,adaptive=False)
        z=torch.cat((first,rest[1:]),0)
    else: z=first
    z=z.reshape(len(t),len(inputs["context"]),members,3)
    q=inertial_to_rtn_matrix(p[...,:3],p[...,3:]).detach()
    positions=p[...,:3,None].transpose(-1,-2)+(q.transpose(-1,-2).unsqueeze(2)@(SCALE*z[1:]).unsqueeze(-1)).squeeze(-1)
    if not torch.isfinite(positions).all(): raise FloatingPointError("nonfinite residual path")
    return dict(z=z,positions=positions,members=members,times_s=t[1:])
