"""Explicit-scale closure model, independent initial and Brownian entropy."""
import math
import torch
import torchsde
from torch import nn
from orbitforecast.models.sgp4_residual_sde import BoundSDE, validate, DAY
from orbitforecast.evaluation.rtn import inertial_to_rtn_matrix

ROUTE = "sgp4-nsde-closure-v1"
SEEDS = (4101, 4102)


class ClosureModel(nn.Module):
    def __init__(self, variant, *, scale, rho_init, seed=4101):
        super().__init__()
        if variant not in ("DET", "NSDE") or seed not in SEEDS:
            raise ValueError("fixed variant and paired seed required")
        rho = torch.as_tensor(rho_init, dtype=torch.float64)
        if rho.shape != (3,) or not torch.isfinite(rho).all() or (rho < 1e-4).any():
            raise ValueError("three finite rho initial values >=1e-4 required")
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("explicit positive train-only scale required")
        self.variant, self.seed, self.scale = variant, seed, float(scale)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.initial = nn.Linear(8, 3, dtype=torch.float64)
            self.mean = nn.Sequential(nn.Linear(12, 16, dtype=torch.float64), nn.Tanh(), nn.Linear(16, 3, dtype=torch.float64))
        nn.init.zeros_(self.initial.weight)
        nn.init.zeros_(self.initial.bias)
        nn.init.zeros_(self.mean[-1].weight)
        nn.init.zeros_(self.mean[-1].bias)
        # The strict floor remains positive even when the supplied initial value is the floor.
        raw_rho = torch.log(torch.expm1((rho - 1e-4).clamp_min(1e-12)))
        sigma = (math.sqrt(2) * rho).clamp(.01, 1.9)
        raw_sigma = torch.log((sigma - 1e-4) / (2 - sigma))
        self.raw_rho = nn.Parameter(raw_rho, requires_grad=variant == "NSDE")
        self.raw = nn.Parameter(raw_sigma, requires_grad=variant == "NSDE")
        self.register_buffer("rho_initial", rho.clone())

    def shared_parameters(self):
        return list(self.initial.parameters()) + list(self.mean.parameters())

    def rho(self):
        return torch.nn.functional.softplus(self.raw_rho) + 1e-4

    def sigma(self):
        if self.variant == "DET":
            return torch.zeros_like(self.raw)
        return 1e-4 + (2 - 1e-4) * self.raw.sigmoid()


def entropy(seed, stream=0, draw=0, *, role="brownian"):
    if seed not in SEEDS or stream not in (0, 1) or type(draw) is not int or not 0 <= draw < 100000:
        raise ValueError("fixed paired seed/stream and bounded draw required")
    if role not in ("brownian", "initial", "gaussian"):
        raise ValueError("unknown entropy role")
    return seed * 10000000 + stream * 1000000 + ("brownian", "initial", "gaussian").index(role) * 100000 + draw


def initial_noise(inputs, members, seed, stream=0, draw=0):
    h, _, _ = validate(inputs)
    generator = torch.Generator(device=h.device).manual_seed(entropy(seed, stream, draw, role="initial"))
    return torch.randn((len(h) * members, 3), generator=generator, dtype=h.dtype, device=h.device)


def brownian(inputs, members, seed, stream=0, draw=0):
    h, t, _ = validate(inputs)
    return torchsde.BrownianInterval(t0=0., t1=float(t[-1] / DAY), size=(len(h) * members, 3), dtype=h.dtype,
        device=h.device, entropy=entropy(seed, stream, draw), levy_area_approximation="space-time")


def position_map(inputs, z, scale):
    _, _, p = validate(inputs)
    q = inertial_to_rtn_matrix(p[..., :3], p[..., 3:]).detach()
    return p[..., :3].unsqueeze(2) + (q.transpose(-1, -2).unsqueeze(2) @ (scale * z).unsqueeze(-1)).squeeze(-1)


def rollout(model, inputs, *, members=16, dt_s=180., seed=4101, stream=0, draw=0, bm=None, epsilon=None):
    h, t, _ = validate(inputs)
    if torchsde.__version__ != "0.2.6" or type(members) is not int or members < 1 or dt_s not in (180., 90.):
        raise ValueError("torchsde0.2.6, positive members and frozen integration step required")
    if model.variant == "DET":
        members = 1
    z = model.initial(h).repeat_interleave(members, 0)
    if model.variant == "NSDE":
        epsilon = initial_noise(inputs, members, seed, stream, draw) if epsilon is None else epsilon
        if epsilon.shape != z.shape or epsilon.dtype != z.dtype or epsilon.device != z.device or not torch.isfinite(epsilon).all():
            raise ValueError("matching finite initial epsilon required")
        z = z + model.rho() * epsilon
    sde = BoundSDE(model, h.repeat_interleave(members, 0))
    bm = brownian(inputs, members, seed, stream, draw) if bm is None else bm
    u = t / DAY
    first = torchsde.sdeint(sde, z, u[:2], bm=bm, method="srk", dt=dt_s / DAY, adaptive=False)
    if len(u) > 2:
        rest = torchsde.sdeint(sde, first[-1], u[1:], bm=bm, method="srk", dt=dt_s / DAY, adaptive=False)
        z = torch.cat((first, rest[1:]), 0)
    else:
        z = first
    z = z.reshape(len(t), len(h), members, 3)
    positions = position_map(inputs, z[1:], model.scale)
    if not torch.isfinite(positions).all():
        raise FloatingPointError("nonfinite closure positions")
    return dict(z=z, positions=positions, members=members, times_s=t[1:])
