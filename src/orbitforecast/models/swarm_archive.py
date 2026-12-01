"""One63-column, one-day DET/NSDE route, retaining accepted numerical primitives."""

import torch
import torchsde
from torch import nn

from orbitforecast.evaluation.rtn import inertial_to_rtn_matrix
from orbitforecast.models import sgp4_closure as old


DAY = 86400.0


def validate(inputs):
    if set(inputs) != {"context", "times", "p_future_si"}:
        raise ValueError("input-only context/times/SGP4 state keys required")
    h, times, p = (inputs[key] for key in ("context", "times", "p_future_si"))
    if h.ndim != 2 or h.shape[1] != 63 or times.ndim != 1 or len(times) < 2 or p.shape != (len(times) - 1, len(h), 6):
        raise ValueError("context[B,63], times[T], P[T-1,B,6] required")
    if times[0] != 0 or times[-1] > DAY or not torch.all(times[1:] > times[:-1]):
        raise ValueError("actual one-day clock required")
    if any(value.dtype != torch.float64 or value.device != h.device or not torch.isfinite(value).all() for value in (h, times, p)):
        raise ValueError("finite same-device float64 inputs required")
    return h, times, p


class ArchiveModel(old.ClosureModel):
    def __init__(self, variant, *, scale, rho_init, seed=4101):
        super().__init__(variant, scale=scale, rho_init=rho_init, seed=seed)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.initial = nn.Linear(63, 3, dtype=torch.float64)
            self.mean = nn.Sequential(nn.Linear(67, 16, dtype=torch.float64), nn.Tanh(), nn.Linear(16, 3, dtype=torch.float64))
        nn.init.zeros_(self.initial.weight)
        nn.init.zeros_(self.initial.bias)
        nn.init.zeros_(self.mean[-1].weight)
        nn.init.zeros_(self.mean[-1].bias)
        self.slope = nn.Parameter(torch.zeros(3, dtype=torch.float64), requires_grad=variant == "NSDE")

    def sigma(self, u=0.0):
        if self.variant == "DET":
            return torch.zeros_like(self.raw)
        return 1e-4 + (2 - 1e-4) * torch.sigmoid(self.raw + self.slope * u)


class BoundSDE(nn.Module):
    noise_type = "diagonal"
    sde_type = "ito"

    def __init__(self, model, context):
        super().__init__()
        self.model, self.context = model, context

    def f(self, u, z):
        return self.model.mean(torch.cat((self.context, z, u.expand(len(z), 1)), dim=-1)) - z

    def g(self, u, z):
        return self.model.sigma(u).expand_as(z)


def brownian(inputs, members, seed, stream=0, draw=0):
    h, times, _ = validate(inputs)
    return torchsde.BrownianInterval(t0=0.0, t1=float(times[-1] / DAY), size=(len(h) * members, 3), dtype=h.dtype, device=h.device, entropy=old.entropy(seed, stream, draw, role="brownian"), levy_area_approximation="space-time")


def initial_noise(inputs, members, seed, stream=0, draw=0):
    h, _, _ = validate(inputs)
    generator = torch.Generator(device=h.device).manual_seed(old.entropy(seed, stream, draw, role="initial"))
    return torch.randn((len(h) * members, 3), generator=generator, dtype=h.dtype, device=h.device)


def rollout(model, inputs, *, members=16, dt_s=180.0, seed=4101, stream=0, draw=0, bm=None, epsilon=None):
    h, times, p = validate(inputs)
    if torchsde.__version__ != "0.2.6" or type(members) is not int or members < 1 or dt_s not in (180.0, 90.0):
        raise ValueError("frozen torchsde/SRK/step and positive members required")
    members = 1 if model.variant == "DET" else members
    z0 = model.initial(h).repeat_interleave(members, 0)
    if model.variant == "NSDE":
        epsilon = initial_noise(inputs, members, seed, stream, draw) if epsilon is None else epsilon
        if epsilon.shape != z0.shape or epsilon.dtype != z0.dtype or epsilon.device != z0.device or not torch.isfinite(epsilon).all():
            raise ValueError("matching finite initial noise required")
        z0 = z0 + model.rho() * epsilon
    bm = brownian(inputs, members, seed, stream, draw) if bm is None else bm
    sde = BoundSDE(model, h.repeat_interleave(members, 0))
    u = times / DAY
    first = torchsde.sdeint(sde, z0, u[:2], bm=bm, method="srk", dt=dt_s / DAY, adaptive=False)
    if len(u) > 2:
        rest = torchsde.sdeint(sde, first[-1], u[1:], bm=bm, method="srk", dt=dt_s / DAY, adaptive=False)
        z = torch.cat((first, rest[1:]), dim=0)
    else:
        z = first
    z = z.reshape(len(times), len(h), members, 3)
    q = inertial_to_rtn_matrix(p[..., :3], p[..., 3:]).detach()
    positions = p[..., :3].unsqueeze(2) + (q.transpose(-1, -2).unsqueeze(2) @ (model.scale * z[1:]).unsqueeze(-1)).squeeze(-1)
    if not torch.isfinite(positions).all():
        raise FloatingPointError("nonfinite archive prediction")
    return {"z": z, "positions": positions, "members": members, "times_s": times[1:]}
