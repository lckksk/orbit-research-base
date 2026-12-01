"""Float64 SI central gravity and idealized fixed-inertial-z J2."""
from dataclasses import dataclass
import math
import torch


@dataclass(frozen=True)
class ForceConfig:
    mu_m3_s2: float = 3.986004418e14
    radius_m: float = 6378137.0
    j2: float = 1.08262668e-3
    enable_j2: bool = True

    def __post_init__(self):
        if not isinstance(self.enable_j2, bool):
            raise ValueError("enable_j2 must be boolean")
        if not all(math.isfinite(x) for x in (self.mu_m3_s2, self.radius_m, self.j2)):
            raise ValueError("force constants must be finite")
        if self.mu_m3_s2 <= 0 or self.radius_m <= 0 or self.j2 < 0:
            raise ValueError("invalid gravity constants")


def vector64(value, name="vector"):
    if not isinstance(value, torch.Tensor) or value.dtype != torch.float64:
        raise ValueError(f"{name} requires torch.float64")
    if value.ndim < 1 or value.shape[-1] != 3 or not torch.isfinite(value).all():
        raise ValueError(f"{name} requires finite [...,3]")


def acceleration_terms(position_m, config=ForceConfig()):
    vector64(position_m, "position_m")
    r2 = (position_m ** 2).sum(dim=-1, keepdim=True)
    if not torch.isfinite(r2).all() or (r2 <= 0).any():
        raise ValueError("central gravity: zero or unrepresentable radius")
    central = -config.mu_m3_s2 * position_m / r2.pow(1.5)
    q = 5 * position_m[..., 2:3].square() / r2
    shape = torch.cat((q-1, q-1, q-3), dim=-1)
    j2 = 1.5 * config.j2 * config.mu_m3_s2 * config.radius_m**2 * position_m * shape / r2.pow(2.5)
    if not config.enable_j2:
        j2 = torch.zeros_like(central)
    return {"central": central, "j2": j2}


def acceleration(position_m, config=ForceConfig()):
    terms = acceleration_terms(position_m, config)
    return terms["central"] + terms["j2"]


def propagate_rk4(initial_state, elapsed_seconds, *, config=ForceConfig(), step_s=5.0):
    """Differentiable RK4; times are SI elapsed seconds from the given initial epoch.

    Output sampling splits internal steps exactly; no interpolation/extrapolation.
    Time grid is a fixed control input, not a differentiable parameter.
    """
    if not isinstance(initial_state, torch.Tensor) or initial_state.shape != (6,) or initial_state.dtype != torch.float64 or not torch.isfinite(initial_state).all():
        raise ValueError("initial_state must be finite float64 shape (6,)")
    times = torch.as_tensor(elapsed_seconds, dtype=torch.float64)
    if times.ndim != 1 or not times.numel() or not torch.isfinite(times).all() or times[0] != 0 or (times.diff() <= 0).any():
        raise ValueError("elapsed_seconds must start at zero and increase strictly")
    if not math.isfinite(step_s) or step_s <= 0:
        raise ValueError("step_s must be finite positive")
    def derivative(y):
        return torch.cat((y[3:], acceleration(y[:3], config)))
    y, output = initial_state, [initial_state]
    current = 0.0
    for target in times[1:].tolist():
        while current < target:
            h = min(step_s, target-current)
            k1 = derivative(y)
            k2 = derivative(y + h*k1/2)
            k3 = derivative(y + h*k2/2)
            k4 = derivative(y + h*k3)
            y = y + h*(k1+2*k2+2*k3+k4)/6
            current = min(current+h, target)
        output.append(y)
    result = torch.stack(output)
    if not torch.isfinite(result).all():
        raise ValueError("nonfinite RK4 propagation")
    return result
