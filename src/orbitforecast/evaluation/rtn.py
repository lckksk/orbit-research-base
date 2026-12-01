"""RTN rotation: rows are R, T, N; column vectors map inertial -> RTN."""
import torch
from orbitforecast.dynamics.reduced_force import vector64


def inertial_to_rtn_matrix(position_m, velocity_m_s):
    vector64(position_m, "position_m")
    vector64(velocity_m_s, "velocity_m_s")
    if position_m.shape != velocity_m_s.shape:
        raise ValueError("r/v shapes must match")
    rnorm = torch.linalg.vector_norm(position_m, dim=-1, keepdim=True)
    h = torch.linalg.cross(position_m, velocity_m_s, dim=-1)
    hnorm = torch.linalg.vector_norm(h, dim=-1, keepdim=True)
    scale = rnorm * torch.linalg.vector_norm(velocity_m_s, dim=-1, keepdim=True)
    if (rnorm == 0).any() or (hnorm <= 1e-14*scale).any():
        raise ValueError("RTN undefined for zero position or degenerate angular momentum")
    radial, normal = position_m/rnorm, h/hnorm
    transverse = torch.linalg.cross(normal, radial, dim=-1)
    return torch.stack((radial, transverse, normal), dim=-2)


def to_rtn(position_m, velocity_m_s, vector):
    vector64(vector)
    return (inertial_to_rtn_matrix(position_m, velocity_m_s) @ vector.unsqueeze(-1)).squeeze(-1)


def from_rtn(position_m, velocity_m_s, vector):
    vector64(vector)
    return (inertial_to_rtn_matrix(position_m, velocity_m_s).transpose(-1,-2) @ vector.unsqueeze(-1)).squeeze(-1)
