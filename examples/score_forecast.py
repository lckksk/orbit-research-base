"""Small arithmetic example using synthetic positions in one SI frame."""
import json
import numpy as np
from orbitforecast.evaluation.ensemble_scores import empirical_energy_score

observed = np.array([1.0, 2.0, 3.0], dtype=np.float64)
members = np.array([[0.0, 2.0, 3.0], [2.0, 2.0, 3.0]], dtype=np.float64)
center = members.mean(axis=0)
print(json.dumps({
    "example": "synthetic arithmetic check",
    "center_position_error_m": float(np.linalg.norm(center - observed)),
    "empirical_energy_score_m": empirical_energy_score(members, observed),
}, indent=2))
