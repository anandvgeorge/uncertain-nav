import numpy as np
from dataclasses import dataclass
from typing import TypeAlias

Pose: TypeAlias = tuple[np.ndarray, np.ndarray]  # (R, t)

@dataclass
class IterationResult:
    pose: Pose
    cost: float
    residuals: np.ndarray
    step_norm: float
    

@dataclass
class EstimationResult:
    pose: Pose
    covariance: np.ndarray
    residuals: np.ndarray
    jacobian: np.ndarray
    history: list[IterationResult]
    converged: bool
    iterations: int
    