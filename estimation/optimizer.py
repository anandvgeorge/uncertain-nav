import numpy as np

def gauss_newton_step(
    jacobian: np.ndarray,
    residual: np.ndarray
) -> np.ndarray:
    """
    Perform a single Gauss-Newton optimization step."""
    
    dx, _, _, _ = np.linalg.lstsq(jacobian, -residual, rcond=None) # solving `J * dx = -r`

    return dx
