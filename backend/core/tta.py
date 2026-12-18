"""Reference coordinate transform. Runtime uses MMPose heatmap flip test once."""
import numpy as np
from backend.schemas import FLIP_IDX

def unflip_keypoints(points: np.ndarray, width: int) -> np.ndarray:
    result = np.asarray(points).copy()[FLIP_IDX]
    result[:, 0] = width - 1 - result[:, 0]
    return result
