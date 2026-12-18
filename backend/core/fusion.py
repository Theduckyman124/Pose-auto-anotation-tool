import numpy as np

def fuse(primary, secondary, box, threshold, strategy='primary'):
    """No cross-model confidence weighting without calibration."""
    result = primary.copy()
    scale = max(float(np.hypot(box[2]-box[0], box[3]-box[1])), 1.0)
    distances = np.linalg.norm(primary[:, :2]-secondary[:, :2], axis=1) / scale
    valid = np.isfinite(primary).all(axis=1) & np.isfinite(secondary).all(axis=1)
    review = ~valid | (distances > threshold)
    if strategy == 'mean_on_agreement':
        agreed = valid & ~review
        result[agreed, :2] = (primary[agreed, :2] + secondary[agreed, :2])/2
    return result, distances, review
