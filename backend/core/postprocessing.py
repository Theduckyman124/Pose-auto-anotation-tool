import numpy as np
from backend.schemas import COCO_KEYPOINTS, Keypoint, RawPoint

def finite(value):
    return float(value) if np.isfinite(value) else None

def raw_points(points):
    return [RawPoint(x=finite(x), y=finite(y), confidence=finite(c)) for x,y,c in points]

def finalize(points, width, height, threshold, distances=None, disagreement=None):
    output = []
    for i,(x,y,c) in enumerate(points):
        reasons = []
        if not np.isfinite([x,y,c]).all(): reasons.append('non_finite')
        if np.isfinite([x,y]).all() and not (0 <= x < width and 0 <= y < height): reasons.append('outside_image')
        if not np.isfinite(c) or c < threshold: reasons.append('low_confidence')
        if disagreement is not None and disagreement[i]: reasons.append('model_disagreement')
        output.append(Keypoint(name=COCO_KEYPOINTS[i], x=finite(x), y=finite(y), confidence=finite(c),
                               needs_review=bool(reasons), reasons=reasons,
                               disagreement=finite(distances[i]) if distances is not None else None))
    return output
