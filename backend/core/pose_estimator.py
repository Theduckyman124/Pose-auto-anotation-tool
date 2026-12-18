import numpy as np

def estimate(model, image, box, tta):
    """Full-resolution BGR input; official affine decode restores original coordinates."""
    import torch
    from mmpose.apis import inference_topdown
    model.test_cfg['flip_test'] = tta
    with torch.inference_mode():
        result = inference_topdown(model, image, bboxes=np.asarray([box]), bbox_format='xyxy')[0].pred_instances
    points = np.column_stack((result.keypoints[0], result.keypoint_scores[0]))
    if points.shape != (17,3): raise ValueError(f'Expected (17,3), received {points.shape}')
    return points.astype(np.float32)
