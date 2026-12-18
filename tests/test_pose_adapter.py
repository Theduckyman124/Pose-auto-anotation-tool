"""Contract checks without importing/downloading actual model dependencies."""
import sys
from contextlib import nullcontext
from types import ModuleType, SimpleNamespace
import numpy as np
from backend.core.pose_estimator import estimate


def test_original_coordinates_and_single_official_tta(monkeypatch):
    torch=ModuleType('torch'); torch.inference_mode=nullcontext
    api=ModuleType('mmpose.apis')
    image=np.zeros((300,500,3),dtype=np.uint8)
    box=np.array([200,100,450,290],dtype=np.float32)
    decoded=np.tile([320.,200.],(17,1))
    calls=[]
    def inference(model,source,bboxes,bbox_format):
        assert source is image
        assert bbox_format=='xyxy'
        np.testing.assert_equal(bboxes[0],box)
        calls.append(model.test_cfg['flip_test'])
        return [SimpleNamespace(pred_instances=SimpleNamespace(keypoints=decoded[None],keypoint_scores=np.ones((1,17))))]
    api.inference_topdown=inference
    monkeypatch.setitem(sys.modules,'torch',torch)
    monkeypatch.setitem(sys.modules,'mmpose.apis',api)
    model=SimpleNamespace(test_cfg={})
    points=estimate(model,image,box,True)
    np.testing.assert_equal(points[:,:2],decoded)
    estimate(model,image,box,False)
    assert calls==[True,False]  # No extra manual flip inference, no stale TTA flag.
