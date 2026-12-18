import numpy as np
from backend.config import SETTINGS

def detect(model, image, options):
    results = model.predict(source=image, device='cpu', half=False, classes=[0],
                            conf=options.detection_confidence, iou=options.nms_threshold,
                            imgsz=options.detector_resolution, max_det=SETTINGS['max_people'], verbose=False)
    boxes = results[0].boxes
    if boxes is None: return np.empty((0,5), dtype=np.float32)
    return np.column_stack((boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy()))
