import threading
import time
import numpy as np
from backend.config import MODELS, SETTINGS
from backend.schemas import Person, Prediction
from backend.core.model_manager import ModelManager
from backend.core.preprocessing import decode_image, padded_box
from backend.core.detector import detect
from backend.core.pose_estimator import estimate
from backend.core.fusion import fuse
from backend.core.postprocessing import finalize, raw_points

class Pipeline:
    def __init__(self, manager=None):
        self.manager = manager or ModelManager()
        self.lock = threading.Lock()

    def predict(self, data, filename, options):
        with self.lock:
            start = time.perf_counter()
            image = decode_image(data)
            height,width = image.shape[:2]
            primary,tta,ensemble = options.resolved()
            secondary = 'hrnet_w48' if primary == 'vitpose_h' else 'vitpose_h'
            detections = detect(self.manager.get('yolov8x'), image, options)
            people, warnings = [], ['Preliminary annotations: visibility has not been human verified.',
                                     'Coordinates use EXIF-oriented image dimensions.']
            if len(detections) >= SETTINGS['max_people']: warnings.append('Detection limit reached; inspect for missing people.')
            for row in detections:
                if not np.isfinite(row).all():
                    warnings.append('Skipped non-finite detector result'); continue
                box = padded_box(row[:4], 0, width, height)
                if box[2] <= box[0] or box[3] <= box[1]: continue
                crop_box = padded_box(box, options.bbox_padding, width, height)
                first = estimate(self.manager.get(primary), image, crop_box, tta)
                raw = {primary: raw_points(first)}
                final, distances, disagreement = first, None, None
                if ensemble:
                    second = estimate(self.manager.get(secondary), image, crop_box, tta)
                    raw[secondary] = raw_points(second)
                    final,distances,disagreement = fuse(first, second, box, options.fusion_threshold, options.fusion_strategy)
                keypoints = finalize(final, width, height, options.keypoint_confidence, distances, disagreement)
                people.append(Person(bbox=tuple(box), detection_confidence=float(row[4]), keypoints=keypoints,
                                     raw_predictions=raw, needs_review=any(k.needs_review for k in keypoints)))
            return Prediction(filename=filename, width=width, height=height, mode=options.mode,
                model_information=dict(detector=MODELS['detector'], primary=primary,
                    pose={n: MODELS['pose'][n] for n in ([primary,secondary] if ensemble else [primary])},
                    tta=tta, fusion=ensemble, fusion_strategy=options.fusion_strategy, options=options.model_dump(),
                    device='cpu', precision='float32'), persons=people, number_of_persons=len(people),
                inference_seconds=time.perf_counter()-start, warnings=warnings)
