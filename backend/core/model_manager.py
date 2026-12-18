"""Lazy cache. Pipeline serializes model use, including mutable test_cfg."""
from pathlib import Path
import threading
from backend.config import MODELS, WEIGHTS, THREADS

class ModelUnavailable(RuntimeError):
    pass

class ModelManager:
    def __init__(self):
        self.cache = {}
        self.lock = threading.RLock()

    def checkpoint(self, spec):
        path = WEIGHTS / spec['checkpoint']
        if not path.is_file():
            raise ModelUnavailable(f'Missing {path.name}. Run docker compose run --rm --build model-downloader')
        return path

    def get(self, name):
        with self.lock:
            if name in self.cache: return self.cache[name]
            try:
                spec = MODELS['detector'] if name == 'yolov8x' else MODELS['pose'][name]
                checkpoint = self.checkpoint(spec)
                import torch
                torch.set_num_threads(THREADS)
                if name == 'yolov8x':
                    from ultralytics import YOLO
                    model = YOLO(str(checkpoint))
                    model.model.float().eval()
                else:
                    import mmpose
                    from mmengine.config import Config
                    from mmpose.apis import init_model
                    spec = MODELS['pose'][name]
                    config = Path(mmpose.__file__).parent / '.mim/configs/body_2d_keypoint/topdown_heatmap/coco' / spec['config']
                    cfg = Config.fromfile(str(config))
                    # Complete pose checkpoint supplies backbone; do not fetch training initialization.
                    cfg.model.backbone.init_cfg = None
                    for step in cfg.test_dataloader.dataset.pipeline:
                        if step['type'] == 'GetBBoxCenterScale': step['padding'] = 1.0
                    model = init_model(cfg, str(checkpoint), device='cpu')
                    model.float().eval()
                    if list(model.dataset_meta['keypoint_id2name'].values()) != __import__('backend.schemas', fromlist=['COCO_KEYPOINTS']).COCO_KEYPOINTS:
                        raise ModelUnavailable('Checkpoint dataset is not COCO 17')
                self.cache[name] = model
                return model
            except ModelUnavailable:
                raise
            except Exception as exc:
                raise ModelUnavailable(f'Cannot load {name}: {exc}') from exc

    def status(self):
        return {name: {'loaded': name in self.cache, 'checkpoint_present': (WEIGHTS / spec['checkpoint']).is_file(), **spec}
                for name,spec in {'yolov8x': MODELS['detector'], **MODELS['pose']}.items()}
