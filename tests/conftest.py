import io
import numpy as np
import pytest
from PIL import Image
from fastapi.testclient import TestClient
from backend.schemas import Options
from backend.core.pipeline import Pipeline

@pytest.fixture
def image_bytes():
    output=io.BytesIO()
    Image.new('RGB',(120,160),(90,120,150)).save(output,format='PNG')
    return output.getvalue()

@pytest.fixture
def test_pipeline(monkeypatch):
    # Test doubles only: production has no simulated model or fallback.
    import backend.core.pipeline as module
    class Manager:
        def get(self,name): return name
        def status(self): return {'test': {'loaded':True,'checkpoint_present':True}}
    monkeypatch.setattr(module,'detect',lambda *args:np.array([[10,10,100,150,.9],[30,20,110,140,.8]]))
    def pose(model,image,box,tta):
        points=np.tile([60.,80.,.8],(17,1))
        if model=='hrnet_w48': points[9,0]+=30
        return points
    monkeypatch.setattr(module,'estimate',pose)
    return Pipeline(Manager())

@pytest.fixture
def prediction(test_pipeline,image_bytes):
    return test_pipeline.predict(image_bytes,'image.png',Options())

@pytest.fixture
def client(test_pipeline,monkeypatch):
    from backend.main import app
    monkeypatch.setenv('PRELOAD_MODELS','0')
    monkeypatch.setattr(app.state,'pipeline',test_pipeline)
    with TestClient(app) as client: yield client
