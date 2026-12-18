"""Optional offline Streamlit flow smoke tests; no model or network access."""
import io
import sys
from pathlib import Path
from types import SimpleNamespace
import pytest
pytest.importorskip('streamlit')
from streamlit.testing.v1 import AppTest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'frontend'))
import api_client
from backend.schemas import ExportRequest, Prediction
from backend.exporters.yolo import export_archive
from backend.core.preprocessing import decode_image
from backend.core.visualization import render


def test_ui_review_and_export(monkeypatch,prediction,image_bytes):
    monkeypatch.setattr(api_client,'get',lambda path: {'status':'ok'})
    def post(path,**kwargs):
        if path=='/visualize':
            parsed=Prediction.model_validate_json(kwargs['data']['prediction'])
            data=render(decode_image(image_bytes),parsed)
        else:
            request=ExportRequest(**kwargs['json'])
            data=export_archive(request.predictions,request.visibility_policy,path.rsplit('/',1)[-1])
        return SimpleNamespace(content=data)
    monkeypatch.setattr(api_client,'post',post)
    source=io.BytesIO(image_bytes); source.name='image.png'
    app=AppTest.from_file('frontend/app.py')
    app.session_state['results']=[dict(filename='image.png',prediction=prediction.model_dump(),source_index=0,member_index=None)]
    app.session_state['source_uploads']=[source]
    app.run(timeout=15)
    assert not app.exception
    button=next(button for button in app.button if button.label=='Prepare annotation downloads')
    button.click().run(timeout=15)
    assert not app.exception
    assert len(app.session_state['export_bundle'])==5
    assert len(app.session_state['export_bundle'][-1])>0
