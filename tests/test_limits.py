import io
import zipfile
import pytest
from backend.config import SETTINGS
from backend.core.model_manager import ModelManager, ModelUnavailable
from backend.core.preprocessing import validate_zip_member


def test_no_implicit_model_download(tmp_path, monkeypatch):
    import backend.core.model_manager as module
    monkeypatch.setattr(module,'WEIGHTS',tmp_path)
    with pytest.raises(ModelUnavailable, match='Missing'):
        ModelManager().get('vitpose_h')
    assert not list(tmp_path.iterdir())


def test_not_ready_without_models(client, monkeypatch):
    from backend.main import app
    monkeypatch.setattr(app.state.pipeline.manager,'status',lambda: {'vitpose_h':{'loaded':False,'checkpoint_present':False}})
    assert client.get('/ready').status_code == 503
    assert client.get('/health').status_code == 200


def test_file_limit(client,image_bytes,monkeypatch):
    monkeypatch.setitem(SETTINGS,'max_file_mb',.000001)
    assert client.post('/predict', files={'file':('image.png',image_bytes)}).status_code==413


def test_batch_count_limit(client,image_bytes,monkeypatch):
    monkeypatch.setitem(SETTINGS,'max_batch_images',1)
    response=client.post('/predict/batch',files=[('files',('a.png',image_bytes)),('files',('b.png',image_bytes))])
    assert response.status_code==413


def test_total_batch_limit(client,image_bytes,monkeypatch):
    monkeypatch.setitem(SETTINGS,'max_batch_mb',(len(image_bytes)*1.5)/1024**2)
    response=client.post('/predict/batch',files=[('files',('a.png',image_bytes)),('files',('b.png',image_bytes))])
    assert response.status_code==413


def test_content_length_limit(client):
    response=client.post('/predict',content=b'x',headers={'content-length':str(400*1024**2)})
    assert response.status_code==413


def test_symlink_and_windows_paths():
    member=zipfile.ZipInfo('link.png'); member.external_attr=0o120777 << 16
    with pytest.raises(ValueError): validate_zip_member(member)
    for name in ('C:\\image.png','..\\image.png','/image.png'):
        with pytest.raises(ValueError): validate_zip_member(zipfile.ZipInfo(name))


def test_corrupt_zip_does_not_abort_batch(client,image_bytes):
    response=client.post('/predict/batch',files=[('files',('bad.zip',b'bad')),('files',('good.png',image_bytes))])
    results=response.json()['results']
    assert results[0]['error'] and results[1]['prediction']
