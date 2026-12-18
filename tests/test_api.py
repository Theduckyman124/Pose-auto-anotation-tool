import io
import zipfile
import numpy as np
from backend.schemas import Options

def test_health(client):
    assert client.get('/health').status_code==200
    assert client.get('/ready').status_code==200
    assert client.get('/system/info').json()['device']=='cpu'
    assert client.get('/models').status_code==200

def test_predict(client,image_bytes):
    response=client.post('/predict',files={'file':('image.png',image_bytes)})
    assert response.status_code==200,response.text
    result=response.json()
    assert result['number_of_persons']==2
    assert len(result['persons'][0]['keypoints'])==17
    assert result['persons'][0]['keypoints'][9]['needs_review']
    assert result['persons'][0]['raw_predictions']['vitpose_h'][0]['x']==60

def test_bad_options_and_image(client):
    assert client.post('/predict',files={'file':('bad.png',b'bad')}).status_code==422
    assert client.post('/predict',files={'file':('bad.png',b'bad')},data={'mode':'unknown'}).status_code==422
    assert client.post('/predict',files={'file':('bad.png',b'bad')},data={'bbox_padding':-1}).status_code==422

def test_empty_detection(test_pipeline,image_bytes,monkeypatch):
    import backend.core.pipeline as module
    monkeypatch.setattr(module,'detect',lambda *args:np.empty((0,5)))
    result=test_pipeline.predict(image_bytes,'empty.png',Options())
    assert result.persons==[] and result.number_of_persons==0

def test_batch_partial_failure(client,image_bytes):
    response=client.post('/predict/batch',files=[('files',('good.png',image_bytes)),('files',('bad.png',b'bad'))])
    assert response.status_code==200
    results=response.json()['results']
    assert results[0]['prediction'] and results[1]['error']

def test_zip_safety(client,image_bytes):
    output=io.BytesIO()
    with zipfile.ZipFile(output,'w') as archive:
        archive.writestr('nested/image.png',image_bytes)
        archive.writestr('../outside.png',image_bytes)
        archive.writestr('/absolute.png',image_bytes)
    response=client.post('/predict/batch',files={'files':('batch.zip',output.getvalue())})
    assert response.status_code==200,response.text
    results=response.json()['results']
    assert results[0]['prediction'] and results[1]['error'] and results[2]['error']

def test_zip_bomb(client):
    output=io.BytesIO()
    with zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED) as archive: archive.writestr('bomb.png',b'0'*1000000)
    result=client.post('/predict/batch',files={'files':('batch.zip',output.getvalue())}).json()
    assert 'ratio' in result['results'][0]['error']

def test_export_and_visualize(client,image_bytes,prediction):
    for format in ('coco','yolo'):
        response=client.post('/export/'+format,json={'predictions':[prediction.model_dump()]})
        assert response.status_code==200
        assert zipfile.is_zipfile(io.BytesIO(response.content))
    response=client.post('/visualize',files={'file':('image.png',image_bytes)},data={'prediction':prediction.model_dump_json()})
    assert response.status_code==200 and response.content.startswith(b'\x89PNG')

def test_model_error(client,monkeypatch):
    from backend.main import app
    from backend.core.model_manager import ModelUnavailable
    def fail(*args): raise ModelUnavailable('missing checkpoint')
    monkeypatch.setattr(app.state.pipeline,'predict',fail)
    assert client.post('/predict',files={'file':('x.png',b'x')}).status_code==503


def test_duplicate_filenames_keep_source_identity(client,image_bytes):
    response=client.post('/predict/batch',files=[('files',('image.png',image_bytes)),('files',('image.png',image_bytes))])
    assert [r['source_index'] for r in response.json()['results']]==[0,1]
