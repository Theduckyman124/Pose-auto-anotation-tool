import io
import json
import zipfile
import yaml
from backend.exporters.coco import export_coco
from backend.exporters.yolo import yolo_lines, export_archive
from backend.schemas import FLIP_IDX

def test_coco(prediction):
    result=export_coco([prediction],'provisional_visible')
    assert len(result['annotations'])==2
    first=result['annotations'][0]
    assert first['bbox']==[10,10,90,140]
    assert len(first['keypoints'])==51 and first['num_keypoints']==17
    prediction.persons[0].keypoints[0].confidence=.001
    assert export_coco([prediction],'provisional_visible')['annotations'][0]['keypoints'][2]==2
    assert export_coco([prediction],'unlabeled')['annotations'][0]['num_keypoints']==0

def test_yolo(prediction):
    lines=yolo_lines(prediction,'provisional_visible').splitlines()
    assert len(lines)==2
    for line in lines:
        values=list(map(float,line.split()))
        assert len(values)==56
        assert all(0<=v<=1 for v in values[1:5])
        assert all(0<=values[i]<=1 for i in range(5,56) if (i-5)%3!=2)
    prediction.persons[0].keypoints[0].x=-10
    assert list(map(float,yolo_lines(prediction,'provisional_visible').splitlines()[0].split()))[5:8]==[0,0,0]

def test_archive_metadata_and_collisions(prediction):
    with zipfile.ZipFile(io.BytesIO(export_archive([prediction,prediction],'provisional_visible','yolo'))) as archive:
        assert len(set(archive.namelist()))==len(archive.namelist())
        assert yaml.safe_load(archive.read('dataset.yaml'))['flip_idx']==FLIP_IDX
        assert json.loads(archive.read('metadata.json'))['provisional']
