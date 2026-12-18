import numpy as np
import pytest
from backend.schemas import COCO_KEYPOINTS, FLIP_IDX
from backend.core.tta import unflip_keypoints
from backend.core.preprocessing import padded_box, decode_image, InvalidImage
from backend.core.fusion import fuse
from backend.core.postprocessing import finalize
from backend.exporters.coco import xyxy_to_xywh

def test_order():
    assert len(COCO_KEYPOINTS)==17
    assert COCO_KEYPOINTS[9:11]==['left_wrist','right_wrist']
    assert COCO_KEYPOINTS[-2:]==['left_ankle','right_ankle']

def test_flip_coordinates_and_identity():
    points=np.arange(51,dtype=float).reshape(17,3)
    flipped=unflip_keypoints(points,200)
    assert flipped[1,0]==199-points[2,0]
    assert flipped[1,1]==points[2,1]
    assert flipped[1,2]==points[2,2]
    np.testing.assert_allclose(unflip_keypoints(flipped,200),points)
    assert [FLIP_IDX[i] for i in FLIP_IDX]==list(range(17))

def test_boxes():
    assert xyxy_to_xywh([10,20,30,50])==[10,20,20,30]
    np.testing.assert_allclose(padded_box([10,20,30,60],.5,100,100),[5,10,35,70])
    np.testing.assert_allclose(padded_box([0,0,100,100],.5,100,100),[0,0,100,100])

def test_fusion():
    primary=np.tile([10.,20.,.8],(17,1)); secondary=primary.copy()
    secondary[0,:2]+=1; secondary[1,0]+=50
    output,distances,review=fuse(primary,secondary,[0,0,100,100],.05)
    np.testing.assert_equal(output,primary)
    assert review[1] and not review[0]
    averaged,_,_=fuse(primary,secondary,[0,0,100,100],.05,'mean_on_agreement')
    np.testing.assert_equal(averaged[0],[10.5,20.5,.8])
    np.testing.assert_equal(averaged[1],primary[1])
    assert distances[1]==pytest.approx(50/np.hypot(100,100))

def test_invalid_preserved():
    points=np.tile([10.,20.,.8],(17,1))
    points[0,0]=np.nan; points[1,1]=1000; points[2,2]=.01
    result=finalize(points,100,100,.3)
    assert len(result)==17 and result[0].x is None
    assert result[1].y==1000 and 'outside_image' in result[1].reasons
    assert result[2].needs_review

def test_invalid_image():
    with pytest.raises(InvalidImage): decode_image(b'not an image')

def test_exif_orientation():
    import io
    from PIL import Image
    output=io.BytesIO(); image=Image.new('RGB',(60,100))
    exif=image.getexif(); exif[274]=6
    image.save(output,format='JPEG',exif=exif)
    assert decode_image(output.getvalue()).shape[:2]==(60,100)
