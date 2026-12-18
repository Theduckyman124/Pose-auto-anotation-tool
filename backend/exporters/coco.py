from backend.schemas import COCO_KEYPOINTS, SKELETON

VISIBILITY = {'unlabeled': 0, 'provisional_visible': 2, 'provisional_occluded': 1}

def xyxy_to_xywh(box):
    x1,y1,x2,y2 = box
    return [x1,y1,x2-x1,y2-y1]

def export_point(point, prediction, policy):
    # Invalid coordinates remain in raw metadata, never clamped into a plausible label.
    if point.x is None or point.y is None or not (0 <= point.x < prediction.width and 0 <= point.y < prediction.height):
        return [0,0,0]
    visibility = VISIBILITY[policy]
    return [point.x,point.y,visibility] if visibility else [0,0,0]

def export_coco(predictions, policy):
    images, annotations = [], []
    for image_id,prediction in enumerate(predictions, 1):
        images.append(dict(id=image_id, file_name=prediction.filename, width=prediction.width, height=prediction.height))
        for person in prediction.persons:
            points = [export_point(p, prediction, policy) for p in person.keypoints]
            bbox = xyxy_to_xywh(person.bbox)
            annotations.append(dict(id=len(annotations)+1, image_id=image_id, category_id=1,
                bbox=bbox, area=bbox[2]*bbox[3], iscrowd=0, num_keypoints=sum(p[2]>0 for p in points),
                keypoints=[value for p in points for value in p]))
    return dict(images=images, annotations=annotations,
                categories=[dict(id=1, name='person', supercategory='person', keypoints=COCO_KEYPOINTS,
                                 skeleton=[[a+1,b+1] for a,b in SKELETON])])
