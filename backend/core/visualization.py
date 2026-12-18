import cv2
from backend.schemas import SKELETON

def render(image, prediction, boxes=True, skeleton=True, names=False, confidence=False):
    if (image.shape[1],image.shape[0]) != (prediction.width,prediction.height):
        raise ValueError('Image dimensions do not match prediction')
    output = image.copy()
    for person in prediction.persons:
        if boxes:
            x1,y1,x2,y2 = map(int,person.bbox)
            cv2.rectangle(output,(x1,y1),(x2,y2),(60,200,80),2)
        def valid(p):
            return p.x is not None and p.y is not None and 0 <= p.x < prediction.width and 0 <= p.y < prediction.height
        if skeleton:
            for a,b in SKELETON:
                p,q = person.keypoints[a],person.keypoints[b]
                if valid(p) and valid(q):
                    cv2.line(output,(round(p.x),round(p.y)),(round(q.x),round(q.y)),(230,170,30),2)
        for point in person.keypoints:
            if not valid(point): continue
            xy = (round(point.x),round(point.y))
            cv2.circle(output,xy,4,(40,40,240) if point.needs_review else (60,220,80),-1)
            label = point.name if names else ''
            if confidence: label += f' {point.confidence:.2f}' if point.confidence is not None else ' invalid'
            if label: cv2.putText(output,label,xy,cv2.FONT_HERSHEY_SIMPLEX,0.35,(255,255,255),1,cv2.LINE_AA)
    success,png = cv2.imencode('.png',output)
    if not success: raise ValueError('Failed to encode visualization')
    return png.tobytes()
