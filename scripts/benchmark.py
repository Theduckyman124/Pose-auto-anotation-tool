"""Real image benchmark; optional official COCOeval and matched-person PCK."""
import argparse
import contextlib
import io
import json
from pathlib import Path
import sys
import threading
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import psutil
from backend.core.pipeline import Pipeline
from backend.schemas import Options
from backend.exporters.coco import export_coco

VARIANTS = {
    'hrnet_single': Options(mode='standard',tta=False),
    'hrnet_tta': Options(mode='standard',tta=True),
    'vitpose_single': Options(mode='high_quality',tta=False),
    'vitpose_tta': Options(mode='high_quality',tta=True),
    'ensemble_tta': Options(mode='maximum_quality'),
}

def evaluate(predictions, ground_truth):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    from scipy.optimize import linear_sum_assignment
    gt=COCO(str(ground_truth))
    lookup={image['file_name']:image['id'] for image in gt.dataset['images']}
    exported=export_coco(predictions,'provisional_visible')
    ids={image['id']:lookup[image['file_name']] for image in exported['images']}
    records=[]
    for annotation in exported['annotations']:
        annotation['image_id']=ids[annotation['image_id']]
        annotation['score']=1.0  # Replaced with detector confidence; no cross-model calibration assumed.
        records.append(annotation)
    offset=0
    for prediction in predictions:
        for person in prediction.persons:
            records[offset]['score']=person.detection_confidence
            offset+=1
    metrics={}
    if records:
        dt=gt.loadRes(records)
        evaluator=COCOeval(gt,dt,'keypoints'); evaluator.params.imgIds=list(ids.values())
        evaluator.evaluate(); evaluator.accumulate()
        output=io.StringIO()
        with contextlib.redirect_stdout(output): evaluator.summarize()
        metrics['oks_ap']=float(evaluator.stats[0]); metrics['coco_summary']=output.getvalue()
    else: metrics['oks_ap']=0.0
    # One-to-one bbox IoU matching >= .5. Missed people count as incorrect.
    correct=total=0
    for prediction in predictions:
        anns=[a for a in gt.loadAnns(gt.getAnnIds(imgIds=[lookup[prediction.filename]])) if a.get('num_keypoints',0)>0 and not a.get('iscrowd',0)]
        costs=np.ones((len(anns),len(prediction.persons)))
        for i,a in enumerate(anns):
            x,y,w,h=a['bbox']
            for j,p in enumerate(prediction.persons):
                x1,y1,x2,y2=p.bbox
                intersection=max(0,min(x+w,x2)-max(x,x1))*max(0,min(y+h,y2)-max(y,y1))
                costs[i,j]=1-intersection/max(w*h+(x2-x1)*(y2-y1)-intersection,1)
        matches={i:j for i,j in zip(*linear_sum_assignment(costs)) if costs[i,j]<=.5} if costs.size else {}
        for i,a in enumerate(anns):
            points=np.array(a['keypoints']).reshape(17,3); visible=points[:,2]>0
            total+=int(visible.sum())
            if i not in matches: continue
            pred=prediction.persons[matches[i]].keypoints
            xy=np.array([[p.x if p.x is not None else np.inf,p.y if p.y is not None else np.inf] for p in pred])
            correct+=int(((np.linalg.norm(xy-points[:,:2],axis=1)<=.05*np.hypot(*a['bbox'][2:])) & visible).sum())
    metrics['pck_005_bbox_diagonal']=correct/total if total else None
    metrics['pck_labeled_keypoints']=total
    return metrics

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('images',type=Path)
    parser.add_argument('--variants',nargs='+',choices=VARIANTS,default=list(VARIANTS))
    parser.add_argument('--ground-truth',type=Path)
    parser.add_argument('--review-records',type=Path,help='JSON list: {reviewed_keypoints: int, corrected_keypoints: int}')
    parser.add_argument('--output',type=Path,default=Path('outputs/benchmark.json'))
    args=parser.parse_args()
    if args.review_records and len(args.variants) != 1:
        parser.error('Manual review records require exactly one matching --variants entry')
    files=sorted(p for p in args.images.rglob('*') if p.suffix.lower() in {'.jpg','.jpeg','.png','.webp','.bmp'})
    if not files: parser.error('No real images found')
    report={}
    for name in args.variants:
        pipeline=Pipeline(); options=VARIANTS[name]
        primary,_,ensemble=options.resolved()
        started=time.perf_counter()
        for model in ['yolov8x',primary]+(['hrnet_w48' if primary=='vitpose_h' else 'vitpose_h'] if ensemble else []): pipeline.manager.get(model)
        load_seconds=time.perf_counter()-started
        peak=[0]; stop=threading.Event()
        def sample():
            while not stop.wait(.05): peak[0]=max(peak[0],psutil.Process().memory_info().rss)
        thread=threading.Thread(target=sample,daemon=True); thread.start()
        predictions=[]
        try:
            for file in files:
                prediction=pipeline.predict(file.read_bytes(),file.relative_to(args.images).as_posix(),options)
                predictions.append(prediction)
                print(name,file.name,round(prediction.inference_seconds,3),flush=True)
        finally: stop.set(); thread.join()
        points=[p for result in predictions for person in result.persons for p in person.keypoints]
        finite_conf=[p.confidence for p in points if p.confidence is not None]
        distances=[p.disagreement for p in points if p.disagreement is not None]
        row=dict(load_seconds=load_seconds,total_inference_seconds=sum(p.inference_seconds for p in predictions),
                 peak_rss_bytes=peak[0],persons=sum(p.number_of_persons for p in predictions),
                 mean_confidence=float(np.mean(finite_conf)) if finite_conf else None,
                 mean_disagreement=float(np.mean(distances)) if distances else None,
                 images=[dict(filename=p.filename,seconds=p.inference_seconds,persons=p.number_of_persons) for p in predictions],
                 notice='Confidence is not accuracy. RSS includes process cache; use isolated runs for memory comparison.')
        if args.ground_truth: row.update(evaluate(predictions,args.ground_truth))
        if args.review_records:
            records=json.loads(args.review_records.read_text())
            reviewed=sum(r['reviewed_keypoints'] for r in records)
            corrected=sum(r['corrected_keypoints'] for r in records)
            if not 0<=corrected<=reviewed: raise ValueError('Invalid manual review counts')
            row['manual_correction_rate']=corrected/reviewed if reviewed else None
            row['manual_review_note']='External review records; associate with the matching variant only.'
        report[name]=row
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(report,indent=2,allow_nan=False))
        del pipeline
        import gc
        gc.collect()
