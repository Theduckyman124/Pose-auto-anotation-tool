import io
import json
import zipfile
from pathlib import Path
import yaml
from backend.schemas import FLIP_IDX
from backend.exporters.coco import export_point, export_coco

def yolo_lines(prediction, policy):
    lines = []
    for person in prediction.persons:
        x1,y1,x2,y2 = person.bbox
        values = [0, (x1+x2)/2/prediction.width, (y1+y2)/2/prediction.height,
                  (x2-x1)/prediction.width, (y2-y1)/prediction.height]
        for point in person.keypoints:
            x,y,v = export_point(point, prediction, policy)
            values.extend([x/prediction.width, y/prediction.height, v])
        lines.append(' '.join(f'{value:.8g}' for value in values))
    return '\n'.join(lines) + ('\n' if lines else '')

def export_archive(predictions, policy, format):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as archive:
        manifest = []
        if format == 'coco':
            archive.writestr('annotations.json', json.dumps(export_coco(predictions, policy), allow_nan=False))
        else:
            for i,prediction in enumerate(predictions,1):
                # Prefix prevents collisions, paths in user filenames are never used.
                stem = Path(prediction.filename.replace('\\','/')).stem
                stem = ''.join(c if c.isalnum() or c in '-_' else '_' for c in stem)[:100] or 'image'
                name = f'{i:06d}_{stem}'
                archive.writestr(f'labels/{name}.txt', yolo_lines(prediction, policy))
                manifest.append(dict(source=prediction.filename, image_stem=name, label=f'labels/{name}.txt'))
            archive.writestr('dataset.yaml', yaml.safe_dump(dict(path='.', train='images/train', val='images/val',
                         kpt_shape=[17,3], names={0:'person'}, flip_idx=FLIP_IDX)))
            archive.writestr('manifest.json', json.dumps(manifest))
        archive.writestr('metadata.json', json.dumps(dict(provisional=True, visibility_policy=policy,
             notice='Visibility is an explicit export policy, not inferred ground truth. Review labels before training.',
             predictions=[p.model_dump() for p in predictions]), allow_nan=False))
        archive.writestr('README.txt', 'Preliminary labels. Review every annotation. Images must use EXIF-oriented pixels.\n'
                          'YOLO: rename corresponding images using manifest.json, place them and matching labels in train/val subdirectories.\n')
    return buffer.getvalue()
