from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import Response
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool
from backend.schemas import ExportRequest, Prediction
from backend.config import SETTINGS
from backend.exporters.yolo import export_archive
from backend.core.preprocessing import decode_image, InvalidImage
from backend.core.visualization import render
from backend.api.predict import read_limited
router = APIRouter()

@router.post('/export/coco')
def coco(request: ExportRequest):
    return Response(export_archive(request.predictions,request.visibility_policy,'coco'),media_type='application/zip',
                    headers={'Content-Disposition':'attachment; filename="coco_annotations.zip"'})

@router.post('/export/yolo')
def yolo(request: ExportRequest):
    return Response(export_archive(request.predictions,request.visibility_policy,'yolo'),media_type='application/zip',
                    headers={'Content-Disposition':'attachment; filename="yolo_pose.zip"'})

@router.post('/visualize')
async def visualize(file: UploadFile = File(...), prediction: str = Form(...), boxes: bool = Form(True),
                    skeleton: bool = Form(True), names: bool = Form(False), confidence: bool = Form(False)):
    try:
        result = Prediction.model_validate_json(prediction)
        data = await read_limited(file, SETTINGS['max_file_mb']*1024**2)
        image = await run_in_threadpool(decode_image,data)
        png = await run_in_threadpool(render,image,result,boxes,skeleton,names,confidence)
        return Response(png,media_type='image/png')
    except (ValidationError,InvalidImage,ValueError) as exc:
        raise HTTPException(422,str(exc)) from exc
    finally: await file.close()
