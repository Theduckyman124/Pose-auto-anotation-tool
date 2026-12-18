import json
import logging
import zlib
import zipfile
from pathlib import Path
from typing import Annotated
from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool
from backend.config import SETTINGS
from backend.schemas import Options, Prediction, BatchResponse, BatchItem
from backend.core.preprocessing import InvalidImage, validate_zip_member
from backend.core.model_manager import ModelUnavailable
router = APIRouter()
logger = logging.getLogger(__name__)

async def options_form(
    mode: str = Form('maximum_quality'), detector_model: str = Form('yolov8x'), pose_model: str | None = Form(None),
    detection_confidence: float = Form(SETTINGS['detection_confidence']), keypoint_confidence: float = Form(SETTINGS['keypoint_confidence']),
    bbox_padding: float = Form(SETTINGS['bbox_padding']), tta: bool | None = Form(None), fusion: bool | None = Form(None),
    fusion_threshold: float = Form(SETTINGS['fusion_threshold']), fusion_strategy: str = Form('primary'),
    nms_threshold: float = Form(SETTINGS['nms_threshold']), detector_resolution: int = Form(SETTINGS['detector_resolution']),
) -> Options:
    try:
        return Options(**locals())
    except ValidationError as exc:
        raise HTTPException(422, json.loads(exc.json())) from exc

OptionsForm = Annotated[Options, Depends(options_form)]

def safe_filename(name):
    return Path((name or 'image').replace('\\','/')).name

async def read_limited(file, limit):
    limit = int(limit)
    chunks, size = [],0
    while chunk := await file.read(min(1024**2, limit + 1 - size)):
        size += len(chunk)
        if size > limit: raise HTTPException(413,'Upload exceeds size limit')
        chunks.append(chunk)
    return b''.join(chunks)

async def infer(request, data, filename, options):
    try:
        result = await run_in_threadpool(request.app.state.pipeline.predict, data, filename, options)
        logger.info('Prediction file=%r people=%d seconds=%.3f', filename, result.number_of_persons, result.inference_seconds)
        return result
    except InvalidImage as exc: raise HTTPException(422,str(exc)) from exc
    except ModelUnavailable as exc: raise HTTPException(503,str(exc)) from exc
    except Exception as exc:
        logger.exception('Inference failed for %r',filename)
        raise HTTPException(500,'Inference failed; check backend logs') from exc

@router.post('/predict', response_model=Prediction)
async def predict(request: Request, options: OptionsForm, file: UploadFile = File(...)):
    async with request.app.state.inference_gate:
        try:
            data = await read_limited(file, SETTINGS['max_file_mb']*1024**2)
            return await infer(request,data,safe_filename(file.filename),options)
        finally: await file.close()

@router.post('/predict/batch', response_model=BatchResponse)
async def batch(request: Request, options: OptionsForm, files: list[UploadFile] = File(...)):
    results = []
    count,total = 0,0
    async with request.app.state.inference_gate:
        try:
            if len(files) > SETTINGS['max_batch_images']:
                raise HTTPException(413,'Too many uploaded files')
            for source_index,upload in enumerate(files):
                name = safe_filename(upload.filename)
                if name.lower().endswith('.zip'):
                    # ZIP stays on UploadFile's spooled temporary file; never extract paths.
                    await upload.seek(0)
                    try:
                        archive = await run_in_threadpool(zipfile.ZipFile, upload.file)
                        with archive:
                            members = [(i,m) for i,m in enumerate(archive.infolist()) if not m.is_dir()]
                            if count+len(members) > SETTINGS['max_batch_images']: raise HTTPException(413,'Too many batch members')
                            for member_index,member in members:
                                count += 1
                                total += member.file_size
                                if total > SETTINGS['max_batch_mb']*1024**2: raise HTTPException(413,'Batch expanded size exceeds limit')
                                try:
                                    validate_zip_member(member)
                                    data = await run_in_threadpool(archive.read, member)
                                    prediction = await infer(request,data,member.filename,options)
                                    results.append(BatchItem(filename=member.filename,source_index=source_index,member_index=member_index,prediction=prediction))
                                except (ValueError,zipfile.BadZipFile,RuntimeError,HTTPException,zlib.error,EOFError,NotImplementedError) as exc:
                                    results.append(BatchItem(filename=member.filename,source_index=source_index,member_index=member_index,error=str(exc.detail if isinstance(exc,HTTPException) else exc)))
                    except zipfile.BadZipFile:
                        results.append(BatchItem(filename=name,source_index=source_index,error='Invalid ZIP archive'))
                else:
                    count += 1
                    if count > SETTINGS['max_batch_images']: raise HTTPException(413,'Too many batch images')
                    try:
                        data = await read_limited(upload, SETTINGS['max_file_mb']*1024**2)
                    except HTTPException as exc:
                        results.append(BatchItem(filename=name,source_index=source_index,error=str(exc.detail)))
                        continue
                    total += len(data)
                    if total > SETTINGS['max_batch_mb']*1024**2:
                        raise HTTPException(413,'Batch exceeds size limit')
                    try:
                        prediction = await infer(request,data,name,options)
                        results.append(BatchItem(filename=name,source_index=source_index,prediction=prediction))
                    except HTTPException as exc:
                        results.append(BatchItem(filename=name,source_index=source_index,error=str(exc.detail)))
            return BatchResponse(results=results)
        finally:
            for upload in files: await upload.close()
