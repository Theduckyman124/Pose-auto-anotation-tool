from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from backend.config import system_info
router = APIRouter()

@router.get('/health')
def health():
    return {'status':'ok'}

@router.get('/ready')
def ready(request: Request):
    status = request.app.state.pipeline.manager.status()
    loaded = all(m['loaded'] for m in status.values())
    return JSONResponse({'ready':loaded,'models':status,'detail':'Ready means all default models successfully loaded.'},
                        status_code=200 if loaded else 503)

@router.get('/system/info')
def info():
    return system_info()
