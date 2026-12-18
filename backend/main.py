"""One worker, one model cache and one bounded CPU inference stream."""
import asyncio
import logging
import os
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool
from backend.core.pipeline import Pipeline
from backend.api import health, models, predict, export
from backend.config import SETTINGS
logging.basicConfig(level=os.getenv('LOG_LEVEL','INFO'))

class BodyLimit:
    """Limit aggregate request body, including chunked multipart uploads."""
    def __init__(self,app): self.app = app
    async def __call__(self,scope,receive,send):
        if scope['type'] != 'http': return await self.app(scope,receive,send)
        limit = (SETTINGS['max_batch_mb']+2)*1024**2
        from starlette.responses import JSONResponse
        headers = dict(scope.get('headers', []))
        try:
            length = int(headers.get(b'content-length', b'0'))
        except ValueError:
            return await JSONResponse({'detail':'Invalid Content-Length'},status_code=400)(scope,receive,send)
        if length > limit:
            return await JSONResponse({'detail':'Request body exceeds limit'},status_code=413)(scope,receive,send)
        size = 0
        from starlette.exceptions import HTTPException
        async def bounded_receive():
            nonlocal size
            message = await receive()
            size += len(message.get('body',b''))
            if size > limit: raise HTTPException(413,'Request body exceeds limit')
            return message
        await self.app(scope,bounded_receive,send)

@asynccontextmanager
async def lifespan(app):
    if os.getenv('PRELOAD_MODELS','0') == '1':
        for name in ('yolov8x','hrnet_w48','vitpose_h'):
            await run_in_threadpool(app.state.pipeline.manager.get,name)
    yield

app = FastAPI(title='CPU Pose Auto-Annotation', version='1.0.0', lifespan=lifespan)
app.state.pipeline = Pipeline()
app.state.inference_gate = asyncio.Semaphore(1)
app.add_middleware(BodyLimit)
app.add_middleware(CORSMiddleware, allow_origins=[s for s in os.getenv('CORS_ORIGINS','').split(',') if s],
                   allow_methods=['GET','POST'],allow_headers=['Content-Type'])
for router in (health.router,models.router,predict.router,export.router): app.include_router(router)
