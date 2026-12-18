from fastapi import APIRouter, Request
router = APIRouter()

@router.get('/models')
def models(request: Request):
    return request.app.state.pipeline.manager.status()
