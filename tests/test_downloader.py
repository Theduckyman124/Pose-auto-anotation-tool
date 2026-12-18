"""Download logic tested with in-memory HTTP responses; no network."""
import json
import pytest
from scripts import download_models as module

class Response:
    def __init__(self,data,status=200,headers=None):
        self.data=data
        self.status_code=status
        self.headers=headers or {'content-length':str(len(data))}
    def __enter__(self): return self
    def __exit__(self,*args): pass
    def raise_for_status(self): pass
    def iter_content(self,size): yield self.data

@pytest.mark.parametrize('resume_supported',[True,False])
def test_resume_and_cached_no_network(tmp_path,monkeypatch,resume_supported):
    monkeypatch.setattr(module,'WEIGHTS',tmp_path)
    data=b'a'*(1024**2)
    partial=tmp_path/'test.pth.part'; partial.write_bytes(data[:100])
    calls=[]
    def get(url,**kwargs):
        calls.append(kwargs)
        assert kwargs['headers']['Range']=='bytes=100-'
        if resume_supported:
            return Response(data[100:],206,{'Content-Range':f'bytes 100-{len(data)-1}/{len(data)}'})
        return Response(data)
    monkeypatch.setattr(module.requests,'get',get)
    spec={'checkpoint':'test.pth','url':'https://example.invalid/test.pth'}
    module.download('test',spec)
    assert (tmp_path/'test.pth').read_bytes()==data
    assert json.loads((tmp_path/'test.pth.json').read_text())['bytes']==len(data)
    module.download('test',spec)
    assert len(calls)==1


def test_incomplete_checkpoint_not_promoted(tmp_path,monkeypatch):
    monkeypatch.setattr(module,'WEIGHTS',tmp_path)
    monkeypatch.setattr(module.requests,'get',lambda *a,**k:Response(b'partial',headers={'content-length':'10000000'}))
    with pytest.raises(RuntimeError,match='Incomplete'):
        module.download('test',{'checkpoint':'test.pth','url':'https://example.invalid/test.pth'})
    assert not (tmp_path/'test.pth').exists()
    assert (tmp_path/'test.pth.part').read_bytes()==b'partial'
