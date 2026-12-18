import os
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

API_URL = os.getenv('API_URL','http://localhost:8000').rstrip('/')

def session():
    client = requests.Session()
    client.mount('http://',HTTPAdapter(max_retries=Retry(total=3,backoff_factor=1,allowed_methods=['GET'])))
    return client

def get(path):
    response = session().get(API_URL+path,timeout=(10,30))
    response.raise_for_status()
    return response.json()

def post(path, **kwargs):
    response = session().post(API_URL+path,timeout=(10,7200),**kwargs)
    if not response.ok:
        raise RuntimeError(f'API {response.status_code}: {response.text[:1000]}')
    return response
