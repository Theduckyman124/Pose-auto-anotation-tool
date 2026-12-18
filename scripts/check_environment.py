import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.config import system_info
print(json.dumps(system_info(),indent=2))
if '--load' in sys.argv:
    from backend.core.model_manager import ModelManager
    manager = ModelManager()
    for name in manager.status():
        model = manager.get(name)
        print(f'{name}: loaded on CPU')
