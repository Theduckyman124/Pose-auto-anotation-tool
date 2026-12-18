"""Configuration and conservative CPU resource discovery."""
import os
from pathlib import Path
import psutil
import yaml

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = yaml.safe_load((ROOT / 'configs/settings.yaml').read_text())
MODELS = yaml.safe_load((ROOT / 'configs/models.yaml').read_text())
WEIGHTS = Path(os.getenv('WEIGHTS_DIR', str(ROOT / 'weights')))

def cpu_budget() -> int:
    available = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count() or 1
    quota = Path('/sys/fs/cgroup/cpu.max')
    if quota.exists():
        value, period = quota.read_text().split()
        if value != 'max':
            available = min(available, max(1, int(value) // int(period)))
    return max(1, min(available, psutil.cpu_count(logical=False) or available))

THREADS = max(1, min(int(os.getenv('CPU_THREADS', '0')) or cpu_budget(), cpu_budget()))
for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[name] = str(THREADS)

def system_info() -> dict:
    import platform
    return dict(os=platform.platform(), python=platform.python_version(),
                logical_cpus=os.cpu_count(), physical_cpus=psutil.cpu_count(logical=False),
                cpu_budget=cpu_budget(), threads=THREADS,
                ram_total=psutil.virtual_memory().total, ram_available=psutil.virtual_memory().available,
                device='cpu', precision='float32')
