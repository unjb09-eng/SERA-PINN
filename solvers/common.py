import os

os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import hashlib
import json
import sys
import time
import uuid
from datetime import datetime, timezone, timedelta
from pathlib import Path
import numpy as np
import torch

from fp32_checks import configure_tf32

ROOT = Path(__file__).resolve().parents[1]


def stamp():
    return datetime.now(timezone(timedelta(hours=9))).isoformat()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def replace_retry(temp, path):
    for attempt in range(30):
        try:
            os.replace(temp, path)
            return
        except PermissionError:
            if attempt == 29:
                raise
            time.sleep(0.05)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    temp.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    replace_retry(temp, path)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def model_hash(model):
    digest = hashlib.sha256()
    for k, v in model.state_dict().items():
        digest.update(k.encode())
        digest.update(v.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def precision(device):
    tf32 = configure_tf32(torch)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    torch.set_default_dtype(torch.float32)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    env = dict(
        torch=torch.__version__,
        numpy=np.__version__,
        python=sys.version,
        pid=os.getpid(),
        device=device,
        dtype=str(torch.get_default_dtype()),
        NVIDIA_TF32_OVERRIDE=os.environ["NVIDIA_TF32_OVERRIDE"],
        tf32=tf32,
        deterministic=torch.are_deterministic_algorithms_enabled(),
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
    )
    if device == "cuda":
        assert torch.version.cuda is not None and torch.cuda.device_count() == 1
        prop = torch.cuda.get_device_properties(0)
        env.update(
            gpu_name=prop.name,
            cuda=torch.version.cuda,
            total_memory=prop.total_memory,
            visible_gpu_count=1,
        )
    return env


def diff(y, x, create_graph=True):
    return torch.autograd.grad(
        y, x, torch.ones_like(y), create_graph=create_graph, retain_graph=True
    )[0]


def tensor(array, device, grad=False):
    return torch.tensor(
        np.asarray(array), dtype=torch.float32, device=device, requires_grad=grad
    )
