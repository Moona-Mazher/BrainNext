"""Record the actual remote dependencies needed for this release."""
import hashlib
import importlib.metadata as md
import inspect
import json
from pathlib import Path
import torch
from nnunetv2.nets.vision_lstm import ViLBlock
from brainnext import BrainNext

p=Path(inspect.getfile(ViLBlock))
result={"torch":torch.__version__,"cuda_or_rocm_available":torch.cuda.is_available(),
        "vision_lstm_sha256":hashlib.sha256(p.read_bytes()).hexdigest()}
for name in ["nnunetv2","dynamic-network-architectures","numpy","safetensors","huggingface-hub","nibabel"]:
    try: result[name]=md.version(name)
    except md.PackageNotFoundError: result[name]="unknown"
print(json.dumps(result,indent=2))
