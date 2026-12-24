"""BrainNext's recovered B-RAPIDD encoder and task-head definitions."""
from copy import deepcopy
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .uxlstmbot import UXlstmBot

CONFIG = {
    "architecture": "BrainNext-UXlstmBot",
    "format_version": 1,
    "input_channels": 1,
    "input_size": [96, 96, 96],
    "features_per_stage": [32, 64, 128, 256, 320, 320],
    "kernel_sizes": [[1,3,3], [1,3,3], [3,3,3], [3,3,3], [3,3,3], [3,3,3]],
    "strides": [[1,1,1], [1,2,2], [1,2,2], [2,2,2], [2,2,2], [1,2,2]],
    "n_conv_per_stage": [2,2,2,2,2,2],
    "n_conv_per_stage_decoder": [2,2,2,2,2],
    "effective_encoder_blocks": [2,2,2,1,1,1],
    "feature_dim": 320,
    "normalization": "InstanceNorm3d",
    "preprocessing": {"intensity": "minmax_0_1", "resize": [128,128,128], "crop": [96,96,96]},
}

def build_original_network():
    """Fresh original network; constructor changes stage lists in place."""
    c = deepcopy(CONFIG)
    return UXlstmBot(
        input_channels=c["input_channels"], n_stages=6,
        features_per_stage=c["features_per_stage"], conv_op=nn.Conv3d,
        kernel_sizes=c["kernel_sizes"], strides=c["strides"],
        n_conv_per_stage=c["n_conv_per_stage"], num_classes=1,
        n_conv_per_stage_decoder=c["n_conv_per_stage_decoder"],
        norm_op=nn.InstanceNorm3d, norm_op_kwargs={"eps": 1e-5, "affine": True},
        nonlin=nn.LeakyReLU, nonlin_kwargs={"inplace": True},
        deep_supervision=False,
    )

class BrainNext(nn.Module):
    """Encoder + xLSTM bottleneck only; no decoder or private task head."""
    feature_dim = 320

    def __init__(self):
        super().__init__()
        network = build_original_network()
        self.encoder = network.encoder
        self.xlstm = network.xlstm

    def forward_features(self, x):
        if x.ndim != 5 or x.shape[1] != 1:
            raise ValueError("Expected a single-channel tensor [B,1,D,H,W]")
        if any(s < 32 or s % d for s,d in zip(x.shape[2:], (4,32,32))):
            raise ValueError("Spatial axes must be >=32 and divisible by (4,32,32)")
        skips = self.encoder(x)
        return self.xlstm(skips[-1])

    def forward(self, x):
        return F.adaptive_avg_pool3d(self.forward_features(x), 1).flatten(1)

    @classmethod
    def from_pretrained(cls, source, *, revision=None, device="cpu"):
        from safetensors.torch import load_file
        source = Path(source)
        if source.is_dir():
            config_path, weights_path = source/"config.json", source/"model.safetensors"
        else:
            from huggingface_hub import hf_hub_download
            config_path = hf_hub_download(str(source), "config.json", revision=revision)
            weights_path = hf_hub_download(str(source), "model.safetensors", revision=revision)
        with open(config_path) as f:
            config = json.load(f)
        if config != CONFIG:
            raise ValueError("Unexpected model configuration; use matching BrainNext code")
        model = cls()
        model.load_state_dict(load_file(str(weights_path), device="cpu"), strict=True)
        return model.to(device).eval()

class BrainNextTask(nn.Module):
    """Recovered MLP head, with 2 diagnosis logits or 1 age output."""
    def __init__(self, backbone, task="classification", freeze_encoder=False):
        super().__init__()
        if task not in ("classification", "brain_age"):
            raise ValueError(task)
        self.backbone = backbone
        self.task = task
        self.freeze_encoder = freeze_encoder
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(320, 256), nn.ReLU(inplace=True),
            nn.Dropout(0.3), nn.Linear(256, 256), nn.ReLU(inplace=True),
            nn.Dropout(0.3), nn.Linear(256, 2 if task == "classification" else 1),
        )
        if freeze_encoder:
            self.backbone.requires_grad_(False)

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_encoder:
            self.backbone.eval()
        return self

    def forward(self, x):
        if self.freeze_encoder:
            with torch.no_grad():
                x = self.backbone(x)
        else:
            x = self.backbone(x)
        return self.classifier(x)
