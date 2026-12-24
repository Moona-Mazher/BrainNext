---
library_name: pytorch
tags:
- medical-imaging
- brain-mri
- foundation-model
- xlstm
- feature-extraction
---

# BrainNext: A 3D Brain MRI Foundation Model

BrainNext combines hierarchical residual convolutional feature extraction with a vision-LSTM bottleneck to learn volumetric brain MRI representations.

## Model Specifications

| Property | Configuration |
|---|---|
| Architecture | 3D UxLSTM |
| Encoder stages | 6 |
| Input dimensions | 1 × 96 × 96 × 96 |
| Encoder parameters | 15.78 million |
| Embedding dimension | 320 |
| Input modalities | T1, T2 and FLAIR, processed independently |
| Weight format | Safetensors |
| Checkpoint | Epoch 99 |

## Model Loading

Install the BrainNext implementation and its UxLSTM dependencies.

```python
import torch
from brainnext import BrainNext

model = BrainNext.from_pretrained("Moonaucl/BrainNext")
model.eval()

image = torch.rand(1, 1, 96, 96, 96)

with torch.inference_mode():
    features = model(image)

print(features.shape)
# torch.Size([1, 320])
```

## Downstream Applications

- Diagnostic classification
- Brain-age estimation
- Feature extraction
- Transfer learning

## Model Verification

The encoder passed checkpoint integrity, parameter compatibility,
CPU and GPU inference, and numerical consistency tests.

## Related Research

[B-RAPIDD-AI-Biomarkers](https://github.com/Moona-Mazher/B-RAPIDD-AI-Biomarkers)

## Data Availability

Only pretrained encoder weights are distributed.
Clinical datasets, patient labels, predictions and private
fine-tuned weights are not included.

Detailed pretraining dataset composition and SSL configuration
remain to be confirmed.

## Intended Use

For research purposes only. Not validated for clinical decision-making.
