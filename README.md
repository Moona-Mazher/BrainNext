# BrainNext

Standalone **release candidate** for the BrainNext 3D MRI foundation encoder
used in the recovered B-RAPIDD downstream training code.

Companion study repository:
[B-RAPIDD-AI-Biomarkers](https://github.com/Moona-Mazher/B-RAPIDD-AI-Biomarkers).

## Model

The recovered architecture uses six residual convolutional stages with channels
32, 64, 128, 256, 320, 320 and a UxLSTM/vision-LSTM bottleneck at the deepest stage.
The original B-RAPIDD code applies global average pooling to this bottleneck
to produce 320-dimensional embeddings, then uses a 320 → 256 → 256 → output MLP,
ReLU and 0.3 dropout. A diagnosis head returns two logits; an age head returns
one scalar (years). Each MRI modality is processed independently through a
single-channel network. Input size in the recovered scripts is 96³, after min-max
normalisation, trilinear resizing to 128³ and centre cropping.

## Set up on the original server

Use the original working environment with PyTorch and the UxLSTM fork (which
provides `nnunetv2.nets.vision_lstm`); stock nnU-Net alone is not sufficient.
Do not replace the fork or upgrade PyTorch before the audit.

```bash
conda activate uxlstm
python -c 'from nnunetv2.nets.vision_lstm import ViLBlock; import torch; print(torch.__version__)'
python -m pip install safetensors huggingface_hub
python -m pip install -e . --no-deps
python tools/check_environment.py
```

If dependencies are missing, install them in a separate environment or recover
the original environment first; preserve the precise version of
dynamic-network-architectures used during training. See NOTICE.md.

## Verify and export pretrained weights

The recovered classification and brain-age scripts reference
`FOMO-MRI/check_points/models/UXlstmBot/versions/version_0/last.ckpt`.
The recovered 475 MB checkpoint is identified by the SHA256 in the exporter.
The candidate is **not** the separately recovered 742 MB FOMO60k checkpoint.
The terminal evidence establishes a matching relative path, not yet proof of
the historical file identity.

From this repository root on the original machine:

```bash
CKPT=/path/to/original/last.ckpt
python tools/export_weights.py --checkpoint "$CKPT" --output hf_export --device cpu
```

If your recovered archive is trusted but safe PyTorch loading rejects a legacy
Lightning metadata object, retry **only after inspecting the error** with
`--trusted-legacy-checkpoint`. Never enable unsafe pickle loading for unfamiliar
checkpoints. The exporter checks the expected source hash, 100% encoder/bottleneck
key and tensor shape coverage, all finite tensors, matching dtypes, finite forward
output of shape (1, 320), exact tensor round-trip and feature consistency.
It exports only model tensors (no optimiser, trainer metadata or patient data).
An export directory is created only after model validation and must be new.
Only an export with `verification.json` status PASS is eligible for publication.

```bash
python examples/load_model.py --model hf_export --device cpu
python -m unittest discover -s tests -v
```

## Use the pretrained encoder

After the Hugging Face artifact is released, use the verified repository ID.
Until then use the local verified export.

```python
import torch
from brainnext import BrainNext
model = BrainNext.from_pretrained("Moonaucl/BrainNext")
with torch.inference_mode():
    features = model(torch.rand(1,1,96,96,96))
assert features.shape == (1,320)
```

For a private NIfTI volume:

```bash
python examples/load_model.py --model hf_export --image /your/private/image.nii.gz --device cuda
```

The separate `forward_features` method returns the spatial bottleneck map.

## Fine-tune classification or age prediction

Supply a local CSV manifest with columns `image,subject_id,target`. Paths may
be relative to the manifest or to `--root`. Include one row per modality.
All modalities of a subject must be assigned to the same split. The train/val
loader explicitly rejects overlapping subject IDs. Use separate runs for
clinical and rapid MRI and the two different diagnostic tasks; encode the
negative class as 0 and the positive class as 1. For brain age, target is age
in years. No manifest files or patient data are included in this repository.

```bash
python downstream/train.py --model hf_export --task classification \
  --train /private/fold0/train.csv --val /private/fold0/val.csv \
  --output /private/runs/classification/fold0 --device cuda

python downstream/train.py --model hf_export --task brain_age \
  --train /private/age/train.csv --val /private/age/val.csv \
  --output /private/runs/age/fold0 --device cuda

python downstream/predict.py --checkpoint-dir /private/runs/classification/fold0 \
  --test /private/heldout/test.csv --output /private/runs/classification/test0 --device cuda
```

Default training configuration follows the recovered code: Adam,
weight decay 1e-5, batch size 2, ReduceLROnPlateau patience 5/factor 0.5,
early stopping 20, classification cross-entropy (200 epochs, LR 1e-4) or
brain-age MSE (500 epochs, LR 1e-6, gradient clipping 1). Add
`--freeze-encoder` for a frozen backbone; the original recovered scripts
fine-tuned the backbone.

The cleaned training code intentionally computes current-epoch sample-weighted
losses and subject-level metrics (mean modality probabilities/age predictions),
and selects classification checkpoints by current validation accuracy or
age checkpoints by validation MAE. It does not reproduce the legacy
classification script's cumulative averaging across epochs. Original five-fold
results and exact historical evaluation code remain unverified; this is a
reusable adaptation, not a claim to reproduce the reported manuscript metrics.
Keep externally generated splits, predictions, logs and fine-tuned weights
private. Anatomical segmentation and longitudinal biomarker analysis remain in
the companion repository.

## Release checklist

1. Recover exact UxLSTM dependency implementation; record versions and run audit.
2. Verify the correct 475 MB checkpoint and produce a PASS report.
3. Confirm upstream licence, owner permissions and FOMO weight redistribution.
4. Confirm original SSL training objective and dataset details from original
   training source/logs. The source archive did not include them.
5. Review the GitHub source and Hugging Face model card; set the real repo ID.
6. Publish only source files and the verified encoder artifact. Never publish
   the raw recovery archive or full checkpoints containing training state.


## Pretrained Weights

[BrainNext on Hugging Face](https://huggingface.co/Moonaucl/BrainNext)

## Related Research

Beyond Visual Assessment: Accelerated MRI Preserves AI-Derived
Neuroimaging Biomarkers for Dementia Diagnosis and Monitoring.

Companion study repository:
https://github.com/Moona-Mazher/B-RAPIDD-AI-Biomarkers
