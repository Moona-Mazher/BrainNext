# BrainNext Model Verification

## Pretrained Encoder

- Parameters: 15,782,920
- Feature dimension: 320
- Export format: Safetensors
- Checkpoint: Epoch 99
- Encoder tensor count: 134
- Maximum numerical export error: 0.0

## Validation Results

| Test | Result |
|---|---|
| Checkpoint compatibility | PASS |
| CPU inference | PASS |
| GPU inference | PASS |
| Hugging Face model loading | PASS |
| Architecture and task heads | PASS |
| MRI preprocessing | PASS |

## Verified Environment

- PyTorch: 2.11.0+cu130
- nnU-Net: 2.1.1 (UxLSTM implementation)
- Dynamic Network Architectures: 0.4.2
- NumPy: 2.2.5
- Safetensors: 0.7.0
- Hugging Face Hub: 1.1.7
- NiBabel: 5.4.2

## Run the Tests

    python -m unittest discover -s tests -v

These tests verify model functionality and weight compatibility,
not clinical diagnostic performance.
