import argparse
import torch
from brainnext import BrainNext
from brainnext.data import load_mri

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="Local exported directory or HF repo ID")
    p.add_argument("--image", help="Optional private NIfTI file; otherwise use synthetic input")
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    model = BrainNext.from_pretrained(a.model, device=a.device)
    x = load_mri(a.image)[None] if a.image else torch.randn(1,1,96,96,96)
    with torch.inference_mode():
        y = model(x.to(a.device))
    print("Feature shape:", tuple(y.shape), "finite:", bool(torch.isfinite(y).all()))
if __name__ == "__main__":
    main()
