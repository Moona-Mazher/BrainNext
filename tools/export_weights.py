"""Audit the recovered checkpoint and export only verified public encoder tensors."""
import argparse
import hashlib
import json
from pathlib import Path
import torch
from safetensors.torch import save_file, load_file
from brainnext.model import BrainNext, CONFIG

EXPECTED = "e78efecdf8c6b4688f31a75299875d52d41954ff1ff0fe1956da415c36ff1999"

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(8*1024*1024), b""):
            h.update(b)
    return h.hexdigest()

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--trusted-legacy-checkpoint", action="store_true",
                   help="Allow pickle loading ONLY for the known recovered checkpoint you trust.")
    a = p.parse_args()
    digest = sha256(a.checkpoint)
    if digest != EXPECTED:
        raise SystemExit(f"Wrong checkpoint SHA256: {digest}; expected {EXPECTED}")
    raw = torch.load(a.checkpoint, map_location="cpu", weights_only=not a.trusted_legacy_checkpoint)
    state = raw.get("state_dict", raw)
    if not isinstance(state, dict):
        raise ValueError("No state dictionary")
    mapped = {}
    for key, value in state.items():
        if not isinstance(key, str) or not torch.is_tensor(value):
            continue
        for prefix in ("module.", "model."):
            if key.startswith(prefix):
                key = key[len(prefix):]
        if key in mapped:
            raise ValueError(f"Duplicate normalised key: {key}")
        mapped[key] = value
    model = BrainNext()
    expected = model.state_dict()
    missing = sorted(set(expected)-set(mapped))
    mismatched = {k: [list(mapped[k].shape),list(v.shape)] for k,v in expected.items()
                  if k in mapped and mapped[k].shape != v.shape}
    if missing or mismatched:
        print(json.dumps({"missing":missing,"shape_mismatches":mismatched},indent=2))
        raise SystemExit("FAIL: encoder is not fully compatible; nothing exported.")
    tensors = {k:mapped[k].detach().cpu().contiguous().clone() for k in expected}
    for k,v in tensors.items():
        if v.dtype != expected[k].dtype or not torch.isfinite(v).all():
            raise ValueError(f"Unexpected dtype or nonfinite data: {k}")
    model.load_state_dict(tensors, strict=True)
    model.to(a.device).eval()
    torch.manual_seed(0)
    x = torch.rand(1,1,96,96,96).to(a.device)
    with torch.inference_mode():
        reference = model(x).cpu()
    if reference.shape != (1,320) or not torch.isfinite(reference).all():
        raise ValueError("Nonfinite or wrong-shaped forward pass")
    # New directory only, to avoid mixing with an old release.
    a.output.mkdir(parents=True, exist_ok=False)
    weights = a.output/"model.safetensors"
    save_file(tensors, str(weights))
    reread = load_file(str(weights))
    if set(reread) != set(tensors) or any(not torch.equal(v,reread[k]) for k,v in tensors.items()):
        raise ValueError("Tensor round-trip mismatch")
    (a.output/"config.json").write_text(json.dumps(CONFIG, indent=2)+"\n")
    model2 = BrainNext.from_pretrained(a.output, device=a.device)
    with torch.inference_mode():
        actual = model2(x).cpu()
    torch.testing.assert_close(actual, reference, rtol=1e-5, atol=1e-6)
    report = {
        "status": "PASS", "source_sha256": digest,
        "weights_sha256": sha256(weights), "epoch": raw.get("epoch") if "state_dict" in raw else None,
        "tensor_count":len(tensors), "parameters":sum(p.numel() for p in model.parameters()),
        "feature_shape":list(reference.shape), "max_abs_error":float((actual-reference).abs().max()),
        "excluded_tensor_count":len(set(mapped)-set(expected)),
        "torch_version":str(torch.__version__),
    }
    (a.output/"verification.json").write_text(json.dumps(report,indent=2)+"\n")
    card = Path(__file__).resolve().parents[1]/"HF_MODEL_CARD.md"
    (a.output/"README.md").write_text(card.read_text())
    print(json.dumps(report,indent=2))
if __name__ == "__main__":
    main()
