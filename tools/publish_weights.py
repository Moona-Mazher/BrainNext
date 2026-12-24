"""Upload only a verified export to a private Hugging Face model repository."""
import argparse
import hashlib
import json
from pathlib import Path
from huggingface_hub import HfApi

def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(8*1024*1024),b""):
            h.update(b)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--export",type=Path,required=True)
    p.add_argument("--repo",required=True)
    a=p.parse_args()
    files=("config.json","model.safetensors","README.md","verification.json")
    if not all((a.export/n).is_file() for n in files):
        raise SystemExit("Missing release artifact")
    report=json.loads((a.export/"verification.json").read_text())
    expected="e78efecdf8c6b4688f31a75299875d52d41954ff1ff0fe1956da415c36ff1999"
    if (report.get("status")!="PASS" or report.get("source_sha256")!=expected
        or report.get("weights_sha256")!=digest(a.export/"model.safetensors")):
        raise SystemExit("Verification report or weight hash mismatch")
    api=HfApi()
    api.create_repo(a.repo,repo_type="model",private=True,exist_ok=True)
    if not api.repo_info(a.repo,repo_type="model").private:
        raise SystemExit("Refusing to upload to public repository; review privately first")
    api.upload_folder(repo_id=a.repo,repo_type="model",folder_path=str(a.export),
                      allow_patterns=list(files),commit_message="Add verified BrainNext encoder")
    print("Uploaded private model:",a.repo)
if __name__=="__main__":
    main()
