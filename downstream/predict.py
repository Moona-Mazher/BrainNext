"""Evaluate a locally fine-tuned model on a private held-out manifest."""
import argparse
import csv
import json
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from safetensors.torch import load_file
from brainnext import BrainNext, BrainNextTask
from brainnext.data import MRIDataset
from train import aggregate_subjects, metrics

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint-dir",type=Path,required=True)
    p.add_argument("--test",required=True)
    p.add_argument("--root")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batch-size",type=int,default=2)
    p.add_argument("--workers",type=int,default=4)
    a = p.parse_args()
    task=json.loads((a.checkpoint_dir/"task.json").read_text())["task"]
    model=BrainNextTask(BrainNext(),task)
    model.load_state_dict(load_file(str(a.checkpoint_dir/"best_model.safetensors")),strict=True)
    model.to(a.device).eval()
    ds=MRIDataset(a.test,task,a.root)
    rows=[]
    with torch.inference_mode():
        for x,y,sids in DataLoader(ds,batch_size=a.batch_size,num_workers=a.workers):
            logits=model(x.to(a.device))
            values=logits.softmax(1)[:,1] if task=="classification" else logits[:,0]
            rows.extend(zip(sids,y.tolist(),values.cpu().tolist()))
    a.output.mkdir(parents=True,exist_ok=False)
    (a.output/"metrics.json").write_text(json.dumps(metrics(rows,task),indent=2)+"\n")
    # Private predictions: do not add this directory to a public repository.
    with (a.output/"modality_predictions.csv").open("w",newline="") as f:
        w=csv.writer(f); w.writerow(["subject_id","target","prediction"]); w.writerows(rows)
if __name__=="__main__":
    main()
