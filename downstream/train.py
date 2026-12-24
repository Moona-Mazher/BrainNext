"""Fine-tune BrainNext on a user-supplied classification or brain-age manifest."""
import argparse
import csv
import json
import random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score, mean_absolute_error
from safetensors.torch import save_file
from brainnext import BrainNext, BrainNextTask
from brainnext.data import MRIDataset

def aggregate_subjects(rows):
    groups = {}
    for sid, y, pred in rows:
        group = groups.setdefault(sid, (y, []))
        if group[0] != y:
            raise ValueError("Inconsistent subject target")
        group[1].append(pred)
    return np.asarray([v[0] for v in groups.values()]), np.asarray([np.mean(v[1]) for v in groups.values()])

def metrics(rows, task):
    y,p = aggregate_subjects(rows)
    if task == "classification":
        labels = (p > .5).astype(int)
        return {"accuracy": accuracy_score(y,labels), "balanced_accuracy": balanced_accuracy_score(y,labels),
                "f1": f1_score(y,labels,zero_division=0), "auc": roc_auc_score(y,p) if len(np.unique(y))==2 else None}
    return {"mae": mean_absolute_error(y,p)}

def run_epoch(model, loader, loss_fn, device, task, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total, rows = 0., []
    with torch.set_grad_enabled(training):
        for x,y,sids in loader:
            x,y = x.to(device),y.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = loss_fn(logits, y if task=="classification" else y[:,None])
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite loss")
            if training:
                loss.backward()
                if task=="brain_age":
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            total += loss.item()*len(x)
            pred = logits.softmax(1)[:,1] if task=="classification" else logits[:,0]
            rows.extend(zip(sids,y.detach().cpu().tolist(),pred.detach().cpu().tolist()))
    return {"loss":total/len(loader.dataset), **metrics(rows,task)}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--task", choices=["classification","brain_age"], required=True)
    p.add_argument("--train", required=True)
    p.add_argument("--val", required=True)
    p.add_argument("--root")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--epochs", type=int)
    p.add_argument("--lr", type=float)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--freeze-encoder", action="store_true")
    a = p.parse_args()
    torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed)
    train = MRIDataset(a.train,a.task,a.root)
    val = MRIDataset(a.val,a.task,a.root)
    overlap = set(train.subjects)&set(val.subjects)
    if overlap:
        raise ValueError(f"Subject leakage: {len(overlap)} overlapping IDs")
    if a.task=="classification" and (len(set(train.subjects.values()))!=2 or len(set(val.subjects.values()))!=2):
        raise ValueError("Both splits require both classes")
    a.output.mkdir(parents=True,exist_ok=False)
    loaders = [DataLoader(d,batch_size=a.batch_size,shuffle=i==0,num_workers=a.workers,pin_memory=a.device.startswith("cuda"))
               for i,d in enumerate((train,val))]
    model = BrainNextTask(BrainNext.from_pretrained(a.model),a.task,a.freeze_encoder).to(a.device)
    criterion = nn.CrossEntropyLoss() if a.task=="classification" else nn.MSELoss()
    lr = a.lr if a.lr is not None else (1e-4 if a.task=="classification" else 1e-6)
    epochs = a.epochs if a.epochs is not None else (200 if a.task=="classification" else 500)
    optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad),lr=lr,weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode="min",patience=5,factor=.5)
    best, stale = float("-inf"),0
    for epoch in range(1,epochs+1):
        train_m = run_epoch(model,loaders[0],criterion,a.device,a.task,optimizer)
        val_m = run_epoch(model,loaders[1],criterion,a.device,a.task)
        scheduler.step(val_m["loss"])
        record = {"epoch":epoch,"train":train_m,"validation":val_m,"lr":optimizer.param_groups[0]["lr"]}
        with (a.output/"history.jsonl").open("a") as f:
            f.write(json.dumps(record)+"\n")
        print(json.dumps(record),flush=True)
        score = val_m["accuracy"] if a.task=="classification" else -val_m["mae"]
        if score > best:
            best,stale = score,0
            save_file({k:v.detach().cpu().contiguous().clone() for k,v in model.state_dict().items()},
                      str(a.output/"best_model.safetensors"))
            (a.output/"best_metrics.json").write_text(json.dumps(record,indent=2)+"\n")
            (a.output/"task.json").write_text(json.dumps({"task":a.task,"freeze_encoder":a.freeze_encoder},indent=2)+"\n")
        else:
            stale += 1
            if stale >= a.patience:
                break

if __name__ == "__main__":
    main()
