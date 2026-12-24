"""Private-data adapter; no patient data or cohort identifiers are distributed."""
import csv
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset

def preprocess_array(array):
    # Original pipeline: min-max normalisation, trilinear resize, centre crop.
    # Constant images are handled explicitly rather than dividing by zero.
    a = np.asarray(array, dtype=np.float64)
    if a.ndim != 3 or not np.isfinite(a).all():
        raise ValueError("Expected finite, three-dimensional MRI array")
    lo, hi = a.min(), a.max()
    a = (a-lo)/(hi-lo) if hi > lo else np.zeros_like(a)
    x = torch.from_numpy(a.astype(np.float32))[None,None]
    x = F.interpolate(x, size=(128,128,128), mode="trilinear", align_corners=False)
    return x[0,:,16:112,16:112,16:112].contiguous()

def load_mri(path):
    import nibabel as nib
    return preprocess_array(nib.load(str(path)).get_fdata())

class MRIDataset(Dataset):
    """CSV columns: image, subject_id, target; one row per available modality."""
    def __init__(self, manifest, task, root=None):
        manifest = Path(manifest)
        self.root = Path(root) if root else manifest.parent
        with manifest.open(newline="", encoding="utf-8-sig") as f:
            self.rows = list(csv.DictReader(f))
        if not self.rows or not {"image","subject_id","target"} <= set(self.rows[0]):
            raise ValueError("Manifest must have image, subject_id, target columns")
        self.task = task
        self.subjects = {}
        for row in self.rows:
            sid = row["subject_id"].strip()
            target = float(row["target"])
            if not sid or not np.isfinite(target):
                raise ValueError("Missing subject ID or invalid target")
            if task == "classification" and target not in (0,1):
                raise ValueError("Classification expects 0/1 labels")
            if sid in self.subjects and self.subjects[sid] != target:
                raise ValueError("Inconsistent target for subject")
            self.subjects[sid] = target
            if not (self.root / row["image"]).is_file():
                raise FileNotFoundError(self.root / row["image"])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        y = float(r["target"])
        y = torch.tensor(int(y), dtype=torch.long) if self.task == "classification" else torch.tensor(y, dtype=torch.float32)
        return load_mri(self.root / r["image"]), y, r["subject_id"].strip()
