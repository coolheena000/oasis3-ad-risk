"""Train a 3D CNN on the preprocessed MRI scans.

Uses splits.csv and preproc/npy128/. The model sees only the image, not age.
Saves to results/cnn_<task>/ :
  best.pt      weights of the best epoch (highest validation score)
  last.pt      everything needed to continue an interrupted run
  history.csv  loss and validation scores of every epoch
  <split>_metrics.json, <split>_predictions.csv

Usage:
  python 05_train.py                  # CN vs impaired (CDR 0 vs >= 0.5)
  python 05_train.py --resume         # continue after an interruption
  python 05_train.py --task 3class    # CN / very mild / AD dementia
  python 05_train.py --test           # final score on the test set: run ONCE,
                                      # after all choices are made
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, Dataset

PROJECT = Path(__file__).parent
NAMES = {"binary": ["CN", "Impaired"], "3class": ["CN", "very_mild_AD", "AD_dementia"]}


class Scans(Dataset):
    def __init__(self, df):
        self.paths = [PROJECT / p for p in df["npy"]]
        self.y = df["y"].tolist()

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return torch.from_numpy(np.load(self.paths[i]).astype(np.float32))[None], self.y[i]


def augment(x):
    """Small random changes so that the model cannot memorize the training scans."""
    out = []
    for v in x:
        if torch.rand(1).item() < 0.5:
            v = v.flip(1)                                        # mirror left/right
        shift = torch.randint(-4, 5, (3,)).tolist()
        v = torch.roll(v, shift, dims=(1, 2, 3))                 # move up to 4 voxels
        brain = v != 0
        scale, offset = 1 + 0.1 * (2 * torch.rand(2) - 1)
        v = (v * scale.item() + (offset.item() - 1)) * brain     # brightness / contrast
        out.append(v)
    return torch.stack(out)


class CNN3D(nn.Module):
    def __init__(self, n_out, widths=(16, 32, 64, 128, 128), dropout=0.4):
        super().__init__()
        layers, c = [], 1
        for w in widths:                                         # each block halves the size
            layers += [nn.Conv3d(c, w, 3, stride=2, padding=1, bias=False), nn.BatchNorm3d(w), nn.ReLU(),
                       nn.Conv3d(w, w, 3, padding=1, bias=False), nn.BatchNorm3d(w), nn.ReLU()]
            c = w
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(c, n_out))

    def forward(self, x):
        return self.head(self.features(x).mean(dim=(2, 3, 4)))


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    return np.concatenate([model(x.to(device)).softmax(1).cpu().numpy() for x, _ in loader])


def metrics(y, prob):
    pred = prob.argmax(1)
    auc = roc_auc_score(y, prob[:, 1]) if prob.shape[1] == 2 else roc_auc_score(y, prob, multi_class="ovr")
    return {"auc": float(auc), "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "macro_f1": float(f1_score(y, pred, average="macro"))}


def evaluate(model, df, loader, device, out, split, names):
    prob, y = predict(model, loader, device), df["y"].to_numpy()
    m = metrics(y, prob)
    cm = confusion_matrix(y, prob.argmax(1), labels=range(len(names)))
    (out / f"{split}_metrics.json").write_text(json.dumps({**m, "n": len(y), "confusion": cm.tolist()}, indent=2))
    pred = df[["experiment_id", "label_class", "age", "scanner", "y"]].copy()
    for k, n in enumerate(names):
        pred[f"p_{n}"] = prob[:, k]
    pred.to_csv(out / f"{split}_predictions.csv", index=False)
    print(f"\n{split}: " + " | ".join(f"{k} {v:.3f}" for k, v in m.items()))
    print(pd.DataFrame(cm, index=[f"true {n}" for n in names], columns=[f"pred {n}" for n in names]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=list(NAMES), default="binary")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=15, help="stop after this many epochs without improvement")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, help="use only N scans per set (quick test)")
    ap.add_argument("--name", help="output folder name inside results/")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--test", action="store_true", help="only score best.pt on the test set")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    names = NAMES[args.task]
    out = PROJECT / "results" / (args.name or f"cnn_{args.task}")
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")

    df = pd.read_csv(PROJECT / "splits.csv")
    df["y"] = df["target"].clip(upper=1) if args.task == "binary" else df["target"]
    parts = {s: df[df["split"] == s].reset_index(drop=True) for s in ["train", "val", "test"]}
    if args.limit:
        parts = {s: d.sample(min(args.limit, len(d)), random_state=0).reset_index(drop=True) for s, d in parts.items()}
    loaders = {s: DataLoader(Scans(d), batch_size=args.batch, shuffle=s == "train", drop_last=s == "train")
               for s, d in parts.items()}
    model = CNN3D(len(names)).to(device)

    if args.test:
        model.load_state_dict(torch.load(out / "best.pt", map_location=device))
        evaluate(model, parts["test"], loaders["test"], device, out, "test", names)
        return
    if (out / "last.pt").exists() and not args.resume:
        raise SystemExit(f"{out} already has a run. Use --resume to continue it, or --name for a new one.")

    # rarer classes count more, so the model cannot win by always saying CN
    n = parts["train"]["y"].value_counts().sort_index().to_numpy()
    weight = torch.tensor(n.sum() / (len(n) * n), dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=weight, label_smoothing=0.05)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    start, best, best_epoch, history = 1, -1.0, 0, []
    if args.resume:
        ck = torch.load(out / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start, best, best_epoch, history = ck["epoch"] + 1, ck["best"], ck["best_epoch"], ck["history"]

    print(f"Device {device} | train {len(parts['train'])} | val {len(parts['val'])} | "
          f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters", flush=True)
    for epoch in range(start, args.epochs + 1):
        if epoch - 1 - best_epoch >= args.patience:
            print(f"No improvement for {args.patience} epochs, stopping.")
            break
        t0, total = time.time(), 0.0
        model.train()
        for x, y in loaders["train"]:
            x, y = augment(x.to(device)), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item()
        sched.step()
        m = metrics(parts["val"]["y"].to_numpy(), predict(model, loaders["val"], device))
        row = {"epoch": epoch, "train_loss": total / len(loaders["train"]), **m, "seconds": time.time() - t0}
        history.append(row)
        mark = ""
        if m["auc"] > best:
            best, best_epoch, mark = m["auc"], epoch, "  <- best"
            torch.save(model.state_dict(), out / "best.pt")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "epoch": epoch,
                    "best": best, "best_epoch": best_epoch, "history": history}, out / "last.pt")
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)
        print(f"epoch {epoch:2d}/{args.epochs} | loss {row['train_loss']:.3f} | val auc {m['auc']:.3f} | "
              f"val bal.acc {m['balanced_accuracy']:.3f} | {row['seconds']:.0f}s{mark}", flush=True)

    print(f"\nBest epoch: {best_epoch}")
    model.load_state_dict(torch.load(out / "best.pt", map_location=device))
    evaluate(model, parts["val"], loaders["val"], device, out, "val", names)


if __name__ == "__main__":
    main()
