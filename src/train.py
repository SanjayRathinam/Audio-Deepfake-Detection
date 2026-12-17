"""Train baseline and report EER.

Example (quick CPU test on a subset):
  python src/train.py --manifest data/manifest.csv --epochs 3 --max_train 4000 --max_eval 2000
Unseen-generator test (train on A01-A04, evaluate on others):
  python src/train.py --train_systems A01 A02 A03 A04 --test_split eval
"""
import argparse
import numpy as np
import torch
from sklearn.metrics import roc_curve
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import ChunkDataset
from models import BaselineCNN
from augment import PhoneAugment


def compute_eer(labels, scores):
    fpr, tpr, _ = roc_curve(labels, scores)
    fnr = 1 - tpr
    i = np.nanargmin(np.abs(fnr - fpr))
    return float((fpr[i] + fnr[i]) / 2)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    ys, ss = [], []
    for x, y in tqdm(loader, desc="eval", leave=False):
        ss.append(torch.sigmoid(model(x.to(device))).cpu())
        ys.append(y)
    return compute_eer(torch.cat(ys).numpy(), torch.cat(ss).numpy())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/manifest.csv")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--max_train", type=int, default=None)
    ap.add_argument("--max_eval", type=int, default=None)
    ap.add_argument("--train_systems", nargs="*", default=None, help="generators to train on (e.g. A01 A02)")
    ap.add_argument("--test_split", default="dev")
    ap.add_argument("--out", default="baseline.pt")
    ap.add_argument("--augment", choices=["none", "fast", "mixed"], default="none",
                    help="phone-call degradation during training: fast = numpy effects, mixed = fast + real FFmpeg codecs")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)

    aug = None
    if args.augment == "fast":
        aug = PhoneAugment(p=0.8, use_ffmpeg=False)
    elif args.augment == "mixed":
        aug = PhoneAugment(p=0.8, use_ffmpeg=True, ffmpeg_prob=0.5)
    train_ds = ChunkDataset(args.manifest, "train", args.train_systems, train=True, augment=aug, max_items=args.max_train)
    eval_ds = ChunkDataset(args.manifest, args.test_split, None, train=False, max_items=args.max_eval)
    train_dl = DataLoader(train_ds, args.batch, shuffle=True, num_workers=2)
    eval_dl = DataLoader(eval_ds, args.batch, num_workers=2)

    model = BaselineCNN().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    # fakes outnumber real in ASVspoof, so weight the real class up
    n_fake = int(train_ds.df["label"].sum()); n_real = len(train_ds) - n_fake
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(n_real / max(n_fake, 1), device=device))

    best = 1.0
    for ep in range(args.epochs):
        model.train()
        total = 0.0
        for x, y in tqdm(train_dl, desc=f"epoch {ep+1}/{args.epochs}"):
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            total += loss.item() * len(y)
        eer = evaluate(model, eval_dl, device)
        print(f"epoch {ep+1}: loss={total/len(train_ds):.4f}  EER({args.test_split})={eer*100:.2f}%")
        if eer < best:
            best = eer
            torch.save(model.state_dict(), args.out)
    print(f"best EER: {best*100:.2f}%  (model saved to {args.out})")


if __name__ == "__main__":
    main()
