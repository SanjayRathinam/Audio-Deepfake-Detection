"""Evaluate a trained baseline on any split, optionally on phone-degraded audio.

Examples (from project folder, venv active):
  python src/evaluate.py --split dev  --max_eval 3000
  python src/evaluate.py --split eval --max_eval 3000                 # unseen generators
  python src/evaluate.py --split eval --max_eval 1000 --phone fast    # band-limit + mu-law + noise + packet loss
  python src/evaluate.py --split eval --max_eval 1000 --phone codec   # real FFmpeg codecs (slower)
Prints overall EER and EER per fake generator (real vs that generator).
"""
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import ChunkDataset
from models import BaselineCNN
from augment import PhoneAugment
from train import compute_eer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/manifest.csv")
    ap.add_argument("--ckpt", default="baseline.pt")
    ap.add_argument("--split", default="eval")
    ap.add_argument("--max_eval", type=int, default=3000)
    ap.add_argument("--phone", choices=["none", "fast", "codec"], default="none")
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()

    aug = None
    if args.phone == "fast":
        aug = PhoneAugment(p=1.0, use_ffmpeg=False)
    elif args.phone == "codec":
        aug = PhoneAugment(p=1.0, use_ffmpeg=True, ffmpeg_prob=1.0)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ds = ChunkDataset(args.manifest, args.split, train=False, augment=aug, max_items=args.max_eval)
    dl = DataLoader(ds, args.batch, shuffle=False, num_workers=0)

    model = BaselineCNN().to(device)
    model.load_state_dict(torch.load(args.ckpt, map_location=device))
    model.eval()

    ys, ss = [], []
    with torch.no_grad():
        for x, y in tqdm(dl, desc=f"{args.split}/{args.phone}"):
            ss.append(torch.sigmoid(model(x.to(device))).cpu())
            ys.append(y)
    y = torch.cat(ys).numpy(); s = torch.cat(ss).numpy()
    systems = ds.df["system"].to_numpy()

    print(f"\nsplit={args.split}  phone={args.phone}  clips={len(y)}")
    print(f"Overall EER: {compute_eer(y, s)*100:.2f}%\n")
    print("Per-generator EER (real vs that generator):")
    real = systems == "real"
    for g in sorted(set(systems) - {"real"}):
        m = real | (systems == g)
        if (systems == g).sum() < 10:
            continue
        print(f"  {g}: {compute_eer(y[m], s[m])*100:6.2f}%   (n_fake={(systems == g).sum()})")


if __name__ == "__main__":
    main()
