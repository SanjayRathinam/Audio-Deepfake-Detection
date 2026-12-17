"""Diagnose why AI audio is scored as real, and pick better thresholds.

Put a few real recordings in one folder and AI-generated clips in another, then (project folder, venv active):
  python src/calibrate.py --real_dir my_real --fake_dir my_ai --n_dataset 100 --save

Prints the fake probability of every file, the AUC, and the best threshold.
  AUC near 0.5  -> the model cannot tell them apart: thresholds will not fix it, retrain with add_audio.py.
  AUC 0.8+      -> the scores do separate: --save writes thresholds.json and predict.py/demo.py use it.
"""
import argparse, glob, json, os
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from predict import analyze

EXTS = (".wav", ".mp3", ".m4a", ".mp4", ".aac", ".ogg", ".flac", ".webm", ".opus")


def files(folder):
    if not folder:
        return []
    return sorted(f for f in glob.glob(os.path.join(folder, "*")) if f.lower().endswith(EXTS))


def score(paths, ckpt, show=False):
    out = []
    for p in paths:
        try:
            m = analyze(p, ckpt)["mean"]
        except Exception as e:
            print("  skipped", os.path.basename(p), "-", e)
            continue
        out.append(m)
        if show:
            print(f"  {os.path.basename(p)}: {m:.3f}")
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real_dir")
    ap.add_argument("--fake_dir")
    ap.add_argument("--n_dataset", type=int, default=0, help="also use N real and N fake dataset eval clips")
    ap.add_argument("--manifest", default="data/manifest.csv")
    ap.add_argument("--ckpt", default="aug.pt")
    ap.add_argument("--save", action="store_true")
    args = ap.parse_args()

    groups = {}
    print("Your real clips:");  groups["own real"] = score(files(args.real_dir), args.ckpt, True)
    print("Your AI clips:");    groups["own AI"] = score(files(args.fake_dir), args.ckpt, True)
    if args.n_dataset:
        df = pd.read_csv(args.manifest)
        df = df[df["split"] == "eval"]
        for lab, name in [(0, "dataset real"), (1, "dataset fake")]:
            paths = df[df["label"] == lab].sample(args.n_dataset, random_state=0)["path"].tolist()
            groups[name] = score(paths, args.ckpt)

    print("\nAverage fake probability per group:")
    for k, v in groups.items():
        if len(v):
            print(f"  {k:13s} n={len(v):3d}  mean={v.mean():.3f}  min={v.min():.3f}  max={v.max():.3f}")

    real = np.concatenate([v for k, v in groups.items() if "real" in k and len(v)] or [np.array([])])
    fake = np.concatenate([v for k, v in groups.items() if k in ("own AI", "dataset fake") and len(v)] or [np.array([])])
    if len(real) < 2 or len(fake) < 2:
        raise SystemExit("Need at least 2 real and 2 fake clips to calibrate.")

    y = np.r_[np.zeros(len(real)), np.ones(len(fake))]
    s = np.r_[real, fake]
    auc = roc_auc_score(y, s)
    best_t, best_b = 0.5, -1
    for t in np.arange(0.01, 1.0, 0.01):
        bal = ((fake >= t).mean() + (real < t).mean()) / 2
        if bal > best_b:
            best_t, best_b = float(t), bal
    print(f"\nAUC: {auc:.2f}   (0.5 = cannot separate, 1.0 = perfect)")
    print(f"Best threshold: {best_t:.2f}  -> catches {(fake >= best_t).mean()*100:.0f}% of fakes, "
          f"flags {(real >= best_t).mean()*100:.0f}% of real clips as fake")
    if auc < 0.7:
        print("The scores barely separate real from AI. A threshold cannot fix this: add AI and real clips with add_audio.py and retrain.")

    if args.save:
        t = {"real_max": round(max(best_t - 0.05, 0.0), 2), "fake_min": round(min(best_t + 0.05, 1.0), 2)}
        json.dump(t, open("thresholds.json", "w"))
        print("Saved thresholds.json:", t)


if __name__ == "__main__":
    main()
