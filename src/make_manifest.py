"""Build manifest.csv from ASVspoof 2019 LA.

Usage:
  python src/make_manifest.py --root /path/to/LA --out data/manifest.csv

Expected layout under --root:
  ASVspoof2019_LA_train/flac/*.flac
  ASVspoof2019_LA_dev/flac/*.flac
  ASVspoof2019_LA_eval/flac/*.flac
  ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.{train.trn,dev.trl,eval.trl}.txt
Protocol line: SPEAKER FILE_ID - SYSTEM_ID KEY   (KEY = bonafide | spoof)
Manifest columns: path,label,system,split   (label: 0 = real, 1 = fake)
"""
import argparse, os
import pandas as pd

SPLITS = {
    "train": ("ASVspoof2019_LA_train", "ASVspoof2019.LA.cm.train.trn.txt"),
    "dev":   ("ASVspoof2019_LA_dev",   "ASVspoof2019.LA.cm.dev.trl.txt"),
    "eval":  ("ASVspoof2019_LA_eval",  "ASVspoof2019.LA.cm.eval.trl.txt"),
}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="data/manifest.csv")
    args = ap.parse_args()

    rows = []
    for split, (folder, proto) in SPLITS.items():
        proto_path = os.path.join(args.root, "ASVspoof2019_LA_cm_protocols", proto)
        with open(proto_path) as f:
            for line in f:
                _, fid, _, system, key = line.split()
                rows.append({
                    "path": os.path.join(args.root, folder, "flac", fid + ".flac"),
                    "label": 0 if key == "bonafide" else 1,
                    "system": "real" if key == "bonafide" else system,
                    "split": split,
                })
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print(df.groupby(["split", "label"]).size())

if __name__ == "__main__":
    main()
