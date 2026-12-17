"""Add your own recordings to the training manifest as REAL or FAKE (AI-generated).

  python src/add_audio.py --folder my_real_train --label real
  python src/add_audio.py --folder my_ai_train   --label fake --mp3
Then retrain:
  python src/train.py --epochs 6 --max_train 12000 --max_eval 2000 --augment mixed --out aug_v2.pt

Tips
- Use several AI tools and at least 30 AI clips; keep other clips OUT of the folder to test on afterwards.
- Add --mp3 to BOTH classes so the file format is not a clue the model can cheat with.
- Clips are repeated --repeat times (each pass is a different random 2 s crop).
"""
import argparse, glob, os, shutil, subprocess, tempfile
import pandas as pd

EXTS = (".wav", ".mp3", ".m4a", ".mp4", ".aac", ".ogg", ".flac", ".webm", ".opus")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", required=True)
    ap.add_argument("--label", choices=["real", "fake"], required=True)
    ap.add_argument("--manifest", default="data/manifest.csv")
    ap.add_argument("--repeat", type=int, default=20)
    ap.add_argument("--mp3", action="store_true", help="pass audio through 128k mp3 first (same format for both classes)")
    args = ap.parse_args()

    backup = args.manifest.replace(".csv", ".backup.csv")
    if not os.path.exists(backup):
        shutil.copy(args.manifest, backup)

    files = [f for f in glob.glob(os.path.join(args.folder, "*")) if f.lower().endswith(EXTS)]
    if not files:
        raise SystemExit(f"No audio files found in {args.folder}")

    os.makedirs(os.path.join("data", "own"), exist_ok=True)
    base = ["ffmpeg", "-y", "-loglevel", "error"]
    label = 0 if args.label == "real" else 1
    system = "real" if label == 0 else "own_fake"
    rows = []
    for f in files:
        name = os.path.splitext(os.path.basename(f))[0]
        out = os.path.join("data", "own", f"{args.label}_{name}.wav")
        src = f
        with tempfile.TemporaryDirectory() as d:
            if args.mp3:
                src = os.path.join(d, "t.mp3")
                subprocess.run(base + ["-i", f, "-b:a", "128k", src], check=True)
            subprocess.run(base + ["-i", src, "-ar", "16000", "-ac", "1", out], check=True)
        rows += [{"path": out, "label": label, "system": system, "split": "train"}] * args.repeat
        print("added", args.label, name)

    df = pd.read_csv(args.manifest)
    prefix = f"data/own/{args.label}_"
    df = df[~df["path"].astype(str).str.replace("\\", "/", regex=False).str.startswith(prefix)]
    pd.concat([df, pd.DataFrame(rows)], ignore_index=True).to_csv(args.manifest, index=False)
    print(f"{len(files)} {args.label} files x {args.repeat} = {len(rows)} rows added. Backup: {backup}")


if __name__ == "__main__":
    main()
