"""Run the trained detector on any audio file (wav, mp3, m4a, flac...).

From the project folder, venv active:
  python src/predict.py --file my_audio.wav
  python src/predict.py --sample          # scores a few real and fake clips from the dataset
Options: --ckpt aug.pt (default) or baseline.pt
"""
import argparse, json, os, subprocess, tempfile
import numpy as np
import soundfile as sf
import torch
import torchaudio

from models import BaselineCNN

SR = 16000
CHUNK = 2 * SR   # 2-second windows, same as training
HOP = SR         # slide by 1 second

# must match dataset.py exactly
_lfcc = torchaudio.transforms.LFCC(
    sample_rate=SR, n_filter=80, n_lfcc=60, speckwargs={"n_fft": 512, "hop_length": 160}
)
_models = {}


def thresholds():
    """(real_max, fake_min). Uses thresholds.json from calibrate.py if present."""
    if os.path.exists("thresholds.json"):
        t = json.load(open("thresholds.json"))
        return t["real_max"], t["fake_min"]
    return 0.35, 0.65


def load_model(ckpt="aug.pt"):
    if ckpt not in _models:
        m = BaselineCNN()
        m.load_state_dict(torch.load(ckpt, map_location="cpu"))
        m.eval()
        _models[ckpt] = m
    return _models[ckpt]


def load_audio(path):
    """Decode anything to 16 kHz mono float32 (uses FFmpeg; falls back to soundfile)."""
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "x.wav")
        try:
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", path,
                            "-ar", str(SR), "-ac", "1", out], check=True)
            wav, _ = sf.read(out, dtype="float32")
        except (FileNotFoundError, subprocess.CalledProcessError):
            wav, sr = sf.read(path, dtype="float32")
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            if sr != SR:
                wav = torchaudio.functional.resample(torch.from_numpy(wav), sr, SR).numpy()
    return wav


def windows(wav):
    if len(wav) == 0:
        raise ValueError("audio is empty")
    if len(wav) < CHUNK:
        wav = np.tile(wav, int(np.ceil(CHUNK / len(wav))))[:CHUNK]
    return [wav[s:s + CHUNK] for s in range(0, len(wav) - CHUNK + 1, HOP)]


@torch.no_grad()
def analyze(path, ckpt="aug.pt"):
    wav = load_audio(path)
    feats = []
    for w in windows(wav):
        x = _lfcc(torch.from_numpy(w))
        x = (x - x.mean()) / (x.std() + 1e-6)
        feats.append(x.unsqueeze(0))
    probs = torch.sigmoid(load_model(ckpt)(torch.stack(feats))).numpy()
    mean = float(probs.mean())
    real_max, fake_min = thresholds()
    verdict = "FAKE" if mean >= fake_min else "REAL" if mean <= real_max else "UNSURE"
    return {"probs": probs.tolist(), "mean": mean, "max": float(probs.max()),
            "verdict": verdict, "seconds": len(wav) / SR}


def show(path, ckpt, truth=None):
    r = analyze(path, ckpt)
    line = f"{os.path.basename(path)}: {r['verdict']}  (fake prob {r['mean']:.2f}, {r['seconds']:.1f}s, {len(r['probs'])} windows)"
    if truth:
        line += f"   [true label: {truth}]"
    print(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file")
    ap.add_argument("--sample", action="store_true")
    ap.add_argument("--manifest", default="data/manifest.csv")
    ap.add_argument("--ckpt", default="aug.pt")
    args = ap.parse_args()

    if args.file:
        show(args.file, args.ckpt)
    elif args.sample:
        import pandas as pd
        df = pd.read_csv(args.manifest)
        df = df[df["split"] == "eval"]
        for label, name in [(0, "REAL"), (1, "FAKE")]:
            for _, row in df[df["label"] == label].sample(3, random_state=1).iterrows():
                show(row["path"], args.ckpt, truth=f"{name} ({row['system']})")
    else:
        ap.error("give --file PATH or --sample")


if __name__ == "__main__":
    main()
