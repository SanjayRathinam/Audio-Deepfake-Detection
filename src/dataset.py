import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torchaudio
from torch.utils.data import Dataset

SR = 16000
CHUNK_SEC = 2.0
CHUNK = int(SR * CHUNK_SEC)


def fix_length(wav: np.ndarray, train: bool) -> np.ndarray:
    """Random crop (train) / first chunk (eval); repeat-pad short clips."""
    if len(wav) < CHUNK:
        wav = np.tile(wav, int(np.ceil(CHUNK / len(wav))))
    start = np.random.randint(0, len(wav) - CHUNK + 1) if train else 0
    return wav[start:start + CHUNK]


class ChunkDataset(Dataset):
    """Returns (LFCC features [1, n_lfcc*3, T], label)."""

    def __init__(self, manifest_csv, split=None, systems=None, train=False, augment=None, max_items=None):
        df = pd.read_csv(manifest_csv)
        if split is not None:
            df = df[df["split"] == split]
        if systems is not None:  # e.g. keep only some generators (+ real) for unseen-generator tests
            df = df[df["system"].isin(list(systems) + ["real"])]
        if max_items:
            df = df.sample(min(max_items, len(df)), random_state=0)
        self.df = df.reset_index(drop=True)
        self.train = train
        self.augment = augment  # callable(np.ndarray) -> np.ndarray, e.g. phone-call degradation
        self.lfcc = torchaudio.transforms.LFCC(
            sample_rate=SR, n_filter=80, n_lfcc=60, speckwargs={"n_fft": 512, "hop_length": 160}
        )

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        wav, sr = sf.read(row["path"], dtype="float32")
        assert sr == SR, f"expected {SR} Hz, got {sr}"
        wav = fix_length(wav, self.train)
        if self.augment is not None:
            wav = self.augment(wav)
        x = self.lfcc(torch.from_numpy(wav))          # [60, T]
        x = (x - x.mean()) / (x.std() + 1e-6)
        return x.unsqueeze(0), torch.tensor(row["label"], dtype=torch.float32)
