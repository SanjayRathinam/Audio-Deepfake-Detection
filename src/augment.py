"""Phone-call degradation for training/testing robustness.

Usage with the dataset:
    from augment import PhoneAugment
    ds = ChunkDataset(manifest, "train", train=True, augment=PhoneAugment(p=0.7))

Fast, pure-numpy effects (band-limit, mu-law, noise, packet loss) run in-process.
Real codecs (AMR-NB, GSM, Opus, G.711) go through FFmpeg: realistic but slower,
so use them for the TEST set (see make_degraded_copy) or with a low probability in training.
"""
import os, random, subprocess, tempfile
import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt

SR = 16000


def telephone_band(wav, lo=300, hi=3400):
    sos = butter(4, [lo, hi], btype="band", fs=SR, output="sos")
    return sosfilt(sos, wav).astype(np.float32)


def mulaw(wav, mu=255):
    """G.711-style companding: squeeze to 8-bit and expand back."""
    x = np.clip(wav, -1, 1)
    c = np.sign(x) * np.log1p(mu * np.abs(x)) / np.log1p(mu)
    q = np.round((c + 1) / 2 * mu) / mu * 2 - 1
    y = np.sign(q) * ((1 + mu) ** np.abs(q) - 1) / mu
    return y.astype(np.float32)


def add_noise(wav, snr_db=None):
    snr_db = random.uniform(5, 30) if snr_db is None else snr_db
    p_sig = np.mean(wav ** 2) + 1e-10
    noise = np.random.randn(len(wav)).astype(np.float32)
    noise *= np.sqrt(p_sig / (10 ** (snr_db / 10)))
    return (wav + noise).astype(np.float32)


def packet_loss(wav, loss_rate=None, packet_ms=20):
    loss_rate = random.uniform(0.02, 0.15) if loss_rate is None else loss_rate
    n = int(SR * packet_ms / 1000)
    y = wav.copy()
    for s in range(0, len(y) - n, n):
        if random.random() < loss_rate:
            y[s:s + n] = 0.0
    return y


# (ffmpeg encoder args, file extension). 8 kHz like a real narrowband call.
CODECS = {
    "amr_nb": (["-c:a", "libopencore_amrnb", "-b:a", "12.2k"], "amr"),
    "gsm":    (["-c:a", "libgsm"], "gsm"),
    "g711_ulaw": (["-c:a", "pcm_mulaw"], "wav"),
    "g711_alaw": (["-c:a", "pcm_alaw"], "wav"),
    "opus_low":  (["-c:a", "libopus", "-b:a", "8k"], "opus"),
}


def ffmpeg_codec(wav, codec=None):
    """Encode+decode through a real codec with FFmpeg, return 16 kHz audio."""
    codec = codec or random.choice(list(CODECS))
    args, ext = CODECS[codec]
    n = len(wav)
    with tempfile.TemporaryDirectory() as d:
        src, enc, dec = (os.path.join(d, f) for f in ("in.wav", f"enc.{ext}", "dec.wav"))
        sf.write(src, wav, SR)
        base = ["ffmpeg", "-y", "-loglevel", "error"]
        subprocess.run(base + ["-i", src, "-ar", "8000", "-ac", "1"] + args + [enc], check=True)
        subprocess.run(base + ["-i", enc, "-ar", str(SR), "-ac", "1", dec], check=True)
        out, _ = sf.read(dec, dtype="float32")
    out = out[:n] if len(out) >= n else np.pad(out, (0, n - len(out)))
    return out.astype(np.float32)


class PhoneAugment:
    """Randomly applies a chain of call-like degradations with probability p."""

    def __init__(self, p=0.7, use_ffmpeg=False, ffmpeg_prob=0.3):
        self.p, self.use_ffmpeg, self.ffmpeg_prob = p, use_ffmpeg, ffmpeg_prob

    def __call__(self, wav):
        if random.random() > self.p:
            return wav
        if self.use_ffmpeg and random.random() < self.ffmpeg_prob:
            wav = ffmpeg_codec(wav)
        else:
            wav = telephone_band(wav)
            if random.random() < 0.5:
                wav = mulaw(wav)
        if random.random() < 0.7:
            wav = add_noise(wav)
        if random.random() < 0.4:
            wav = packet_loss(wav)
        peak = np.max(np.abs(wav)) + 1e-9
        return (wav / peak * 0.95).astype(np.float32) if peak > 1 else wav


if __name__ == "__main__":
    # quick self-test on 2 s of synthetic audio
    t = np.arange(2 * SR) / SR
    x = (0.3 * np.sin(2 * np.pi * 220 * t) + 0.1 * np.sin(2 * np.pi * 5000 * t)).astype(np.float32)
    for name, f in [("band", telephone_band), ("mulaw", mulaw), ("noise", add_noise), ("loss", packet_loss)]:
        y = f(x); assert y.shape == x.shape and np.isfinite(y).all(); print(name, "ok")
    y = PhoneAugment(p=1.0)(x); assert y.shape == x.shape; print("chain ok")
    try:
        for c in CODECS:
            y = ffmpeg_codec(x, c); assert y.shape == x.shape; print("ffmpeg", c, "ok")
    except Exception as e:
        print("ffmpeg test skipped/failed:", type(e).__name__)
