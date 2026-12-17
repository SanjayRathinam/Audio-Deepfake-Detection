"""Presentation UI for the Voice Clone Detector.
Run from the project folder:  python src/demo.py   (opens in your browser)
"""
import glob
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import gradio as gr

from predict import analyze

MANIFEST = "data/manifest.csv"
CKPTS = sorted(glob.glob("*.pt")) or ["aug.pt"]
DEFAULT = "aug.pt" if "aug.pt" in CKPTS else CKPTS[0]
COLORS = {"FAKE": "#c62828", "REAL": "#2e7d32", "UNSURE": "#ef6c00"}


def badge(verdict, mean):
    return (f"<div style='padding:24px;border-radius:12px;background:{COLORS[verdict]};color:white;text-align:center'>"
            f"<div style='font-size:42px;font-weight:700'>{verdict}</div>"
            f"<div style='font-size:18px'>Average fake probability: {mean*100:.0f}%</div></div>")


def message(text):
    return f"<div style='padding:20px;border-radius:12px;background:#455a64;color:white;text-align:center;font-size:18px'>{text}</div>"


def timeline(probs):
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.axhspan(0.35, 0.65, color="orange", alpha=0.15, label="unsure zone")
    ax.axhline(0.5, ls="--", lw=0.8, color="gray")
    ax.plot(range(len(probs)), probs, marker="o", color="#1565c0")
    ax.set_ylim(0, 1)
    ax.set_xlabel("window start (seconds)")
    ax.set_ylabel("fake probability")
    ax.set_title("Score for each 2-second window")
    ax.legend(loc="upper right")
    fig.tight_layout()
    return fig


def run(path, ckpt):
    if path is None:
        return message("Upload or record audio first."), None, ""
    try:
        r = analyze(path, ckpt)
    except Exception as e:
        return message(f"Could not process this audio: {e}"), None, ""
    detail = (f"Model: {ckpt}\nLength: {r['seconds']:.1f} s, {len(r['probs'])} windows\n"
              f"Average fake probability: {r['mean']:.2f}\nHighest window: {r['max']:.2f}\n"
              f"Thresholds (not calibrated): REAL <= 0.35, FAKE >= 0.65")
    return badge(r["verdict"], r["mean"]), timeline(r["probs"]), detail


def sample(kind):
    try:
        df = pd.read_csv(MANIFEST)
        df = df[(df["split"] == "eval") & (df["label"] == (0 if kind == "REAL" else 1))]
        row = df.sample(1).iloc[0]
        return row["path"], f"Dataset clip. True label: {kind} (source: {row['system']})"
    except Exception as e:
        return None, f"Could not load a sample: {e}"


RESULTS = """
### Experiment results (EER, lower is better; 50% = guessing)
Evaluated on the same 1,000 clips from the ASVspoof 2019 LA eval split, which includes generators not seen in training.

| Model | Clean audio | Real phone codecs |
|---|---|---|
| Baseline CNN (4,000 clips, 3 epochs) | 20.87% | 50.82% |
| Control CNN (8,000 clips, 6 epochs, no augmentation) | 17.34% | 50.57% |
| **CNN + phone-call augmentation** (8,000 clips, 6 epochs) | **17.12%** | **27.38%** |

**Findings**
1. Error rises about 7x on unseen generators (3% on seen, about 21% on unseen).
2. A detector trained on clean audio drops to guessing level on phone-codec audio.
3. Phone augmentation cuts that error from about 51% to 27% without hurting clean-audio performance.

**Limitations:** one run per model on 1,000-clip samples, a small CNN, English speech only, and some generators (A12, A13) still fool it. A real voice recorded on a phone can come out UNSURE because the training speech is clean studio audio.
"""

HOW = """
### How it works
`Audio -> 2-second windows -> LFCC features -> CNN -> fake probability per window -> average -> REAL / UNSURE / FAKE`

- **Data:** ASVspoof 2019 LA (real speech plus fakes from 19 generators)
- **Phone-call augmentation:** codecs (AMR, GSM, G.711, Opus) via FFmpeg, plus noise and packet loss
- **Metric:** EER (error rate where missed fakes equal false alarms)
- **Research question:** how much does a detector degrade on unseen cloners and phone audio, and can augmentation close the gap?
"""

with gr.Blocks(title="Voice Clone Detector") as app:
    gr.Markdown("# Voice Clone Detector\nResearch prototype: is this voice real or AI-cloned?")
    with gr.Tabs():
        with gr.Tab("Detect"):
            with gr.Row():
                with gr.Column():
                    audio = gr.Audio(sources=["upload", "microphone"], type="filepath", label="Audio")
                    ckpt = gr.Dropdown(CKPTS, value=DEFAULT, label="Model")
                    btn = gr.Button("Analyze", variant="primary")
                    gr.Markdown("**Try a dataset clip**")
                    with gr.Row():
                        b_real = gr.Button("Random REAL clip")
                        b_fake = gr.Button("Random FAKE clip")
                    truth = gr.Textbox(label="Clip info", interactive=False)
                with gr.Column():
                    verdict = gr.HTML()
                    plot = gr.Plot()
                    detail = gr.Textbox(label="Details", lines=5, interactive=False)
            btn.click(run, [audio, ckpt], [verdict, plot, detail])
            b_real.click(lambda: sample("REAL"), None, [audio, truth])
            b_fake.click(lambda: sample("FAKE"), None, [audio, truth])
        with gr.Tab("Results"):
            gr.Markdown(RESULTS)
        with gr.Tab("How it works"):
            gr.Markdown(HOW)

app.launch(inbrowser=True)
