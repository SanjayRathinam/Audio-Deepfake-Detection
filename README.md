# Voice Clone Detector

Real-time detection of AI-cloned voices over phone-quality audio, robust to unseen cloning systems.

## Setup (VS Code)
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Data
Download ASVspoof 2019 LA (Edinburgh DataShare or Kaggle mirror), then:
```bash
python src/make_manifest.py --root /path/to/LA --out data/manifest.csv
```

## Baseline
```bash
python src/train.py --manifest data/manifest.csv --epochs 3 --max_train 4000 --max_eval 2000   # quick CPU test
python src/train.py --epochs 10                                                                  # full run (GPU)
```

## Roadmap
1. Baseline CNN + EER  (this)
2. Phone-call degradation (src/augment.py)
3. Unseen-generator experiments (--train_systems)
4. AASIST / WavLM models
5. Streaming inference + Gradio demo
