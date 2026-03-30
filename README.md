# FeedbackLens — Customer Feedback Theme Analyzer

An end-to-end NLP pipeline that detects hidden themes in customer reviews, scores them for sentiment and importance, benchmarks multiple algorithms head-to-head, and visualises everything in an interactive web dashboard.

---

## Project Structure

```
feedback-analyzer/
├── backend/
│   └── pipeline.py          # Full NLP pipeline (zero ML deps beyond NumPy)
├── dashboard/
│   ├── index.html           # Interactive web dashboard
│   └── dashboard_data.json  # Pre-computed results for the dashboard
├── data/
│   └── results.json         # Full pipeline output
└── README.md
```

---

## Quick Start

### 1. Run the pipeline
```bash
pip install numpy
python3 backend/pipeline.py
```
This generates 400 synthetic reviews, runs all three models, and writes results to `data/`.

### 2. Open the dashboard
Just open `dashboard/index.html` in any browser. No server needed.

---

## What It Does

### Theme Detection (3 Models)
| Model | Algorithm | Notes |
|-------|-----------|-------|
| **NMF** | Non-negative Matrix Factorization on TF-IDF | Best coherence in tests |
| **LDA** | Latent Dirichlet Allocation — Collapsed Gibbs Sampler | Probabilistic topic assignments |
| **K-Means** | K-Means on normalized TF-IDF vectors | Fastest — converges in milliseconds |

All three are implemented **from scratch** using only NumPy — no Gensim, no scikit-learn.

### Scoring
- **Coherence score** — UMass approximation to rank topic quality
- **Sentiment per theme** — custom lexicon-based scoring
- **Importance score** — `doc_count × (1 + avg_sentiment)` to surface high-impact themes

### Performance Benchmarking
Side-by-side comparison of runtime, coherence, topic count, and coverage.

### Dashboard Pages
1. **Overview** — KPI stats, topic volume, star distribution, sentiment by theme
2. **Theme Analysis** — Interactive topic cards, keyword word clouds, per-topic metrics
3. **Sentiment Trends** — Monthly trend line, sentiment distribution donut, heatmap
4. **Benchmark** — Runtime/coherence/topic charts, head-to-head comparison table
5. **Review Explorer** — Filterable review feed with sentiment and topic labels

---

## Tech Stack
- **Backend**: Python 3, NumPy only
- **Frontend**: Vanilla HTML/CSS/JS + Chart.js
- **Fonts**: Syne (display) + JetBrains Mono (data)
- **No frameworks, no build step, no install required for the dashboard**

---

## Sample Results

```
NMF:     coherence = -1.617  |  runtime = 0.19s  ← Best coherence
LDA:     coherence = -2.115  |  runtime = 2.82s
K-Means: coherence = -1.792  |  runtime = 0.06s  ← Fastest
```

8 themes detected across 400 reviews:
- 🚚 Delivery & Shipping
- 🔋 Battery & Power
- ⭐ Build Quality
- 🎧 Customer Service
- 💰 Price & Value
- 📱 UI & Design
- ⚡ Performance
- 📦 Packaging

---

## Extending This Project
- Swap the synthetic data for real Amazon/Kaggle reviews
- Add BERTopic for transformer-based topic modelling
- Plug in VADER or a Hugging Face sentiment pipeline
- Deploy dashboard via Streamlit or Gradio
- Export results to Power BI / Tableau via CSV
