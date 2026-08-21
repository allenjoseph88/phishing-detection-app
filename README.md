# Phishing Detection & Profiling System

A machine learning system that detects phishing emails, classifies them by attack genre, identifies the likely target department, and recommends a response action — with a live web interface for real-time analysis.

**[Live Demo](#)** · **[Notebook](notebooks/projectdone.ipynb)**

---

## Overview

This project goes beyond binary phishing classification. Given raw email text, it answers four questions:

1. **Is this phishing?** — classification with a confidence score
2. **Why?** — which specific signals (URLs, urgency language, formatting) drove the decision
3. **What kind of attack is it?** — genre classification via unsupervised clustering (e.g. credential scam, software piracy scam, investment fraud)
4. **What should happen next?** — a recommended action, from auto-quarantine to manual review, along with concrete prevention steps

## How it works

```
Email text
    │
    ├─▶ Text cleaning + handcrafted feature extraction
    │      (URL count, urgency phrases, HTML density, caps ratio, etc.)
    │
    ├─▶ TF-IDF vectorization
    │
    ├─▶ XGBoost classifier ──▶ Phishing probability
    │
    └─▶ (if flagged) Sentence embedding + KMeans clustering
              │
              ├─▶ Attack genre
              ├─▶ Rule-based target department mapping
              └─▶ Policy engine ──▶ Recommended action
```

## Model performance

Trained on a combined dataset of 47,079 emails from multiple public sources, evaluated on a held-out test set:

| Model | Accuracy | Precision (phishing) | Recall (phishing) | F1 (phishing) |
|---|---|---|---|---|
| Logistic Regression | 96.1% | 90.6% | 94.8% | 0.950 |
| Random Forest | 96.5% | 94.4% | 96.0% | 0.954 |
| **XGBoost (final)** | **96.6%** | **94.9%** | **96.6%** | **0.957** |

Evaluation prioritizes precision/recall/F1 on the phishing class over raw accuracy, given class imbalance in the dataset — a naive "always legitimate" classifier would still score well on accuracy alone while catching zero phishing emails.

## Attack genres identified

Unsupervised clustering (sentence embeddings + KMeans) on the phishing subset surfaced six recurring genres:

- Pharmaceutical / Product Spam
- Banking / Lottery / Advance-Fee Scam
- Business / Marketing Spam
- Loan / Credit / Mortgage Scam
- Counterfeit / OEM Software Scam
- Mobile / Generic Click-bait Spam

Each genre is mapped to a likely target department (e.g. Loan/Mortgage scams → Finance, Software scams → IT/Procurement) using rule-based keyword matching, informing the recommended response action.

## Project structure

```
phishing-detection-app/
├── app.py                      # Streamlit web application
├── requirements.txt            # Python dependencies
├── models/
│   ├── xgb_model.pkl            # Trained XGBoost classifier
│   ├── tfidf_vectorizer.pkl     # Fitted TF-IDF vectorizer
│   ├── kmeans_model.pkl         # Fitted KMeans clustering model
│   └── cluster_genre_map.pkl    # Cluster ID → genre label mapping
└── notebooks/
    └── projectdone.ipynb        # Full training & analysis pipeline
```

## Running locally

```bash
git clone https://github.com/allenjoseph88/phishing-detection-app.git
cd phishing-detection-app

python3 -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

The app will open at `localhost:8501`.

## Tech stack

- **Modeling:** scikit-learn, XGBoost, sentence-transformers
- **Interface:** Streamlit
- **Data:** Combined public phishing/spam email datasets (Kaggle)

## Limitations

- Target department mapping is rule-based (keyword matching), not learned from labeled organizational data.
- Attack genre labels were assigned by manually inspecting cluster content, not validated against ground-truth attack-type annotations.
- The training data skews toward general spam/scam content rather than narrowly-targeted modern phishing (e.g. fake login pages), which shapes the genre taxonomy above.
- This is a research/portfolio project, not a production email security product.

## License

MIT
