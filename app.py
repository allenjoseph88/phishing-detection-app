import streamlit as st
import pickle
import re
import numpy as np
import pandas as pd
from scipy.sparse import hstack

# ---------- Page setup ----------
st.set_page_config(page_title="Phishing Detection & Profiling System", page_icon=":shield:", layout="centered")

# ---------- Custom styling ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600;700&family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"]  {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background-color: #0F1720;
    color: #E8EBF0;
}

.block-container {
    max-width: 780px;
    padding-top: 2.5rem;
}

/* Header */
.app-eyebrow {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.72rem;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: #7C8798;
    margin-bottom: 0.4rem;
}
.app-title {
    font-size: 1.9rem;
    font-weight: 700;
    color: #F4F6F8;
    margin-bottom: 0.2rem;
    letter-spacing: -0.01em;
}
.app-subtitle {
    color: #9AA5B4;
    font-size: 0.95rem;
    margin-bottom: 1.8rem;
    line-height: 1.5;
}

/* Text area label */
.stTextArea label {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.78rem;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #9AA5B4 !important;
}
.stTextArea textarea {
    background-color: #161F2C !important;
    border: 1px solid #2A3646 !important;
    border-radius: 6px !important;
    color: #E8EBF0 !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.88rem !important;
}
.stTextArea textarea:focus {
    border-color: #4A7CFF !important;
    box-shadow: 0 0 0 1px #4A7CFF !important;
}

/* Button */
.stButton button {
    background-color: #4A7CFF !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 6px !important;
    font-weight: 600 !important;
    padding: 0.55rem 1.6rem !important;
    font-size: 0.92rem !important;
    letter-spacing: 0.01em;
}
.stButton button:hover {
    background-color: #3A6AEF !important;
}

/* Verdict card */
.verdict-card {
    border-radius: 10px;
    padding: 1.6rem 1.8rem;
    margin: 1.6rem 0 1.2rem 0;
    border: 1px solid;
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 1rem;
}
.verdict-high {
    background: linear-gradient(135deg, rgba(232,84,62,0.14), rgba(232,84,62,0.05));
    border-color: rgba(232,84,62,0.35);
}
.verdict-medium {
    background: linear-gradient(135deg, rgba(232,167,62,0.14), rgba(232,167,62,0.05));
    border-color: rgba(232,167,62,0.35);
}
.verdict-safe {
    background: linear-gradient(135deg, rgba(74,155,127,0.14), rgba(74,155,127,0.05));
    border-color: rgba(74,155,127,0.35);
}
.verdict-label {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.72rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    opacity: 0.75;
    margin-bottom: 0.3rem;
}
.verdict-title {
    font-size: 1.5rem;
    font-weight: 700;
    color: #F4F6F8;
}
.verdict-prob {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 2.1rem;
    font-weight: 700;
    color: #F4F6F8;
    text-align: right;
}
.verdict-prob-label {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.68rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #9AA5B4;
    text-align: right;
}

/* Confidence gauge */
.gauge-track {
    width: 100%;
    height: 8px;
    background-color: #202B3A;
    border-radius: 4px;
    overflow: hidden;
    margin: 1.4rem 0 0.3rem 0;
}
.gauge-fill {
    height: 100%;
    border-radius: 4px;
}
.gauge-labels {
    display: flex;
    justify-content: space-between;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.68rem;
    color: #7C8798;
    letter-spacing: 0.04em;
}

/* Section headers */
.section-header {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.75rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #7C8798;
    margin: 1.8rem 0 0.7rem 0;
    padding-bottom: 0.5rem;
    border-bottom: 1px solid #202B3A;
}

/* Reason list */
.reason-item {
    display: flex;
    align-items: flex-start;
    gap: 0.7rem;
    padding: 0.55rem 0;
    border-bottom: 1px solid #1A2432;
    font-size: 0.88rem;
    color: #C7CEDB;
}
.reason-item:last-child { border-bottom: none; }
.reason-tag {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.68rem;
    padding: 0.15rem 0.5rem;
    border-radius: 4px;
    white-space: nowrap;
    font-weight: 600;
}
.reason-tag-flag { background-color: rgba(232,84,62,0.18); color: #F0866F; }
.reason-tag-info { background-color: rgba(74,124,255,0.18); color: #7FA0FF; }

/* Info grid (genre/dept/action) */
.info-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 0.9rem;
    margin: 0.8rem 0;
}
.info-box {
    background-color: #161F2C;
    border: 1px solid #202B3A;
    border-radius: 8px;
    padding: 0.9rem 1.1rem;
}
.info-box-label {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.66rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #7C8798;
    margin-bottom: 0.3rem;
}
.info-box-value {
    font-size: 1.0rem;
    font-weight: 600;
    color: #F4F6F8;
}

/* Action panel */
.action-panel {
    border-radius: 8px;
    padding: 1.1rem 1.3rem;
    margin-top: 0.8rem;
    border-left: 3px solid;
    font-size: 0.9rem;
    line-height: 1.6;
}
.action-critical { background-color: rgba(232,84,62,0.08); border-color: #E8543E; color: #F0C4BC; }
.action-review { background-color: rgba(232,167,62,0.08); border-color: #E8A73E; color: #F0DBB0; }
.action-low { background-color: rgba(122,133,150,0.08); border-color: #7C8798; color: #C7CEDB; }

/* Model metrics footer */
.metrics-row {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 0.7rem;
    margin-top: 0.6rem;
}
.metric-box {
    background-color: #131B26;
    border: 1px solid #202B3A;
    border-radius: 6px;
    padding: 0.7rem;
    text-align: center;
}
.metric-value {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 1.15rem;
    font-weight: 700;
    color: #F4F6F8;
}
.metric-label {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.62rem;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #7C8798;
    margin-top: 0.15rem;
}
.model-note {
    font-size: 0.8rem;
    color: #7C8798;
    margin-top: 0.7rem;
    line-height: 1.5;
}
</style>
""", unsafe_allow_html=True)

# ---------- Model metrics (from notebook evaluation — update if retrained) ----------
MODEL_METRICS = {
    "name": "XGBoost Classifier",
    "accuracy": 0.966,
    "precision": 0.949,
    "recall": 0.966,
    "f1": 0.957,
}

HIGH_RISK_GENRES = ['Loan/Credit/Mortgage Scam', 'Counterfeit/OEM Software Scam', 'Banking/Lottery/Advance-Fee Scam']

# ---------- Load models (cached so they only load once) ----------
@st.cache_resource
def load_models():
    with open("models/xgb_model.pkl", "rb") as f:
        xgb_model = pickle.load(f)
    with open("models/tfidf_vectorizer.pkl", "rb") as f:
        tfidf_vectorizer = pickle.load(f)
    with open("models/kmeans_model.pkl", "rb") as f:
        kmeans_model = pickle.load(f)
    with open("models/cluster_genre_map.pkl", "rb") as f:
        cluster_genre_map = pickle.load(f)
    return xgb_model, tfidf_vectorizer, kmeans_model, cluster_genre_map

@st.cache_resource
def load_embedding_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer("all-MiniLM-L6-v2")

xgb_model, tfidf_vectorizer, kmeans_model, cluster_genre_map = load_models()
embed_model = load_embedding_model()

# ---------- Pipeline functions (mirrors the notebook) ----------
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'<.*?>', ' ', text)
    text = re.sub(r'http\S+|www\S+', ' URL ', text)
    text = re.sub(r'[^a-z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

URGENCY_WORDS = ['verify now', 'account suspended', 'act immediately', 'urgent',
                  'click here', 'confirm your', 'limited time', 'act now',
                  'password expire', 'unusual activity', 'suspended', 'immediately']

def extract_handcrafted_features(text):
    text = str(text)
    text_lower = text.lower()
    features = {}
    features['url_count'] = len(re.findall(r'http\S+|www\S+', text_lower))
    features['urgency_count'] = sum(text_lower.count(w) for w in URGENCY_WORDS)
    features['html_tag_count'] = len(re.findall(r'<[^>]+>', text))
    words = text.split()
    caps_words = [w for w in words if w.isupper() and len(w) > 1]
    features['caps_ratio'] = len(caps_words) / len(words) if words else 0
    features['exclamation_count'] = text.count('!')
    features['text_length'] = len(text)
    return features

def infer_target_department(text):
    text_lower = str(text).lower()
    if any(w in text_lower for w in ['invoice', 'wire transfer', 'stock', 'securities', 'investment', 'market', 'shares']):
        return 'Finance'
    elif any(w in text_lower for w in ['loan', 'mortgage', 'credit', 'refinance', 'debt']):
        return 'Finance'
    elif any(w in text_lower for w in ['login', 'password', 'account', 'verify', 'reset your']):
        return 'IT / General Staff'
    elif any(w in text_lower for w in ['software', 'license', 'download', 'windows', 'adobe', 'microsoft']):
        return 'IT / Procurement'
    elif any(w in text_lower for w in ['hr policy', 'benefits', 'payroll', 'employee']):
        return 'HR'
    elif any(w in text_lower for w in ['prize', 'winner', 'lottery', 'claim your']):
        return 'General Staff (Consumer-targeted)'
    else:
        return 'General Staff / Unclassified'

def recommend_action(genre, department, phishing_prob):
    if phishing_prob >= 0.9 and genre in HIGH_RISK_GENRES:
        return f"Auto-quarantine + alert {department}", "critical"
    elif phishing_prob >= 0.9:
        return "Auto-quarantine", "critical"
    elif phishing_prob >= 0.6:
        return "Flag for manual review", "review"
    else:
        return "Low priority — log only", "low"

ACTION_STEPS = {
    "critical": [
        "Do not click any links or open attachments in this email.",
        "Report it to your IT/security team using the official phishing-report channel.",
        "Delete it after reporting — do not forward it to colleagues informally.",
        "If you already clicked a link or entered credentials, change that password immediately and notify IT.",
    ],
    "review": [
        "Avoid clicking links until a security reviewer confirms it's safe.",
        "Verify the sender through a separate channel (phone, known contact) if it claims to be from someone you know.",
        "Forward to your security team for review rather than deleting outright.",
    ],
    "low": [
        "Likely safe, but stay cautious with any embedded links.",
        "No urgent action required — mark as spam if unwanted.",
    ],
}

def build_reasons(handcrafted, phishing_prob):
    reasons = []
    if handcrafted['url_count'] > 0:
        reasons.append(("flag", f"Contains {handcrafted['url_count']} link(s) — common in credential-harvesting attempts"))
    if handcrafted['urgency_count'] > 0:
        reasons.append(("flag", f"Uses {handcrafted['urgency_count']} urgency phrase(s) (e.g. 'act now', 'verify now') — a pressure tactic"))
    if handcrafted['caps_ratio'] > 0.05:
        reasons.append(("flag", f"Unusually high use of ALL-CAPS words ({handcrafted['caps_ratio']:.0%} of words) — often used to grab attention"))
    if handcrafted['exclamation_count'] >= 2:
        reasons.append(("flag", f"{handcrafted['exclamation_count']} exclamation marks — exaggerated tone typical of scam emails"))
    if handcrafted['html_tag_count'] > 5:
        reasons.append(("flag", "Heavily formatted with HTML — often used to mimic real company emails"))
    if not reasons:
        reasons.append(("info", "No strong red-flag signals detected in the handcrafted feature set"))
    reasons.append(("info", f"Overall pattern match against training data: {phishing_prob:.1%} similarity to known phishing emails"))
    return reasons

# ---------- Header ----------
st.markdown('<div class="app-eyebrow">Email Threat Analysis</div>', unsafe_allow_html=True)
st.markdown('<div class="app-title">Phishing Detection & Profiling</div>', unsafe_allow_html=True)
st.markdown('<div class="app-subtitle">Paste an email\'s text to check whether it\'s likely phishing, see why, and get a recommended next step.</div>', unsafe_allow_html=True)

email_text = st.text_area("Email text", height=200, placeholder="Paste the full email body here...", label_visibility="visible")

analyze = st.button("Analyze Email", type="primary")

if analyze:
    if not email_text.strip():
        st.warning("Please paste some email text first.")
    else:
        with st.spinner("Analyzing..."):
            cleaned = clean_text(email_text)
            handcrafted = extract_handcrafted_features(email_text)
            handcrafted_cols = ['url_count', 'urgency_count', 'html_tag_count', 'caps_ratio', 'exclamation_count', 'text_length']
            X_handcrafted = np.array([[handcrafted[c] for c in handcrafted_cols]])
            X_tfidf = tfidf_vectorizer.transform([cleaned])
            X_combined = hstack([X_tfidf, X_handcrafted])
            phishing_prob = float(xgb_model.predict_proba(X_combined)[0, 1])
            is_phishing = phishing_prob >= 0.5

        # ---------- Verdict card ----------
        if phishing_prob >= 0.9:
            verdict_class, verdict_label, verdict_title, gauge_color = "verdict-high", "High Risk", "Likely Phishing", "#E8543E"
        elif phishing_prob >= 0.5:
            verdict_class, verdict_label, verdict_title, gauge_color = "verdict-medium", "Moderate Risk", "Possibly Phishing", "#E8A73E"
        else:
            verdict_class, verdict_label, verdict_title, gauge_color = "verdict-safe", "Low Risk", "Likely Legitimate", "#4A9B7F"

        st.markdown(f"""
        <div class="verdict-card {verdict_class}">
            <div>
                <div class="verdict-label">{verdict_label}</div>
                <div class="verdict-title">{verdict_title}</div>
            </div>
            <div>
                <div class="verdict-prob">{phishing_prob:.1%}</div>
                <div class="verdict-prob-label">Phishing Confidence</div>
            </div>
        </div>
        <div class="gauge-track">
            <div class="gauge-fill" style="width: {phishing_prob*100:.1f}%; background-color: {gauge_color};"></div>
        </div>
        <div class="gauge-labels"><span>0% — Safe</span><span>100% — Phishing</span></div>
        """, unsafe_allow_html=True)

        # ---------- Reasons ----------
        st.markdown('<div class="section-header">Why this verdict</div>', unsafe_allow_html=True)
        reasons = build_reasons(handcrafted, phishing_prob)
        reasons_html = ""
        for tag, text in reasons:
            tag_class = "reason-tag-flag" if tag == "flag" else "reason-tag-info"
            tag_text = "SIGNAL" if tag == "flag" else "INFO"
            reasons_html += f'<div class="reason-item"><span class="reason-tag {tag_class}">{tag_text}</span><span>{text}</span></div>'
        st.markdown(reasons_html, unsafe_allow_html=True)

        # ---------- Attack profile (only if flagged) ----------
        if is_phishing:
            embedding = embed_model.encode([cleaned[:500]])
            cluster_id = int(kmeans_model.predict(embedding)[0])
            genre = cluster_genre_map.get(cluster_id, "Unclassified")
            department = infer_target_department(cleaned)
            action_text, action_severity = recommend_action(genre, department, phishing_prob)

            st.markdown('<div class="section-header">Attack Profile</div>', unsafe_allow_html=True)
            st.markdown(f"""
            <div class="info-grid">
                <div class="info-box">
                    <div class="info-box-label">Attack Genre</div>
                    <div class="info-box-value">{genre}</div>
                </div>
                <div class="info-box">
                    <div class="info-box-label">Likely Target</div>
                    <div class="info-box-value">{department}</div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown('<div class="section-header">Recommended Action</div>', unsafe_allow_html=True)
            action_class = f"action-{action_severity}"
            steps_html = "".join([f"<li>{s}</li>" for s in ACTION_STEPS[action_severity]])
            st.markdown(f"""
            <div class="action-panel {action_class}">
                <strong>{action_text}</strong>
                <ul style="margin-top:0.6rem; padding-left:1.2rem;">{steps_html}</ul>
            </div>
            """, unsafe_allow_html=True)

        # ---------- Model info ----------
        st.markdown('<div class="section-header">Model Details</div>', unsafe_allow_html=True)
        st.markdown(f"""
        <div class="metrics-row">
            <div class="metric-box"><div class="metric-value">{MODEL_METRICS['accuracy']:.1%}</div><div class="metric-label">Accuracy</div></div>
            <div class="metric-box"><div class="metric-value">{MODEL_METRICS['precision']:.1%}</div><div class="metric-label">Precision</div></div>
            <div class="metric-box"><div class="metric-value">{MODEL_METRICS['recall']:.1%}</div><div class="metric-label">Recall</div></div>
            <div class="metric-box"><div class="metric-value">{MODEL_METRICS['f1']:.1%}</div><div class="metric-label">F1 Score</div></div>
        </div>
        <div class="model-note">Predicted using <strong>{MODEL_METRICS['name']}</strong>, trained on a combined dataset of 47,079 emails (TF-IDF text features + handcrafted signals). Metrics reported on the phishing class of a held-out test set.</div>
        """, unsafe_allow_html=True)

st.markdown('<div style="margin-top:2.5rem; color:#4A5568; font-size:0.78rem; text-align:center;">Built as part of a phishing detection & victim-profiling project · Not a substitute for enterprise-grade email security</div>', unsafe_allow_html=True)
