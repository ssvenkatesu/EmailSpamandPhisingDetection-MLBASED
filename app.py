from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from llm.explain import explain_email
from model.predict import predict_email
from preprocessing.clean_text import join_subject_body


APP_TITLE = "Email Spam & Phishing Detector"
MODEL_PATH = "model/model.pkl"
METRICS_PATH = "model/metrics.json"
ANALYSIS_DELAY_S = float(os.getenv("APP_ANALYSIS_DELAY_S", "0.4"))

_PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(dotenv_path=_PROJECT_ROOT / ".env", override=False)


def _load_metrics() -> dict | None:
    p = Path(METRICS_PATH)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


st.set_page_config(page_title=APP_TITLE, page_icon="🛡️", layout="wide")

# ---------- RED-BLACK-WHITE CUSTOM CSS (with sketch line and organic spacing) ----------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    * { font-family: 'Inter', sans-serif; }

    :root {
        --bg: #000000;
        --surface: #1a1a1a;
        --surface-2: #111111;
        --text: #ffffff;
        --muted: #cccccc;
        --border: rgba(255, 255, 255, 0.12);
        --accent: #e11d48;
        --accent-2: #9f1239;
        --good: #16a34a;
        --warn: #f59e0b;
        --bad: #e11d48;
        --pill-bg: rgba(255, 255, 255, 0.06);
    }

    .stApp { background: var(--bg); }

    .main-card {
        background: var(--surface);
        border-radius: 20px;
        padding: 2rem;
        box-shadow: 0 18px 34px -18px rgba(0, 0, 0, 0.8);
        border: 1px solid var(--border);
        margin-bottom: 1.8rem;   /* organic: 1.8rem instead of 1.5rem */
        color: var(--text);
        transition: all 0.2s ease;
    }
    .main-card:hover { box-shadow: 0 20px 38px -18px rgba(225, 29, 72, 0.25); }

    /* sketch line under title */
    .sketch-line {
        width: 70px;
        height: 2px;
        background: repeating-linear-gradient(90deg, #e11d48, #e11d48 6px, transparent 6px, transparent 12px);
        margin: 0.6rem auto 1.2rem auto;
    }

    section[data-testid="stSidebar"] {
        background: var(--surface-2);
        border-right: 1px solid var(--border);
        color: var(--text);
    }

    .chip {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        padding: 0.25rem 0.55rem;
        border-radius: 999px;
        border: 1px solid var(--border);
        background: rgba(0,0,0,0.6);
        color: var(--text);
        font-weight: 700;
        font-size: 0.85rem;
    }
    .chip.good { border-color: rgba(22,163,74,0.5); background: rgba(22,163,74,0.15); }
    .chip.warn { border-color: rgba(245,158,11,0.5); background: rgba(245,158,11,0.15); }
    .chip.bad  { border-color: rgba(225,29,72,0.5);  background: rgba(225,29,72,0.15); }

    .result-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.5rem;
        padding: 0.5rem 1rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 1.2rem;
        margin: 0.5rem 0 1rem 0;
    }
    .result-pill.good { background: rgba(22,163,74,0.15); color: #bbf7d0; border-left: 4px solid var(--good); }
    .result-pill.warn { background: rgba(245,158,11,0.15); color: #fef08a; border-left: 4px solid var(--warn); }
    .result-pill.bad  { background: rgba(225,29,72,0.15); color: #fecdd3; border-left: 4px solid var(--bad); }

    .stButton > button {
        background: linear-gradient(90deg, var(--accent), var(--accent-2));
        color: white;
        border: none;
        border-radius: 12px;
        padding: 0.6rem 1.2rem;
        font-weight: 600;
        transition: all 0.3s ease;
        box-shadow: 0 10px 24px rgba(0, 0, 0, 0.5);
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        background: linear-gradient(90deg, #be123c, #881337);
        box-shadow: 0 14px 30px rgba(225, 29, 72, 0.4);
    }

    h1, h2, h3, h4, .stMarkdown, .stMetric, label, p, span, div {
        color: var(--text);
    }
    .stTextInput input, .stTextArea textarea {
        background-color: #2a2a2a;
        color: white;
        border: 1px solid var(--border);
        border-radius: 12px;
    }
    .stTextInput input:focus, .stTextArea textarea:focus {
        border-color: var(--accent);
        box-shadow: 0 0 0 2px rgba(225, 29, 72, 0.3);
    }
    .stAlert, .stInfo {
        background-color: #2a2a2a;
        color: var(--text);
        border-left-color: var(--accent);
    }
    .caption {
        color: rgba(255,255,255,0.7);
        font-size: 0.85rem;
        text-align: center;
        margin-top: 1rem;
    }
    hr { border-color: var(--border); }
    .email-preview {
        background: #1a1a1a;
        border-radius: 12px;
        padding: 0.75rem;
        font-size: 0.85rem;
        font-family: monospace;
        border-left: 3px solid var(--accent);
        margin-top: 0.5rem;
        color: #e2e8f0;
    }
    /* dynamic confidence bar color will be set inline later */
    .stProgress > div > div > div > div {
        transition: background 0.2s ease;
    }
    .stTabs [data-baseweb="tab-list"] button {
        color: var(--text);
        background-color: transparent;
    }
    .stTabs [aria-selected="true"] {
        color: var(--accent);
        border-bottom-color: var(--accent);
    }
    .stCodeBlock {
        background-color: #0f0f0f;
        border: 1px solid var(--border);
    }
    /* human footer style */
    .human-footer {
        text-align: center;
        font-size: 0.75rem;
        color: #888;
        margin-top: 2rem;
        border-top: 1px solid var(--border);
        padding-top: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# Header with sketch line
st.markdown("""
<div style="text-align: center; margin-bottom: 1rem;">
    <h1 style="color: #ffffff;">🛡️ Email Spam & Phishing Detector</h1>
    <div class="sketch-line"></div>
    <p style="color: #cccccc; font-size: 1.05rem;">
        ML‑first detection (scikit‑learn) + LLM explanation
    </p>
</div>
""", unsafe_allow_html=True)

# ---------- SIDEBAR (with random tip) ----------
tips = [
    "💡 Tip: Spammers love exclamation marks!",
    "🎣 Phishing emails often create urgency ('verify now').",
    "🔐 Never click links in unsolicited emails — even if they look real.",
    "📧 Legitimate companies rarely ask for passwords via email.",
    "🤖 This explanation is generated by an LLM, but the classification is pure ML."
]
random_tip = random.choice(tips)

with st.sidebar:
    st.markdown("### 📊 Model Status")
    if Path(MODEL_PATH).exists():
        st.markdown('<span class="chip good">✅ Model ready</span>', unsafe_allow_html=True)
        metrics = _load_metrics()
        if metrics:
            col1, col2 = st.columns(2)
            col1.metric("Best model", metrics.get("best_model", "unknown")[:15])
          
            with st.expander("📈 Evaluation metrics"):
                st.json(metrics.get("results", {}))
    else:
        st.markdown('<span class="chip bad">❌ Model missing</span>', unsafe_allow_html=True)
        st.code("python -m model.train --data data/emails.csv", language="bash")

    st.divider()

    # QUICK EXAMPLES
    st.markdown("### 🧪 Quick Examples")
    col_ex1, col_ex2 = st.columns(2)
    with col_ex1:
        if st.button("📧 Spam", use_container_width=True):
            st.session_state["subject"] = "🎉 You've won a $1000 Amazon gift card!"
            st.session_state["body"] = "Click here to claim your prize now: http://fake-link.com"
            st.rerun()
        if st.button("🎣 Phishing", use_container_width=True):
            st.session_state["subject"] = "Urgent: Verify your bank account"
            st.session_state["body"] = "Dear customer, your account has been suspended. Please login at https://fake-bank.com/verify to restore access."
            st.rerun()
    with col_ex2:
        if st.button("✅ Safe", use_container_width=True):
            st.session_state["subject"] = "Meeting agenda for tomorrow"
            st.session_state["body"] = "Hi team, please find attached the agenda for our 10 AM sync."
            st.rerun()

    st.divider()
    st.markdown("### 🤖 LLM Configuration")
    groq_ok = bool(os.getenv("GROQ_API_KEY", "").strip())
    st.markdown(
        f'<span class="chip {"good" if groq_ok else "warn"}">Groq {"active" if groq_ok else "inactive"}</span>',
        unsafe_allow_html=True,
    )
    st.caption(f"Model: `{os.getenv('GROQ_MODEL', 'llama-3.1-8b-instant')}`")
    st.markdown('<span class="chip muted">Ollama fallback</span>', unsafe_allow_html=True)
    st.caption(f"Base URL: `{os.getenv('OLLAMA_BASE_URL', 'http://localhost:11434')}`")
    st.caption(f"Model: `{os.getenv('OLLAMA_MODEL', 'llama3.1')}`")

    st.divider()
   

# ---------- MAIN INPUT/OUTPUT ----------
col_input, col_output = st.columns(2, gap="large")

with col_input:
    with st.container():

        st.subheader("📝 Email to analyze")

        subject = st.text_input(
            "Subject",
            value=st.session_state.get("subject", ""),
            placeholder="e.g., Urgent: Verify your account",
            label_visibility="collapsed",
            key="subject_input"
        )
        body = st.text_area(
            "Body",
            value=st.session_state.get("body", ""),
            height=280,  # slightly more compact, feels human
            placeholder="Paste the email content here...",
            label_visibility="collapsed",
            key="body_input"
        )

        col_btn1, col_btn2 = st.columns(2)
        with col_btn1:
            analyze = st.button("🔍 Run Analysis", type="primary", use_container_width=True)
        with col_btn2:
            if st.button("🗑️ Clear", use_container_width=True):
                st.session_state["subject"] = ""
                st.session_state["body"] = ""
                st.rerun()

        st.markdown('</div>', unsafe_allow_html=True)

with col_output:
    with st.container():
        
        st.subheader("📋 Analysis result")

        if analyze:
            if not Path(MODEL_PATH).exists():
                st.error("❌ Model missing. Please train first.")
            else:
                preview_text = join_subject_body(subject, body)
                if preview_text:
                    with st.expander("📄 Email preview (first 300 chars)"):
                        st.markdown(f'<div class="email-preview">{preview_text[:300]}...</div>', unsafe_allow_html=True)

                with st.status("🔬 Analysing email...", expanded=True) as status:
                    status.update(label="🧠 Running ML prediction...", state="running")
                    pred = predict_email(subject, body, model_path=MODEL_PATH)
                    status.update(label="✅ ML prediction complete", state="running")

                    # Keep the UI pause configurable so automated tests can disable it.
                    if ANALYSIS_DELAY_S > 0:
                        time.sleep(ANALYSIS_DELAY_S)

                    status.update(label="🤖 Generating LLM explanation...", state="running")
                    email_text = join_subject_body(subject, body)
                    expl = explain_email(
                        email_text=email_text,
                        predicted_class=pred.label,
                        confidence=pred.confidence
                    )
                    status.update(label="✨ Analysis finished", state="complete", expanded=False)

                st.success("Analysis complete", icon="✅")
                st.toast("Ready! Check the tabs below for details.", icon="🛡️")

                label_up = pred.label.upper()
                conf_pct = pred.confidence * 100

                # Dynamic confidence bar color
                bar_color = "#e11d48" if conf_pct > 70 else "#f97316"
                st.markdown(f"""
                    <style>
                    .stProgress > div > div > div > div {{
                        background: {bar_color};
                    }}
                    </style>
                """, unsafe_allow_html=True)

                if label_up == "SPAM":
                    st.markdown(f'<div class="result-pill bad">⚠️ SPAM · {conf_pct:.1f}% confidence</div>', unsafe_allow_html=True)
                elif label_up == "PHISHING":
                    st.markdown(f'<div class="result-pill warn">🎣 PHISHING · {conf_pct:.1f}% confidence</div>', unsafe_allow_html=True)
                else:
                    st.markdown(f'<div class="result-pill good">✅ SAFE · {conf_pct:.1f}% confidence</div>', unsafe_allow_html=True)

                st.progress(conf_pct / 100, text=f"Confidence: {conf_pct:.1f}%")

                tab1, tab2, tab3 = st.tabs(["📊 Probabilities", "💡 Explanation", "📎 Raw Data"])

                with tab1:
                    prob_df = pd.DataFrame({
                        "Class": list(pred.probabilities.keys()),
                        "Probability": list(pred.probabilities.values())
                    }).sort_values("Probability", ascending=False)
                    st.bar_chart(prob_df.set_index("Class")["Probability"], height=250, use_container_width=True)
                    st.caption("Class probabilities from the scikit‑learn model")

                with tab2:
                    st.markdown("**Why was this classification made?**")
                    st.code(expl.explanation, language="markdown", line_numbers=False)
                    st.caption(f"Explanation source: {expl.provider}")

                with tab3:
                    with st.expander("📦 Raw prediction output"):
                        st.json({
                            "predicted_class": pred.label,
                            "confidence": pred.confidence,
                            "probabilities": pred.probabilities
                        })
                    with st.expander("📨 Full email text (as sent to LLM)"):
                        st.text(email_text)

        else:
            st.info("👈 Enter an email and click **Run Analysis**")
            st.caption("Or use one of the **Quick Examples** in the sidebar to get started.")

        st.markdown('</div>', unsafe_allow_html=True)

st.divider()
