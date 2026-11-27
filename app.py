"""Multilingual review sentiment: Hugging Face models served with Streamlit."""
import pandas as pd
import streamlit as st
from transformers import pipeline

portfolio = "https://nepal-adel-ali.streamlit.app"
github = "https://github.com/nepal-aly"
linkedin = "https://www.linkedin.com/in/nepal-aly-data"
huggingface = "https://huggingface.co/NepalAdel"
photo_url = "https://raw.githubusercontent.com/nepal-aly/nepal-portfolio-app/main/data/nepal_photo.webp"

MODELS = {
    "Multilingual DistilBERT (Arabic, English and more)": {
        "id": "lxyuan/distilbert-base-multilingual-cased-sentiments-student",
        "about": "A multilingual DistilBERT that labels text as positive, neutral or negative. "
                 "It was trained on reviews in 12 languages, including Arabic, English, French, German and Spanish.",
    },
    "DistilBERT (English only)": {
        "id": "distilbert/distilbert-base-uncased-finetuned-sst-2-english",
        "about": "An English DistilBERT trained on movie-review sentences. It only knows positive and negative, "
                 "so it is here to compare with the multilingual model.",
    },
}

EXAMPLES = [
    "The flight left on time and the crew was very friendly.",
    "Our plane sat at the gate for two hours and nobody told us why.",
    "الرحلة كانت ممتازة والطاقم كان محترم جداً.",
    "الطائرة تأخرت ساعتين ولم يخبرنا أحد بالسبب.",
    "الرحلة كانت عادية.",
    "Le vol était parfait et l'équipage très gentil.",
    "El asiento estaba roto y la comida fría.",
    "The flight was okay, nothing special.",
]

COLORS = {"Positive": "#2fa58e", "Neutral": "#94a3b8", "Negative": "#d1495b"}

st.set_page_config(page_title="Multilingual Sentiment Analysis | Nepal Adel Ali", layout="centered")

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800&family=Cairo:wght@400;600;700&display=swap');
    html, body, [class*="css"], p, li, h1, h2, h3, textarea { font-family: 'Inter', 'Cairo', sans-serif; }
    .block-container { padding-top: 3rem; max-width: 900px; }
    section[data-testid="stSidebar"] { background: #162a2f; }
    section[data-testid="stSidebar"] * { color: #e6eef8 !important; }
    section[data-testid="stSidebar"] a { color: #dff3ee !important; }
    section[data-testid="stSidebar"] code { background: rgba(255,255,255,0.12) !important; color: #dff3ee !important; }
    textarea { unicode-bidi: plaintext; }
    .hero { background: linear-gradient(135deg, #162a2f 0%, #2fa58e 100%); border-radius: 18px; padding: 34px 36px;
            color: #ffffff; display: flex; justify-content: space-between; align-items: center; gap: 20px; margin-bottom: 18px; }
    .hero h1 { color: #ffffff; font-size: 2.1rem; font-weight: 800; margin: 0 0 8px 0; padding: 0; line-height: 1.2; }
    .hero p { color: #e6eef8; font-size: 1rem; line-height: 1.6; margin: 0 0 14px 0; }
    .badge { display: inline-block; background: rgba(255,255,255,0.16); border: 1px solid rgba(255,255,255,0.35);
             border-radius: 999px; padding: 5px 14px; font-size: 0.85rem; font-weight: 600; }
    .hero svg { flex-shrink: 0; }
    @media (max-width: 700px) { .hero svg { display: none; } }
    .pill { display: inline-block; background: #dff3ee; color: #1b6b5c; border-radius: 999px; padding: 3px 11px;
            font-size: 0.8rem; font-weight: 600; margin: 0 6px 6px 0; }
    .result { border-radius: 14px; padding: 20px 22px; color: #ffffff; margin: 10px 0 14px 0; }
    .result .label { font-size: 1.6rem; font-weight: 800; }
    .result .sure { font-size: 0.95rem; opacity: 0.9; }
    .bar-row { display: flex; align-items: center; gap: 10px; margin: 6px 0; font-size: 0.9rem; color: #334155; }
    .bar-row .name { width: 80px; font-weight: 600; }
    .bar-row .track { flex: 1; background: #eef2f7; border-radius: 999px; height: 12px; overflow: hidden; }
    .bar-row .fill { height: 12px; border-radius: 999px; }
    .bar-row .value { width: 56px; text-align: right; }
    .stat { background: #f4faf8; border: 1px solid #e2e8f0; border-radius: 14px; padding: 14px 16px; }
    .stat .value { font-size: 1.5rem; font-weight: 800; }
    .stat .name { font-size: 0.85rem; color: #64748b; }
    .author { display: flex; align-items: center; gap: 18px; border: 1px solid #e2e8f0; border-radius: 16px;
              padding: 18px 22px; margin-top: 34px; background: #ffffff; }
    .author img { width: 76px; height: 76px; border-radius: 50%; object-fit: cover; object-position: top;
                  background: linear-gradient(135deg, #162a2f, #2fa58e); }
    .author .by { font-size: 0.78rem; font-weight: 700; letter-spacing: 0.08em; color: #2fa58e; text-transform: uppercase; }
    .author .name { font-size: 1.15rem; font-weight: 700; color: #162a2f; }
    .author a { color: #2fa58e; font-weight: 600; text-decoration: none; margin-right: 14px; font-size: 0.9rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

hero_art = """
<svg width="170" height="130" viewBox="0 0 170 130" xmlns="http://www.w3.org/2000/svg">
  <rect x="6" y="10" width="104" height="44" rx="14" fill="rgba(255,255,255,0.18)" stroke="rgba(255,255,255,0.5)"/>
  <circle cx="30" cy="32" r="11" fill="#dff3ee"/>
  <path d="M25 33 q5 6 10 0" stroke="#1b6b5c" stroke-width="2.4" fill="none" stroke-linecap="round"/>
  <rect x="48" y="25" width="50" height="6" rx="3" fill="rgba(255,255,255,0.75)"/>
  <rect x="48" y="35" width="34" height="6" rx="3" fill="rgba(255,255,255,0.45)"/>
  <rect x="58" y="70" width="104" height="44" rx="14" fill="rgba(255,255,255,0.10)" stroke="rgba(255,255,255,0.4)"/>
  <circle cx="138" cy="92" r="11" fill="#f8d7dc"/>
  <path d="M133 96 q5 -6 10 0" stroke="#a3293f" stroke-width="2.4" fill="none" stroke-linecap="round"/>
  <rect x="70" y="85" width="50" height="6" rx="3" fill="rgba(255,255,255,0.65)"/>
  <rect x="86" y="95" width="34" height="6" rx="3" fill="rgba(255,255,255,0.4)"/>
</svg>
"""


@st.cache_resource(show_spinner="Loading the model. The first time takes about a minute...")
def load_model(model_id):
    classifier = pipeline("text-classification", model=model_id, top_k=None)
    params = sum(p.numel() for p in classifier.model.parameters())
    return classifier, params


def label_name(label):
    label = label.lower()
    if label in ("positive", "label_1"):
        return "Positive"
    if label in ("negative", "label_0"):
        return "Negative"
    return "Neutral"


def scores_of(result):
    """Turn the list of {label, score} for one text into a dict, highest first."""
    scores = {label_name(r["label"]): r["score"] for r in result}
    return dict(sorted(scores.items(), key=lambda item: item[1], reverse=True))


def bars(scores):
    rows = ""
    for name, score in scores.items():
        rows += (
            f'<div class="bar-row"><div class="name">{name}</div>'
            f'<div class="track"><div class="fill" style="width:{score * 100:.1f}%;background:{COLORS[name]}"></div></div>'
            f'<div class="value">{score:.1%}</div></div>'
        )
    return rows


# ---------------- Sidebar ----------------
st.sidebar.header("Model")
choice_name = st.sidebar.radio("Choose a model", list(MODELS))
model = MODELS[choice_name]
classifier, n_params = load_model(model["id"])
st.sidebar.markdown(
    f"""
**Hugging Face id:** [`{model['id']}`](https://huggingface.co/{model['id']})

**Parameters:** {n_params:,}

{model['about']}

The model runs on CPU and stays in memory after the first load.
"""
)
st.sidebar.markdown("---")
st.sidebar.markdown(f"[Portfolio]({portfolio})  \n[GitHub]({github})  \n[LinkedIn]({linkedin})")

# ---------------- Hero ----------------
st.markdown(
    f"""
    <div class="hero">
        <div>
            <h1>Multilingual Sentiment Analysis</h1>
            <p>Write a flight review in Arabic, English, French or another language, and a Hugging Face model
            tells you if it is positive, neutral or negative.</p>
            <span class="badge">Designed &amp; Developed by Nepal Adel Ali</span>
        </div>
        {"".join(line.strip() for line in hero_art.splitlines())}
    </div>
    """,
    unsafe_allow_html=True,
)
languages = ["Arabic", "English", "French", "German", "Spanish", "Italian", "Portuguese", "Hindi"]
st.markdown("".join(f'<span class="pill">{name}</span>' for name in languages), unsafe_allow_html=True)

tab_1, tab_2, tab_3 = st.tabs(["One review", "Many reviews", "About the model"])

# ---------------- One review ----------------
with tab_1:
    example = st.selectbox("Pick an example or write your own", ["Write my own"] + EXAMPLES)
    text = st.text_area("Review", value="" if example == "Write my own" else example, height=110)
    if st.button("Analyse", type="primary"):
        if not text.strip():
            st.warning("Write a review first.")
        else:
            scores = scores_of(classifier([text.strip()])[0])
            top_name, top_score = next(iter(scores.items()))
            st.markdown(
                f'<div class="result" style="background:{COLORS[top_name]}">'
                f'<div class="label">{top_name}</div><div class="sure">{top_score:.1%} sure</div></div>',
                unsafe_allow_html=True,
            )
            st.markdown(bars(scores), unsafe_allow_html=True)

# ---------------- Many reviews ----------------
with tab_2:
    batch = st.text_area("One review per line", value="\n".join(EXAMPLES), height=220)
    if st.button("Analyse all", type="primary"):
        lines = [line.strip() for line in batch.splitlines() if line.strip()]
        if not lines:
            st.warning("Write at least one review.")
        else:
            results = classifier(lines)
            names = []
            confidences = []
            for result in results:
                scores = scores_of(result)
                top_name, top_score = next(iter(scores.items()))
                names.append(top_name)
                confidences.append(round(top_score, 3))
            table = pd.DataFrame({"Review": lines, "Sentiment": names, "Confidence": confidences})

            col_1, col_2, col_3 = st.columns(3)
            for col, name in zip([col_1, col_2, col_3], ["Positive", "Neutral", "Negative"]):
                share = (table["Sentiment"] == name).mean()
                col.markdown(
                    f'<div class="stat"><div class="value" style="color:{COLORS[name]}">{share:.0%}</div>'
                    f'<div class="name">{name} reviews</div></div>',
                    unsafe_allow_html=True,
                )
            st.write("")
            st.dataframe(table, width="stretch", hide_index=True)
            st.download_button("Download the results (CSV)", table.to_csv(index=False).encode("utf-8-sig"),
                               "sentiment_results.csv", "text/csv")

# ---------------- About ----------------
with tab_3:
    st.markdown(
        f"""
**How it works**

1. The review goes through a tokenizer that splits it into pieces the model knows.
2. A multilingual DistilBERT reads the pieces and gives a score to each label.
3. The app shows the label with the highest score, and how sure the model is.

**Model:** [`{MODELS[list(MODELS)[0]]['id']}`](https://huggingface.co/{MODELS[list(MODELS)[0]]['id']})

**Why this model:** it understands many languages, it has a neutral label, and it is small enough
to run on a free CPU server.

**Limits:** it works best on clear review sentences. Sarcasm, very short texts and strong dialect
can confuse it.

**Built with:** Python, Hugging Face Transformers, PyTorch (CPU) and Streamlit.
"""
    )

# ---------------- Author ----------------
st.markdown(
    f"""
    <div class="author">
        <img src="{photo_url}" alt="Nepal Adel Ali">
        <div>
            <div class="by">Designed &amp; Developed by</div>
            <div class="name">Nepal Adel Ali</div>
            <div style="color:#64748b;font-size:0.9rem;margin-bottom:6px">Data Engineer · Alexandria, Egypt</div>
            <a href="{portfolio}" target="_blank">Portfolio</a>
            <a href="{github}" target="_blank">GitHub</a>
            <a href="{linkedin}" target="_blank">LinkedIn</a>
            <a href="{huggingface}" target="_blank">Hugging Face</a>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)
