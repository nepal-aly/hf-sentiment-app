"""Flight review sentiment: small Hugging Face models served with Streamlit."""
import pandas as pd
import streamlit as st
from transformers import pipeline

MODELS = {
    "Tiny BERT (4.4M parameters)": {
        "id": "philschmid/tiny-bert-sst2-distilled",
        "about": "A tiny BERT with 2 layers. Very fast and light, but it misreads some sentences.",
    },
    "DistilBERT (67M parameters)": {
        "id": "distilbert/distilbert-base-uncased-finetuned-sst-2-english",
        "about": "A smaller copy of BERT with 6 layers. About 15 times bigger than Tiny BERT and more accurate.",
    },
}

EXAMPLES = [
    "The flight left on time and the crew was very friendly.",
    "Our plane sat at the gate for two hours and nobody told us why.",
    "Comfortable seats, quick boarding, and we landed early.",
    "They cancelled my flight and lost my bag.",
    "Great service, I will fly with them again.",
    "The food was cold and the seat was broken.",
]

st.set_page_config(page_title="Flight Review Sentiment", layout="centered")


@st.cache_resource(show_spinner="Loading the model...")
def load_model(model_id):
    classifier = pipeline("text-classification", model=model_id)
    params = sum(p.numel() for p in classifier.model.parameters())
    return classifier, params


def label_name(label):
    return "Positive" if label.upper() in ("POSITIVE", "LABEL_1") else "Negative"


st.sidebar.header("Model")
choice_name = st.sidebar.radio("Choose a model", list(MODELS))
model = MODELS[choice_name]
classifier, n_params = load_model(model["id"])
st.sidebar.markdown(
    f"""
**Hugging Face id:** [`{model['id']}`](https://huggingface.co/{model['id']})

**Parameters:** {n_params:,}

{model['about']}

Both models were trained on SST-2 (English movie-review sentences labelled positive or negative) and run on CPU.
"""
)

st.title("Flight Review Sentiment")
st.write(
    "Type what a passenger said about a flight, and a small language model from "
    "Hugging Face tells you if the review is positive or negative."
)

st.subheader("One review")
example = st.selectbox("Pick an example or write your own", ["Write my own"] + EXAMPLES)
text = st.text_area("Review", value="" if example == "Write my own" else example, height=100)

if st.button("Analyse", type="primary"):
    if not text.strip():
        st.warning("Write a review first.")
    else:
        result = classifier(text.strip())[0]
        name, score = label_name(result["label"]), result["score"]
        if name == "Positive":
            st.success(f"Positive ({score:.1%} sure)")
        else:
            st.error(f"Negative ({score:.1%} sure)")
        st.progress(score)

st.subheader("Many reviews")
batch = st.text_area("One review per line", value="\n".join(EXAMPLES), height=160)
if st.button("Analyse all"):
    lines = [line.strip() for line in batch.splitlines() if line.strip()]
    if not lines:
        st.warning("Write at least one review.")
    else:
        results = classifier(lines)
        table = pd.DataFrame({
            "Review": lines,
            "Sentiment": [label_name(r["label"]) for r in results],
            "Confidence": [round(r["score"], 3) for r in results],
        })
        st.dataframe(table, use_container_width=True, hide_index=True)
        positive = (table["Sentiment"] == "Positive").mean()
        st.metric("Positive reviews", f"{positive:.0%}", help=f"{len(table)} reviews analysed")

with st.expander("Model comparison on the six example reviews"):
    st.markdown(
        """
| Model | Parameters | Correct |
|---|---|---|
| Tiny BERT | 4,386,178 | 5 of 6 |
| DistilBERT | 66,955,010 | 6 of 6 |

Tiny BERT called "The flight left on time and the crew was very friendly." negative.
A bigger model understands more of the sentence, at the cost of size and speed.
"""
    )

st.caption("Built by Nepal Adel Ali")
