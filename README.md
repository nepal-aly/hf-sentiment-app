# Multilingual Sentiment Analysis

A Streamlit app that runs a Hugging Face model to tell whether a flight review is positive, neutral or negative. It reads Arabic, English, French, German, Spanish and other languages.

Live app: [nepal-flight-sentiment.streamlit.app](https://nepal-flight-sentiment.streamlit.app)

Designed and developed by Nepal Adel Ali.

## Models

| Model | Hugging Face id | Labels | Languages |
|---|---|---|---|
| Multilingual DistilBERT (default) | `lxyuan/distilbert-base-multilingual-cased-sentiments-student` | positive, neutral, negative | 12 languages, including Arabic and English |
| DistilBERT | `distilbert/distilbert-base-uncased-finetuned-sst-2-english` | positive, negative | English |

Both run on CPU. The English model stays in the app to compare with the multilingual one.

## What the app does

- **One review:** shows the label, how sure the model is, and the score of each label.
- **Many reviews:** one review per line, then a table, the share of each label, and a CSV download.
- **About the model:** how the model reads a review, why this model was chosen, and its limits.

## Run it on your PC

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The first run downloads the model from Hugging Face (about 540 MB).

## Deployment note

Streamlit Community Cloud runs Python 3.14. `requirements.txt` lists the libraries without version numbers, so the server installs versions that support that Python version.

## Compare the models from the command line

```
python try_model.py lxyuan/distilbert-base-multilingual-cased-sentiments-student distilbert/distilbert-base-uncased-finetuned-sst-2-english
```
