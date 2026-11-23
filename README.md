# Flight Review Sentiment

A Streamlit app that runs small Hugging Face models to tell whether a passenger's flight review is positive or negative.

## Models

| Model | Hugging Face id | Parameters | Correct on the 6 examples |
|---|---|---|---|
| Tiny BERT (default) | `philschmid/tiny-bert-sst2-distilled` | 4,386,178 | 5 of 6 |
| DistilBERT | `distilbert/distilbert-base-uncased-finetuned-sst-2-english` | 66,955,010 | 6 of 6 |

Both were trained on SST-2 (English sentences labelled positive or negative) and run on CPU. Tiny BERT misreads "The flight left on time and the crew was very friendly." as negative; the bigger model gets it right.

## What the app does

- Analyse one review and show the label with its confidence.
- Analyse many reviews (one per line) and show a table plus the share of positive reviews.
- Switch between the two models from the sidebar.

## Run it on your PC

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The first run downloads the models from Hugging Face.

`try_model.py` compares the models from the command line:

```
python try_model.py philschmid/tiny-bert-sst2-distilled distilbert/distilbert-base-uncased-finetuned-sst-2-english
```
