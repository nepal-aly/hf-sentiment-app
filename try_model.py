"""Compare sentiment models on a few flight reviews in different languages."""
import sys

from transformers import pipeline

MODELS = sys.argv[1:] or ["lxyuan/distilbert-base-multilingual-cased-sentiments-student"]

reviews = [
    ("The flight left on time and the crew was very friendly.", "Positive"),
    ("Our plane sat at the gate for two hours and nobody told us why.", "Negative"),
    ("الرحلة كانت ممتازة والطاقم كان محترم جداً.", "Positive"),
    ("الطائرة تأخرت ساعتين ولم يخبرنا أحد بالسبب.", "Negative"),
    ("Le vol était parfait et l'équipage très gentil.", "Positive"),
    ("El asiento estaba roto y la comida fría.", "Negative"),
]


def label_name(label):
    label = label.lower()
    if label in ("positive", "label_1"):
        return "Positive"
    if label in ("negative", "label_0"):
        return "Negative"
    return "Neutral"


for model_id in MODELS:
    classifier = pipeline("text-classification", model=model_id)
    params = sum(p.numel() for p in classifier.model.parameters())
    results = classifier([text for text, _ in reviews])
    right = 0
    print(f"\n== {model_id} ({params:,} parameters)")
    for (text, expected), result in zip(reviews, results):
        label = label_name(result["label"])
        ok = label == expected
        right += ok
        print(f"  {'ok ' if ok else 'XX '} {label:<9} {result['score']:.3f}  {text}")
    print(f"  correct: {right} of {len(reviews)}")
