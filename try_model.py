"""Compare small sentiment models on a few flight reviews."""
import sys

from transformers import pipeline

MODELS = sys.argv[1:] or ["philschmid/tiny-bert-sst2-distilled"]

reviews = [
    ("The flight left on time and the crew was very friendly.", "POSITIVE"),
    ("Our plane sat at the gate for two hours and nobody told us why.", "NEGATIVE"),
    ("Comfortable seats, quick boarding, and we landed early.", "POSITIVE"),
    ("They cancelled my flight and lost my bag.", "NEGATIVE"),
    ("Great service, I will fly with them again.", "POSITIVE"),
    ("The food was cold and the seat was broken.", "NEGATIVE"),
]

for model_id in MODELS:
    classifier = pipeline("text-classification", model=model_id)
    params = sum(p.numel() for p in classifier.model.parameters())
    results = classifier([r for r, _ in reviews])
    right = 0
    print(f"\n== {model_id} ({params:,} parameters)")
    for (review, expected), result in zip(reviews, results):
        label = "POSITIVE" if result["label"].upper() in ("POSITIVE", "LABEL_1") else "NEGATIVE"
        ok = label == expected
        right += ok
        print(f"  {'ok ' if ok else 'XX '} {label:<9} {result['score']:.3f}  {review}")
    print(f"  correct: {right} of {len(reviews)}")
