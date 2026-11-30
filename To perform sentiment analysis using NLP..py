python -m pip install transformers torch

from transformers import pipeline
model = pipeline("sentiment-analysis")
texts = ["I love this product", "This is very bad"]
for text in texts:
    print(text, model(text)[0]['label'])