from transformers import pipeline
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import nltk

# Download VADER if needed
try:
    nltk.data.find('sentiment/vader_lexicon.zip')
except LookupError:
    import ssl
    try:
        _create_unverified_https_context = ssl._create_unverified_context
    except AttributeError:
        pass
    else:
        ssl._create_default_https_context = _create_unverified_https_context
    nltk.download('vader_lexicon')

# Sample texts from the dataset that were labeled Neutral by FinBERT
samples = [
    "You, me, and Warren Buffett. Feelsgoodman",
    "This is 100 percent factual.",
    "Gemini is all I use after trying every free version I could",
    "I have used both and Chatgpt is better. Also google tends to shitify their products...",
    "It isn't a popular reddit opinion but I disagree entirely about what a Roth IRA is supposed to be."
]

print("--- VADER ---")
sid = SentimentIntensityAnalyzer()
for text in samples:
    print(f"Text: {text[:50]}...")
    print(f"Score: {sid.polarity_scores(text)}")
    print("-" * 20)

print("\n--- FinBERT ---")
finbert = pipeline("sentiment-analysis", model="ProsusAI/finbert")
for text in samples:
    print(f"Text: {text[:50]}...")
    print(f"Result: {finbert(text)}")
    print("-" * 20)

print("\n--- Twitter-RoBERTa ---")
# Using a model trained on tweets (closer to Reddit)
roberta = pipeline("sentiment-analysis", model="cardiffnlp/twitter-roberta-base-sentiment-latest")
for text in samples:
    print(f"Text: {text[:50]}...")
    print(f"Result: {roberta(text)}")
    print("-" * 20)
