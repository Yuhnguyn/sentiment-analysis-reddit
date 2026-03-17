import pandas as pd
import numpy as np
import re
from datetime import datetime
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from transformers import pipeline
from tqdm import tqdm
import torch

import ssl

try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

# Download VADER lexicon
try:
    nltk.data.find('sentiment/vader_lexicon.zip')
except LookupError:
    nltk.download('vader_lexicon')

def load_data(filepath):
    """Loads the dataset from a CSV file."""
    try:
        df = pd.read_csv(filepath)
        print(f"Successfully loaded {len(df)} rows.")
        return df
    except Exception as e:
        print(f"Error loading data: {e}")
        return None

def clean_text(text):
    """Cleans the text by removing URLs and extra spaces."""
    if not isinstance(text, str):
        return ""
    # Remove URLs
    text = re.sub(r'http\S+', '', text)
    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def preprocess_data(df):
    """Performs data cleaning and preprocessing."""
    print("Starting data preprocessing...")
    
    # Convert created_utc to datetime
    df['created_datetime'] = pd.to_datetime(df['created_utc'], unit='s')
    
    # Filter out AutoModerator
    initial_count = len(df)
    df = df[df['author'] != 'AutoModerator']
    print(f"Removed {initial_count - len(df)} rows from AutoModerator.")
    
    # Clean body text
    # Use .loc to avoid SettingWithCopyWarning
    df.loc[:, 'cleaned_body'] = df['body'].apply(clean_text)
    
    # Drop rows with empty body after cleaning
    df = df[df['cleaned_body'] != '']
    
    print("Data preprocessing complete.")
    return df

def analyze_sentiment_vader(df):
    """Analyzes sentiment using VADER."""
    print("Running VADER sentiment analysis...")
    sid = SentimentIntensityAnalyzer()
    
    scores = []
    for text in tqdm(df['cleaned_body'], desc="VADER"):
        scores.append(sid.polarity_scores(text))
    
    df['vader_neg'] = [score['neg'] for score in scores]
    df['vader_neu'] = [score['neu'] for score in scores]
    df['vader_pos'] = [score['pos'] for score in scores]
    df['vader_compound'] = [score['compound'] for score in scores]
    
    return df

def analyze_sentiment_roberta(df):
    """Analyzes sentiment using Twitter-RoBERTa."""
    print("Running Twitter-RoBERTa sentiment analysis...")
    
    # Check for GPU
    device = 0 if torch.cuda.is_available() or torch.backends.mps.is_available() else -1
    print(f"Using device: {'GPU/MPS' if device == 0 else 'CPU'}")
    
    # Use the Twitter-RoBERTa model
    model_name = "cardiffnlp/twitter-roberta-base-sentiment-latest"
    pipe = pipeline("sentiment-analysis", model=model_name, device=device)
    
    # Process in batches
    results = []
    batch_size = 32
    texts = df['cleaned_body'].tolist()
    
    for i in tqdm(range(0, len(texts), batch_size), desc="RoBERTa"):
        batch = texts[i:i+batch_size]
        # Truncate to 512 tokens
        batch_results = pipe(batch, truncation=True, max_length=512)
        results.extend(batch_results)
        
    df['roberta_label'] = [res['label'] for res in results]
    df['roberta_score'] = [res['score'] for res in results]
    
    return df

def main():
    filepath = 'reddit_500posts_full_comments_merged.csv'
    df = load_data(filepath)
    
    if df is not None:
        df_clean = preprocess_data(df)
        
        # Sample for testing (500 rows)
        df_sample = df_clean.head(50000).copy()
        print(f"Running analysis on {len(df_sample)} rows sample.")
        
        df_vader = analyze_sentiment_vader(df_sample)
        # Use RoBERTa instead of FinBERT
        df_final = analyze_sentiment_roberta(df_vader)
        
        # Save results
        output_file = 'reddit_sentiment_analysis_results.csv'
        df_final.to_csv(output_file, index=False)
        print(f"Analysis complete. Results saved to {output_file}")
        
        # Display sample results
        print(df_final[['cleaned_body', 'vader_compound', 'roberta_label', 'roberta_score']].head())

if __name__ == "__main__":
    main()
