import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import matplotlib.dates as mdates

def load_results(filepath):
    return pd.read_csv(filepath, parse_dates=['created_datetime'])

def plot_sentiment_distribution(df):
    plt.figure(figsize=(10, 6))
    # RoBERTa labels are usually lowercase: positive, negative, neutral
    sns.countplot(x='roberta_label', data=df, palette='viridis')
    plt.title('Phân phối Cảm xúc (RoBERTa)')
    plt.xlabel('Cảm xúc')
    plt.ylabel('Số lượng')
    plt.savefig('sentiment_distribution.png')
    plt.close()
    print("Saved sentiment_distribution.png")

def plot_sentiment_over_time(df):
    # Resample by day and count sentiment labels
    df['date'] = df['created_datetime'].dt.date
    daily_sentiment = df.groupby(['date', 'roberta_label']).size().unstack(fill_value=0)
    
    plt.figure(figsize=(12, 6))
    daily_sentiment.plot(kind='line', marker='o', ax=plt.gca())
    plt.title('Xu hướng Cảm xúc theo Thời gian')
    plt.xlabel('Ngày')
    plt.ylabel('Số lượng Bình luận')
    plt.grid(True)
    plt.savefig('sentiment_over_time.png')
    plt.close()
    print("Saved sentiment_over_time.png")

def generate_wordclouds(df):
    # Positive Word Cloud
    pos_text = ' '.join(df[df['roberta_label'] == 'positive']['cleaned_body'].dropna().astype(str))
    if pos_text:
        wc_pos = WordCloud(width=800, height=400, background_color='white', colormap='Greens').generate(pos_text)
        plt.figure(figsize=(10, 5))
        plt.imshow(wc_pos, interpolation='bilinear')
        plt.axis('off')
        plt.title('Từ vựng Tích cực')
        plt.savefig('wordcloud_positive.png')
        plt.close()
        print("Saved wordcloud_positive.png")
    
    # Negative Word Cloud
    neg_text = ' '.join(df[df['roberta_label'] == 'negative']['cleaned_body'].dropna().astype(str))
    if neg_text:
        wc_neg = WordCloud(width=800, height=400, background_color='white', colormap='Reds').generate(neg_text)
        plt.figure(figsize=(10, 5))
        plt.imshow(wc_neg, interpolation='bilinear')
        plt.axis('off')
        plt.title('Từ vựng Tiêu cực')
        plt.savefig('wordcloud_negative.png')
        plt.close()
        print("Saved wordcloud_negative.png")

def plot_engagement_vs_sentiment(df):
    plt.figure(figsize=(10, 6))
    sns.scatterplot(x='roberta_score', y='score', hue='roberta_label', data=df, alpha=0.6)
    plt.title('Tương tác (Score) vs Độ tin cậy Cảm xúc')
    plt.xlabel('Điểm tin cậy (Confidence Score)')
    plt.ylabel('Upvotes (Score)')
    plt.yscale('log') # Log scale for score as it can be skewed
    plt.savefig('engagement_vs_sentiment.png')
    plt.close()
    print("Saved engagement_vs_sentiment.png")

def plot_vader_distribution(df):
    plt.figure(figsize=(10, 6))
    sns.histplot(df['vader_compound'], bins=20, kde=True, color='purple')
    plt.title('Phân phối Điểm số VADER')
    plt.xlabel('Điểm Compound (-1 đến 1)')
    plt.ylabel('Số lượng')
    plt.savefig('vader_distribution.png')
    plt.close()
    print("Saved vader_distribution.png")

def plot_vader_vs_roberta(df):
    plt.figure(figsize=(10, 6))
    sns.boxplot(x='roberta_label', y='vader_compound', data=df, palette='viridis')
    plt.title('Điểm VADER vs Nhãn RoBERTa')
    plt.xlabel('Nhãn RoBERTa')
    plt.ylabel('Điểm VADER Compound')
    plt.savefig('vader_vs_roberta.png')
    plt.close()
    print("Saved vader_vs_roberta.png")

def plot_engagement_vs_vader(df):
    plt.figure(figsize=(10, 6))
    sns.scatterplot(x='vader_compound', y='score', hue='roberta_label', data=df, alpha=0.6)
    plt.title('Tương tác (Score) vs Cảm xúc VADER')
    plt.xlabel('Điểm VADER Compound')
    plt.ylabel('Upvotes (Score)')
    plt.yscale('log')
    plt.savefig('engagement_vs_vader.png')
    plt.close()
    print("Saved engagement_vs_vader.png")

def main():
    filepath = 'reddit_sentiment_analysis_results.csv'
    df = load_results(filepath)
    
    # Set style
    sns.set(style="whitegrid")
    
    plot_sentiment_distribution(df)
    plot_sentiment_over_time(df)
    generate_wordclouds(df)
    plot_engagement_vs_sentiment(df)
    
    # VADER Visualizations
    plot_vader_distribution(df)
    plot_vader_vs_roberta(df)
    plot_engagement_vs_vader(df)
    
    print("All visualizations generated.")

if __name__ == "__main__":
    main()
