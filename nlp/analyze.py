import pandas as pd
from textblob import TextBlob
from etl.utils import ensure_dir, save_csv


def analyze_sentiment(text):
    if not isinstance(text, str) or text.strip() == "":
        return "Neutral"
    polarity = TextBlob(text).sentiment.polarity
    if polarity > 0.1:
        return "Positive"
    elif polarity < -0.1:
        return "Negative"
    else:
        return "Neutral"

def main():
    print("[NLP] Starting sentiment analysis...")
    df = pd.read_csv("data/processed/all_reviews_clean.csv")

    # Apply sentiment scoring
    df["sentiment"] = df["content"].apply(analyze_sentiment)

    # Save full dataset with sentiment labels
    ensure_dir("data/processed")
    save_csv(df, "data/processed/all_reviews_sentiment.csv")
    print("[NLP] Saved sentiment analysis to data/processed/all_reviews_sentiment.csv")

    # Summarize per bank
    summary = df.groupby("bank")["sentiment"].value_counts(normalize=True).unstack().fillna(0) * 100
    print("\n--- Sentiment Summary (% per bank) ---")
    print(summary.round(2))

if __name__ == "__main__":
    main()

