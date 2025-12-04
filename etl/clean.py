import os
import re
import pandas as pd
from utils import ensure_dir, save_csv

def clean_reviews(df):
    # Drop duplicates
    df = df.drop_duplicates(subset=["review_id", "content"])
    # Drop rows with missing content
    df = df.dropna(subset=["content"])
    # Strip whitespace
    df["content"] = df["content"].str.strip()
    return df

def main():
    print("[CLEANER] Starting...")
    ensure_dir("data/processed")

    # Load combined raw file
    df = pd.read_csv("data/raw/all_reviews.csv")
    df_clean = clean_reviews(df)

    # Save combined cleaned file
    save_csv(df_clean, "data/processed/all_reviews_clean.csv")
    print(f"[CLEANER] Saved {len(df_clean)} rows to data/processed/all_reviews_clean.csv")

    # Save per-bank cleaned files
    for bank in df_clean["bank"].unique():
        bank_df = df_clean[df_clean["bank"] == bank]
        save_csv(bank_df, f"data/processed/{bank}_reviews_clean.csv")
        print(f"[CLEANER] Saved {len(bank_df)} rows to data/processed/{bank}_reviews_clean.csv")

if __name__ == "__main__":
    main()
