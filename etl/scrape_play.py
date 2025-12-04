import os, time
import pandas as pd
from google_play_scraper import Sort, reviews
from utils import ensure_dir, save_csv

# App IDs for each bank
APPS = {
    "CBE": "com.combanketh.mobilebanking",
    "BOA": "com.boa.boaMobileBanking",
    "Dashen": "com.dashen.dashensuperapp"
}

# Scrape reviews for a single app
def scrape_app(app_id, bank, total=400, batch=100):
    all_reviews = []
    token = None
    fetched = 0

    while fetched < total:
        try:
            result, token = reviews(
                app_id,
                lang="en",
                country="et",
                sort=Sort.NEWEST,
                count=batch,
                continuation_token=token
            )
        except Exception as e:
            print(f"[{bank}] Error fetching reviews: {e}")
            break

        for r in result:
            all_reviews.append({
                "bank": bank,
                "review_id": r.get("reviewId"),
                "rating": r.get("score"),
                "content": r.get("content"),
                "date": r.get("at").isoformat() if r.get("at") else None,
                "source": "Google Play"
            })

        fetched += len(result)
        if not token or len(result) == 0:
            break

    return pd.DataFrame(all_reviews)

# Main pipeline
def main():
    print("[SCRAPER] Starting...")
    ensure_dir("data/raw")
    all_dfs = []

    for bank, app_id in APPS.items():
        print(f"[{bank}] Scraping...")
        reviews_df = scrape_app(app_id, bank)
        save_csv(reviews_df, f"data/raw/{bank}_reviews.csv")
        print(f"[{bank}] Saved {len(reviews_df)} reviews to data/raw/{bank}_reviews.csv")
        all_dfs.append(reviews_df)

    df = pd.concat(all_dfs, ignore_index=True)
    save_csv(df, "data/raw/all_reviews.csv")
    print(f"[SCRAPER] Saved {len(df)} reviews to data/raw/all_reviews.csv")

if __name__ == "__main__":
    main()
