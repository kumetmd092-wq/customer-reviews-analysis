import pandas as pd
import re
import seaborn as sns
import matplotlib.pyplot as plt
from wordcloud import WordCloud, STOPWORDS

# Load cleaned reviews
df = pd.read_csv("data/processed/all_reviews_sentiment.csv")
df = df.dropna(subset=["content"]).reset_index(drop=True)

# Normalize text
def normalize(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

df["text_norm"] = df["content"].apply(normalize)

# Define theme keywords
THEMES = {
    "performance": ["slow", "loading", "lag", "freeze", "hang", "delay", "timeout"],
    "login_auth": ["login", "password", "pin", "otp", "verification", "signin", "credential", "locked"],
    "stability_bugs": ["crash", "bug", "error", "issue", "fail", "broken", "glitch"],
    "usability_ui": ["interface", "design", "navigation", "menu", "layout", "user friendly", "confusing"],
    "transactions": ["transfer", "send", "receive", "bill", "airtime", "utility", "failed", "reversed"],
    "security": ["security", "fraud", "scam", "risk", "privacy", "safe", "encryption"],
    "features": ["fingerprint", "biometric", "dark mode", "statement", "notifications", "qr", "limits"],
    "support": ["support", "customer", "help", "call center", "respond", "service", "agent"],
    "compatibility": ["device", "android", "version", "update", "compatibility", "install"],
}

# Tag themes
def tag_themes(text):
    tags = []
    for theme, kws in THEMES.items():
        for kw in kws:
            if kw in text:
                tags.append(theme)
                break
    return tags if tags else ["other"]

df["themes"] = df["text_norm"].apply(tag_themes)

# Explode and filter
themes_long = df.explode("themes")
themes_long = themes_long[themes_long["themes"] != "other"]

# Frequency per bank
freq_bank = themes_long.groupby(["bank", "themes"]).size().reset_index(name="count")
freq_bank["pct"] = freq_bank.groupby("bank")["count"].transform(lambda x: (x / x.sum()).round(3))

# Theme–sentiment matrix
ts = themes_long.groupby(["bank", "themes", "sentiment"]).size().reset_index(name="count")
ts["pct_within_theme"] = ts.groupby(["bank", "themes"])["count"].transform(lambda x: (x / x.sum()).round(3))

# Export results
freq_bank.to_csv("outputs/themes_by_bank.csv", index=False)
ts.to_csv("outputs/theme_sentiment_matrix.csv", index=False)

print("✅ Theme analysis complete. Results saved to outputs/") 



# Theme distribution per bank
plt.figure(figsize=(10,6))
sns.barplot(data=freq_bank, x="themes", y="pct", hue="bank")
plt.xticks(rotation=45, ha="right")
plt.ylabel("Theme share per bank")
plt.title("Theme distribution by bank")
plt.tight_layout()
plt.savefig("outputs/theme_distribution.png")
plt.close()

# Sentiment breakdown per theme
pivot = ts.pivot_table(index=["bank","themes"], columns="sentiment", values="count", fill_value=0)
pivot_pct = pivot.div(pivot.sum(axis=1), axis=0).reset_index()

plt.figure(figsize=(12,7))
pivot_pct.set_index(["bank","themes"]).plot(kind="bar", stacked=True)
plt.title("Sentiment breakdown per theme and bank")
plt.ylabel("Proportion")
plt.tight_layout()
plt.savefig("outputs/theme_sentiment.png")
plt.close()


# wordcloud script
# Load your sentiment-labeled reviews
df = pd.read_csv("data/processed/all_reviews_sentiment.csv")

# Filter only negative reviews
neg_reviews = df[df["sentiment"] == "Negative"]["content"].dropna()

# Combine all negative reviews into one text
text = " ".join(review.lower() for review in neg_reviews)

# Define stopwords (common words to ignore)
stopwords = set(STOPWORDS)
stopwords.update(["app", "bank", "use", "please", "customer"])  

# Generate the word cloud
wordcloud = WordCloud(
    width=1200,
    height=800,
    background_color="white",
    stopwords=stopwords,
    colormap="Reds",  
    max_words=200
).generate(text)

# Plot and save
plt.figure(figsize=(12,8))
plt.imshow(wordcloud, interpolation="bilinear")
plt.axis("off")
plt.title("Most Frequent Complaint Keywords (Negative Reviews)", fontsize=16)
plt.tight_layout()
plt.savefig("outputs/negative_wordcloud.png")
plt.show()

ts = pd.read_csv("outputs/theme_sentiment_matrix.csv")

ts_summary = ts.groupby(["bank", "themes", "sentiment"])["count"].sum().reset_index()

# Calculate percentages within each theme
ts_summary["pct_within_theme"] = ts_summary.groupby(["bank","themes"])["count"].transform(lambda x: x / x.sum())

pain_points = ts_summary[ts_summary["sentiment"] == "Negative"] \
    .sort_values(["bank","pct_within_theme"], ascending=[True, False])

drivers = ts_summary[ts_summary["sentiment"] == "Positive"] \
    .sort_values(["bank","pct_within_theme"], ascending=[True, False])

pain_points.to_csv("outputs/pain_points.csv", index=False)
drivers.to_csv("outputs/satisfaction_drivers.csv", index=False)
