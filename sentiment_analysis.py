# ─────────────────────────────────────────────────────────
# Author  : Harsh Pandey
# Project : Sentiment Analysis — CodeAlpha Task 4
# Dataset : IMDB 50K Movie Reviews (Kaggle)
# Goal    : Classify reviews as Positive / Negative / Neutral
# ─────────────────────────────────────────────────────────

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from textblob import TextBlob
from sklearn.metrics import classification_report, confusion_matrix

# ── Load dataset ──────────────────────────────────────────
df = pd.read_csv("IMDB Dataset.csv")

print("=" * 50)
print("  SENTIMENT ANALYSIS — Harsh Pandey")
print("=" * 50)
print(f"\n  Total Reviews : {len(df)}")
print(f"  Columns       : {list(df.columns)}")
print(f"\n  Sample review :\n  {df['review'].iloc[0][:120]}...")

# ── Use 2000 samples for speed ────────────────────────────
df = df.sample(2000, random_state=42).reset_index(drop=True)
print(f"\n  Working sample : 2000 reviews")

# ── Step 1: Clean text ────────────────────────────────────
def clean_text(text):
    """Remove HTML tags and extra spaces."""
    import re
    text = re.sub(r"<.*?>", "", str(text))   # remove <br> tags
    text = re.sub(r"\s+",  " ", text).strip()
    return text

df["clean_review"] = df["review"].apply(clean_text)
print("\n  ✓ Text cleaned!")

# ── Step 2: Classify sentiment using TextBlob ─────────────
def classify_sentiment(text):
    """Return Positive, Negative, or Neutral based on polarity."""
    score = TextBlob(text).sentiment.polarity
    if   score >  0.1: return "positive"
    elif score < -0.1: return "negative"
    else:              return "neutral"

def get_polarity(text):
    return round(TextBlob(text).sentiment.polarity, 4)

def get_subjectivity(text):
    return round(TextBlob(text).sentiment.subjectivity, 4)

print("\n  Analyzing sentiments... (may take ~30 seconds)")
df["predicted"]    = df["clean_review"].apply(classify_sentiment)
df["polarity"]     = df["clean_review"].apply(get_polarity)
df["subjectivity"] = df["clean_review"].apply(get_subjectivity)
df["actual"]       = df["sentiment"].str.lower()
print("  ✓ Sentiment analysis done!")

# ── Step 3: Print stats ───────────────────────────────────
print("\n" + "=" * 50)
print("  RESULTS")
print("=" * 50)
print(f"\n  Predicted Distribution:")
for label, count in df["predicted"].value_counts().items():
    print(f"    {label:<10} : {count} ({count/len(df)*100:.1f}%)")

print(f"\n  Avg Polarity     : {df['polarity'].mean():.4f}")
print(f"  Avg Subjectivity : {df['subjectivity'].mean():.4f}")

# Accuracy on positive/negative only
mask = df["actual"].isin(["positive", "negative"])
pred_filtered = df[mask]["predicted"].apply(
    lambda x: x if x in ["positive", "negative"] else "negative"
)
print("\n  Classification Report (Positive/Negative):")
print(classification_report(df[mask]["actual"], pred_filtered,
                             labels=["negative", "positive"],
                             target_names=["negative", "positive"]))

# ── Step 4: Build charts ──────────────────────────────────
print("  Building charts...")
plt.style.use("seaborn-v0_8-whitegrid")
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle("Sentiment Analysis — IMDB Reviews  |  Harsh Pandey",
             fontsize=15, fontweight="bold", y=1.01)

# Chart 1: Predicted sentiment distribution
pred_counts = df["predicted"].value_counts()
colors = {"positive": "#2ecc71", "negative": "#e74c3c", "neutral": "#95a5a6"}
axes[0, 0].bar(pred_counts.index, pred_counts.values,
               color=[colors[c] for c in pred_counts.index], edgecolor="white")
for i, v in enumerate(pred_counts.values):
    axes[0, 0].text(i, v + 5, str(v), ha="center", fontweight="bold")
axes[0, 0].set_title("Chart 1: Predicted Sentiment")
axes[0, 0].set_xlabel("")

# Chart 2: Actual labels pie chart
actual_counts = df["actual"].value_counts()
axes[0, 1].pie(actual_counts.values,
               labels=actual_counts.index,
               autopct="%1.1f%%",
               colors=["#2ecc71", "#e74c3c"],
               startangle=90)
axes[0, 1].set_title("Chart 2: Actual Labels")

# Chart 3: Polarity score histogram
axes[0, 2].hist(df["polarity"], bins=40,
                color="steelblue", edgecolor="white")
axes[0, 2].axvline(0.1,  color="#2ecc71", linestyle="--", label="Positive threshold")
axes[0, 2].axvline(-0.1, color="#e74c3c", linestyle="--", label="Negative threshold")
axes[0, 2].set_title("Chart 3: Polarity Distribution")
axes[0, 2].set_xlabel("Polarity Score")
axes[0, 2].legend(fontsize=8)

# Chart 4: Subjectivity distribution
axes[1, 0].hist(df["subjectivity"], bins=40,
                color="#9b59b6", edgecolor="white")
axes[1, 0].set_title("Chart 4: Subjectivity Distribution")
axes[1, 0].set_xlabel("Subjectivity Score (0=Objective, 1=Subjective)")

# Chart 5: Polarity by actual sentiment (boxplot)
sns.boxplot(x="actual", y="polarity", data=df,
            hue="actual",
            palette={"positive": "#2ecc71", "negative": "#e74c3c"},
            legend=False, ax=axes[1, 1])
axes[1, 1].set_title("Chart 5: Polarity by Actual Sentiment")
axes[1, 1].set_xlabel("")

# Chart 6: Confusion matrix
mask2 = df["actual"].isin(["positive", "negative"])
cm = confusion_matrix(df[mask2]["actual"],
                      df[mask2]["predicted"],
                      labels=["positive", "negative"])
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["positive", "negative"],
            yticklabels=["positive", "negative"],
            ax=axes[1, 2])
axes[1, 2].set_title("Chart 6: Confusion Matrix")
axes[1, 2].set_xlabel("Predicted")
axes[1, 2].set_ylabel("Actual")

plt.tight_layout()
plt.savefig("sentiment_results.png", dpi=150, bbox_inches="tight")
plt.show()

print("\n  ✓ Charts saved as sentiment_results.png")
print("\n" + "=" * 50)
print("  Conclusion: TextBlob correctly identifies")
print("  overall sentiment trends in IMDB reviews.")
print("  Positive reviews tend to have higher polarity")
print("  scores and subjectivity.")
print("=" * 50)