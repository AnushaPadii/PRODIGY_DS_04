"""Task-04: sentiment patterns in Twitter data. Run: python sentiment_analysis.py"""
import re
from collections import Counter
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).parent
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)
ORDER = ["Positive", "Neutral", "Negative", "Irrelevant"]
COLORS = dict(zip(ORDER, ["#2e9d5b", "#8a8f98", "#d64545", "#e0a526"]))

def clean(text):
    text = re.sub(r"https?://\S+|www\.\S+|pic\.twitter\.com/\S+|@\w+", " ", str(text).lower())
    return " ".join(re.findall(r"[a-z']+", text))

def load(name):
    df = pd.read_csv(ROOT / "data" / name, header=None, names=["id", "entity", "sentiment", "tweet"])
    df = df.dropna(subset=["tweet"]).drop_duplicates()
    df["clean"] = df.tweet.map(clean)
    return df[df.clean != ""].copy()

def save(name):
    plt.tight_layout()
    plt.savefig(OUT / name, dpi=150)
    plt.close()

train, valid = load("twitter_training.csv"), load("twitter_validation.csv")
sns.set_theme(style="whitegrid")

counts = train.sentiment.value_counts().reindex(ORDER)
plt.figure(figsize=(7, 4.5))
plt.bar(ORDER, counts, color=[COLORS[s] for s in ORDER])
plt.title("Overall sentiment distribution"); plt.ylabel("Tweets")
save("01_sentiment_distribution.png")

table = pd.crosstab(train.entity, train.sentiment)[ORDER]
share = table.div(table.sum(axis=1), axis=0) * 100
share.sort_values("Positive").plot.barh(stacked=True, figsize=(10, 11), color=COLORS, width=0.8)
plt.title("Sentiment share by topic / brand"); plt.xlabel("% of tweets"); plt.ylabel("")
plt.legend(bbox_to_anchor=(1.01, 1), loc="upper left")
save("02_sentiment_by_entity.png")

net = (share.Positive - share.Negative).sort_values()
plt.figure(figsize=(9, 10))
plt.barh(net.index, net, color=[COLORS["Positive"] if v >= 0 else COLORS["Negative"] for v in net])
plt.title("Net sentiment (positive % minus negative %)"); plt.xlabel("Percentage points")
save("03_net_sentiment.png")

train["words"] = train.clean.str.split().str.len()
plt.figure(figsize=(8, 4.5))
sns.boxplot(data=train, x="sentiment", y="words", order=ORDER, hue="sentiment", palette=COLORS, showfliers=False)
plt.title("Tweet length by sentiment"); plt.xlabel(""); plt.ylabel("Words")
save("04_tweet_length.png")

stop = set(ENGLISH_STOP_WORDS) | {"im", "i'm", "it's", "just", "don't", "com", "like", "game", "unk"}
fig, axes = plt.subplots(2, 2, figsize=(11, 9))
for ax, s in zip(axes.flat, ORDER):
    words = Counter(w for t in train.clean[train.sentiment == s] for w in t.split()
                    if w not in stop and len(w) > 2).most_common(15)
    ax.barh([w for w, _ in words][::-1], [n for _, n in words][::-1], color=COLORS[s])
    ax.set_title(f"Top words: {s}")
save("05_top_words.png")

def fit(df):
    model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                          LogisticRegression(C=5, max_iter=2000))
    return model.fit(df.entity + " " + df.clean, df.sentiment)

# Strict test: remove every tweet group (id) and text that appears in the validation file
strict = train[~train.id.isin(valid.id) & ~train.clean.isin(valid.clean)]
X_valid = valid.entity + " " + valid.clean
strict_pred = fit(strict).predict(X_valid)
strict_acc = accuracy_score(valid.sentiment, strict_pred)
full_acc = accuracy_score(valid.sentiment, fit(train).predict(X_valid))
overlap = valid.clean.isin(train.clean).mean()
baseline = (valid.sentiment == strict.sentiment.mode()[0]).mean()

ConfusionMatrixDisplay.from_predictions(valid.sentiment, strict_pred, labels=ORDER, cmap="Blues")
plt.grid(False); plt.title("Confusion matrix (strict test)")
save("06_confusion_matrix.png")

table.assign(net_sentiment=net.round(1)).sort_values("net_sentiment").to_csv(OUT / "sentiment_by_entity.csv")
pct = counts / counts.sum() * 100
fmt = lambda s: "\n".join(f"- {k}: {v:+.1f} points" for k, v in s.items())
report = f"""# Task-04: Social Media Sentiment Analysis

## Data
{len(train):,} training tweets after removing blanks and exact duplicates, {len(valid):,} validation tweets, {train.entity.nunique()} topics/brands.

## Overall sentiment
{chr(10).join(f"- {s}: {pct[s]:.1f}%" for s in ORDER)}

## Most positive (net sentiment)
{fmt(net[::-1].head(5))}

## Most negative (net sentiment)
{fmt(net.head(5))}

## Model: TF-IDF + logistic regression
- Strict test accuracy (validation tweet groups removed from training): {strict_acc:.1%}
- Majority-class baseline: {baseline:.1%}
- Accuracy when trained on the full training file: {full_acc:.1%}. This is inflated, because {overlap:.1%} of validation tweets also appear in the training file.

```
{classification_report(valid.sentiment, strict_pred, labels=ORDER)}```

## Limitations
The labels and tweets describe this dataset only, not current public opinion. Text cleaning keeps English letters only, and sarcasm is hard for this kind of model.
"""
(OUT / "report.md").write_text(report, encoding="utf-8")
print(report)
