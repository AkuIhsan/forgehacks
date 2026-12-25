import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_union

from text_utils import clean

SPAMSHIELD = "SpamShield-Datasets/combined.parquet"
SMS = "dataset_sms_spam_v1.csv"
MENDELEY = "Dataset_Pesan_Penipuan_dan_Non_Penipuan.xlsx"
SCAM_CATEGORIES = {"phishing", "scam", "job_scam", "giveaway", "crypto"}
SIMILARITY = 0.8  # 1.0 = identical. Lower removes more.


def load_spamshield():
    df = pd.read_parquet(SPAMSHIELD)
    df["label"] = df["label"].astype(int)
    df = df[df["language"].isin(["Indonesian", "English"])]
    df = df[(df.label == 0) | df["category"].isin(SCAM_CATEGORIES)]
    indonesian = df[df.language == "Indonesian"]
    english = df[df.language == "English"]
    english = english.sample(min(len(english), 2000), random_state=42)
    return pd.concat([indonesian, english])[["text", "label"]]


def load_sms():
    df = pd.read_csv(SMS)
    df.columns = [c.strip().lower() for c in df.columns]
    df = df[df.label.isin([0, 1])]  # 2 = promo, dropped
    return df.rename(columns={"teks": "text"})[["text", "label"]]


def load_mendeley():
    df = pd.read_excel(MENDELEY)
    df["text"] = df["ISI PESAN ASLI"]
    df["label"] = (df["LABEL"].str.strip().str.lower() == "penipuan").astype(int)
    return df[["text", "label"]]


def prepare(df):
    df = df.dropna(subset=["text", "label"]).copy()
    df["text"] = df["text"].map(clean)
    df["label"] = df["label"].astype(int)
    return df[df.text != ""].drop_duplicates(subset="text").reset_index(drop=True)


def drop_near_duplicates(train, test):
    """Test rows are kept first, so training loses any copy of a test message."""
    both = pd.concat([test.assign(part="test"), train.assign(part="train")],
                     ignore_index=True)
    letters = both.text.str.replace(r"[^a-z ]+", " ", regex=True)
    letters = letters.str.replace(r"\s+", " ", regex=True).str.strip()
    X = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit_transform(letters)
    similar = (X @ X.T).tocsr()
    similar.data[similar.data < SIMILARITY] = 0
    similar.eliminate_zeros()

    removed = np.zeros(len(both), dtype=bool)
    for i in range(len(both)):
        if removed[i]:
            continue
        for j in similar[i].indices:
            if j > i:
                removed[j] = True
    removed |= (letters == "").to_numpy()

    print("\nNear-duplicates removed:")
    print(both[removed].part.value_counts())
    kept = both[~removed]
    return (kept[kept.part == "train"].drop(columns="part"),
            kept[kept.part == "test"].drop(columns="part"))


def report(name, model, df):
    pred = model.predict(df.text)
    print(f"\n===== {name} ({len(df)} messages) =====")
    print(classification_report(df.label, pred, labels=[0, 1],
                                target_names=["normal", "scam"],
                                digits=3, zero_division=0))
    print("Confusion matrix [rows=true, cols=predicted]:")
    print(confusion_matrix(df.label, pred, labels=[0, 1]))
    if len(df) < 500:
        for text, true, guess in zip(df.text, df.label, pred):
            if true != guess:
                print(f"WRONG (true={true}, guess={guess}): {text}")


def main():
    own = pd.read_csv("own_messages.csv")
    extra = pd.read_csv("extra_messages.csv").assign(split="test")  # test only

    own_train = prepare(own[own.split == "train"]).assign(weight=10.0)
    test = prepare(pd.concat([own[own.split == "test"], extra]))
    public = prepare(pd.concat([load_spamshield(), load_sms(), load_mendeley()]))
    public = public.assign(weight=1.0)

    # own_train goes first, so it wins over a similar public row
    train = pd.concat([own_train[["text", "label", "weight"]],
                       public[["text", "label", "weight"]]])
    train, test = drop_near_duplicates(train, test[["text", "label"]])
    train["weight"] = train["weight"].astype(float)

    pub_train, pub_test = train_test_split(
        train, test_size=0.2, stratify=train.label, random_state=42)
    print("\nTraining rows:\n", pub_train.label.value_counts())

    model = Pipeline([
        ("tfidf", make_union(
            TfidfVectorizer(ngram_range=(1, 2), min_df=2,
                            max_features=50000, sublinear_tf=True),
            TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2,
                            max_features=50000, sublinear_tf=True),
        )),
        ("clf", LogisticRegression(max_iter=2000, C=4,
                                   class_weight="balanced")),
    ])
    model.fit(pub_train.text, pub_train.label,
              clf__sample_weight=pub_train.weight)

    report("PUBLIC TEST", model, pub_test)
    report("OUR APK-LURE TEST", model, test)

    joblib.dump(model, "message_model.joblib")
    print("\nSaved message_model.joblib")


if __name__ == "__main__":
    main()