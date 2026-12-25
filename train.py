import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_union

from text_utils import clean

SPAMSHIELD = "SpamShield-Datasets/combined.parquet"
SMS = "dataset_sms_spam_v1.csv"
SCAM_CATEGORIES = {"phishing", "scam", "job_scam", "giveaway", "crypto"}


def load_spamshield():
    df = pd.read_parquet(SPAMSHIELD)
    df["label"] = df["label"].astype(int)
    df = df[df["language"].isin(["Indonesian", "English"])]
    # Drop plain advertising so the model learns "scam", not "promo"
    df = df[(df.label == 0) | df["category"].isin(SCAM_CATEGORIES)]
    print("SpamShield rows by language and label:")
    print(df.groupby(["language", "label"]).size())

    indonesian = df[df.language == "Indonesian"]
    english = df[df.language == "English"]
    # English is huge, so cap it to stop it drowning out Indonesian
    english = english.sample(min(len(english), 2000), random_state=42)
    return pd.concat([indonesian, english])[["text", "label"]]


def load_sms():
    df = pd.read_csv(SMS)
    df.columns = [c.strip().lower() for c in df.columns]
    df["label"] = df["label"].astype(int)
    df = df[df.label.isin([0, 1])]  # 0 normal, 1 fraud, 2 promo (dropped)
    return df.rename(columns={"teks": "text"})[["text", "label"]]


def load_public():
    big, sms = load_spamshield(), load_sms()
    print("SpamShield:", len(big), "| Indonesian SMS:", len(sms))
    return pd.concat([big, sms])


def prepare(df):
    df = df.dropna(subset=["text", "label"]).copy()
    df["text"] = df["text"].map(clean)
    df["label"] = df["label"].astype(int)
    return df[df.text != ""].drop_duplicates(subset="text")


def report(name, model, df):
    pred = model.predict(df.text)
    print(f"\n===== {name} ({len(df)} messages) =====")
    print(classification_report(df.label, pred, labels=[0, 1],
                                target_names=["normal", "scam"],
                                digits=3, zero_division=0))
    print("Confusion matrix [rows=true, cols=predicted]:")
    print(confusion_matrix(df.label, pred, labels=[0, 1]))
    
    for text, true, guess in zip(df.text, df.label, pred):
        if true != guess and len(df) < 500:
            print(f"WRONG (true={true}, guess={guess}): {text}")


def main():
    own = pd.read_csv("own_messages.csv")
    own_train = prepare(own[own.split == "train"])
    own_test = prepare(own[own.split == "test"])

    public = prepare(load_public())
    public = public[~public.text.isin(own_test.text)]
    print(public.label.value_counts())

    pub_train, pub_test = train_test_split(
        public, test_size=0.2, stratify=public.label, random_state=42)

    train = pd.concat([pub_train, own_train[["text", "label"]]])
    # Our few local examples count more than generic ones
    weights = [1.0] * len(pub_train) + [10.0] * len(own_train)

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
    model.fit(train.text, train.label, clf__sample_weight=weights)

    report("PUBLIC TEST", model, pub_test)
    report("OUR APK-LURE TEST", model, own_test)

    joblib.dump(model, "message_model.joblib")
    print("\nSaved message_model.joblib")


if __name__ == "__main__":
    main()
