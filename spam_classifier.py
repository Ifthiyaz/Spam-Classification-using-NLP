"""SMS spam classifier: character TF-IDF features and logistic regression.

Check messages:  python spam_classifier.py "You won a prize! Call now"
Show the scores: python spam_classifier.py --evaluate
"""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline, make_pipeline

DATA_FILE = Path(__file__).with_name("Spam Classification using NLP Data Set.csv")
LABELS = ["ham", "spam"]


def load_messages(path: Path = DATA_FILE) -> pd.DataFrame:
    """Return unique messages with the columns ``label`` and ``text``."""
    raw = pd.read_csv(path, encoding="latin-1", dtype=str, keep_default_na=False)
    # Some messages with commas and quotes are spread over the unnamed columns.
    text = raw.iloc[:, 1:].agg(",".join, axis=1).str.rstrip(",")
    data = pd.DataFrame({"label": raw.iloc[:, 0], "text": text})
    # Copies that differ only in case, punctuation or numbers would otherwise
    # land in both the training and the test set and inflate the score.
    key = (
        data["text"].str.lower()
        .str.replace(r"\d+", "0", regex=True)
        .str.replace(r"\W+", " ", regex=True)
        .str.strip()
    )
    return data[~key.duplicated()].reset_index(drop=True)


def split_messages(data: pd.DataFrame):
    """Split into train and test sets with the same share of spam in each."""
    return train_test_split(
        data["text"], data["label"], test_size=0.2, stratify=data["label"], random_state=42
    )


def build_baseline() -> Pipeline:
    """Word counts and Naive Bayes, the approach this project started with."""
    return make_pipeline(TfidfVectorizer(max_features=3000), MultinomialNB())


def build_model() -> Pipeline:
    """Short letter patterns, which also catch spellings such as 'fr33' or 'txt'."""
    return make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True),
        LogisticRegression(class_weight="balanced", max_iter=2000),
    )


def evaluate() -> None:
    x_train, x_test, y_train, y_test = split_messages(load_messages())
    for name, model in (("Baseline", build_baseline()), ("Model", build_model())):
        predicted = model.fit(x_train, y_train).predict(x_test)
        print(f"== {name} on {len(x_test)} unseen messages")
        print(classification_report(y_test, predicted, labels=LABELS, digits=3))
        (_, false_alarms), (missed, caught) = confusion_matrix(y_test, predicted, labels=LABELS)
        print(f"Spam caught: {caught} of {caught + missed}. Real messages flagged: {false_alarms}.\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Classify SMS messages as spam or ham.")
    parser.add_argument("messages", nargs="*", help="messages to classify, in quotes")
    parser.add_argument("--evaluate", action="store_true", help="print the test scores")
    args = parser.parse_args()
    if not args.messages and not args.evaluate:
        parser.error("give a message in quotes, or use --evaluate")
    if args.evaluate:
        evaluate()
    if args.messages:
        data = load_messages()
        model = build_model().fit(data["text"], data["label"])
        spam_column = list(model.classes_).index("spam")
        for message, scores in zip(args.messages, model.predict_proba(args.messages)):
            label = "SPAM" if scores[spam_column] >= 0.5 else "ham"
            print(f"{label:4}  {scores[spam_column]:4.0%} spam  {message}")


if __name__ == "__main__":
    main()
