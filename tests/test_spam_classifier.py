import subprocess
import sys

import pytest
from sklearn.metrics import precision_score, recall_score

from spam_classifier import DATA_FILE, build_baseline, build_model, load_messages, split_messages


@pytest.fixture(scope="module")
def data():
    return load_messages()


def test_labels_are_clean(data):
    assert set(data["label"]) == {"ham", "spam"}
    assert data["text"].str.strip().ne("").all()


def test_message_split_over_columns_is_joined(tmp_path):
    path = tmp_path / "sms.csv"
    path.write_text("v1,v2,,,\nham,first, second,,\nspam,only,,,\n", encoding="latin-1")
    assert load_messages(path)["text"].tolist() == ["first, second", "only"]


def test_near_duplicates_are_removed(tmp_path):
    path = tmp_path / "sms.csv"
    path.write_text("v1,v2,,,\nspam,Call 0901 NOW!,,,\nspam,call 0777 now,,,\nham,hi,,,\n", encoding="latin-1")
    assert len(load_messages(path)) == 2


def test_model_catches_more_spam_than_the_baseline(data):
    x_train, x_test, y_train, y_test = split_messages(data)
    model = build_model().fit(x_train, y_train).predict(x_test)
    baseline = build_baseline().fit(x_train, y_train).predict(x_test)
    recall = recall_score(y_test, model, pos_label="spam")
    assert recall > recall_score(y_test, baseline, pos_label="spam")
    assert recall >= 0.90
    assert precision_score(y_test, model, pos_label="spam") >= 0.95


def test_command_line_classifies_messages():
    messages = ["WINNER! Claim your free prize, call 09061701461 now", "Are we still meeting for lunch?"]
    result = subprocess.run(
        [sys.executable, str(DATA_FILE.with_name("spam_classifier.py")), *messages],
        capture_output=True, text=True, check=True,
    )
    spam, ham = result.stdout.splitlines()
    assert spam.startswith("SPAM") and ham.startswith("ham")
