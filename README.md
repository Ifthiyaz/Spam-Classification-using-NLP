# Spam Classification using NLP

[![tests](https://github.com/Ifthiyaz/Spam-Classification-using-NLP/actions/workflows/tests.yml/badge.svg)](https://github.com/Ifthiyaz/Spam-Classification-using-NLP/actions/workflows/tests.yml)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ifthiyaz/Spam-Classification-using-NLP/blob/main/Spam_Classification_using_NLP_.ipynb)

A small, readable SMS spam classifier in Python. The dataset is included, so you can run it in a few minutes.

![Messages go through a spam detector to the spam folder or the inbox](image.png)

## Results

Both models were tested on the same 1,020 messages, which were not used for training:

| | Baseline (words + Naive Bayes) | Model (letter patterns + logistic regression) |
|---|---:|---:|
| Spam caught | 82 of 120 (68%) | **110 of 120 (92%)** |
| Real messages wrongly flagged | 0 of 900 | 5 of 900 |
| Accuracy | 96.3% | 98.5% |

Accuracy hides the difference. Only 12% of the messages are spam, so always answering "not spam" already scores 88%.

## Run it

```bash
git clone https://github.com/Ifthiyaz/Spam-Classification-using-NLP
cd Spam-Classification-using-NLP
pip install -r requirements.txt

python spam_classifier.py "WINNER! Claim your free prize, call 09061701461 now"
python spam_classifier.py --evaluate
```

Or open the [notebook in Google Colab](https://colab.research.google.com/github/Ifthiyaz/Spam-Classification-using-NLP/blob/main/Spam_Classification_using_NLP_.ipynb). It explains each step and needs no Google Drive setup.

## How it works

1. **Clean the data:** join messages that were split over several columns, and remove near-copies so the same message can't be in both training and testing.
2. **Turn text into numbers:** TF-IDF on patterns of 2 to 5 letters. These also match spellings such as `txt` or `fr33`.
3. **Classify:** logistic regression, weighted so the smaller spam class counts equally.

## Limits

- The messages are in English and many years old. The model can miss newer scams, such as fake bank or parcel messages. For example, it rates "Your bank account is locked. Verify at http://bit.ly/x" as not spam.
- It's a learning project, not a security filter.

## Data and license

The messages come from the [SMS Spam Collection](https://doi.org/10.24432/C5CC84) by Tiago Almeida and José María Gómez Hidalgo (UCI Machine Learning Repository, CC BY 4.0). The code is under the [MIT License](LICENSE).

Contributions are welcome. To run the tests: `pip install pytest`, then `pytest`.
