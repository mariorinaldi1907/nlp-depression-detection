# Detecting Depression in Online Discourse (NLP)

A Jupyter notebook that classifies short social-media statements into seven mental-health categories. It compares a classic TF-IDF + Logistic Regression pipeline with a fine-tuned BERT model.

> This is an academic text-classification exercise. It is not a diagnostic tool and should not be used to assess anyone's mental health.

## Results

Test set: 20% of about 52,700 statements, with 7 classes (Anxiety, Bipolar, Depression, Normal, Personality disorder, Stress, Suicidal).

| Model | Accuracy | Weighted F1 |
|-------|----------|-------------|
| Bag-of-Words + Multinomial Naive Bayes (baseline) | 0.64 | 0.64 |
| **TF-IDF (5k features) + Logistic Regression** | **0.77** | **0.77** |
| BERT `bert-base-uncased`, fine-tuned on 100 examples (CPU) | 0.39 | 0.36 |

Logistic Regression is strongest on the Normal (F1 0.91), Anxiety (0.80) and Bipolar (0.78) classes. It is weakest on the small Personality disorder (0.59) and Stress (0.58) classes. BERT was fine-tuned on only 100 examples so it would run on a laptop CPU. Its score shows what happens with too little training data, not what BERT can do on the full dataset. It also moves a little between runs: my re-run scored 0.41 accuracy.

## What's in the notebook

1. **Exploration:** class distribution and word clouds per class
2. **Preprocessing:** lowercasing, URL and punctuation removal, tokenisation, stop-word removal and lemmatisation with NLTK
3. **Baseline:** Bag-of-Words with Naive Bayes, with a confusion matrix and per-class metrics
4. **Comparison:** TF-IDF + Logistic Regression against BERT fine-tuned with Hugging Face `transformers`
5. **Discussion:** error analysis, trade-offs (accuracy, speed, interpretability) and reflections

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Then download the dataset (see below) into `data/` and open the notebook:

```bash
jupyter notebook depression-detection.ipynb
```

The BERT section downloads `bert-base-uncased` (about 440 MB) the first time it runs. On my laptop's CPU, the whole notebook ran end to end in about 16 minutes.

## Data

The notebook uses **[Sentiment Analysis for Mental Health](https://www.kaggle.com/datasets/suchintikasarkar/sentiment-analysis-for-mental-health)** on Kaggle, which combines several public Reddit and Twitter datasets. Download `Combined Data.csv` and save it as:

```
data/Combined Data.csv
```

The dataset is not included in this repository because it contains statements written by real people about their mental health.

## Tech stack

Python, pandas, scikit-learn, NLTK, PyTorch, Hugging Face Transformers, Matplotlib, Seaborn, WordCloud

## What I learned

- A well-tuned linear model on TF-IDF features is a hard baseline to beat when compute is limited
- Class imbalance matters: the smallest classes have the lowest recall for every model
- Transformer fine-tuning needs enough data and compute to pay off

## Background

Coursework for the Natural Language Processing module of my BSc Computer Science (University of London).
