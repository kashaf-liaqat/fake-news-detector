# Fake News Detector

A text classifier that separates fake/hyperpartisan articles from mainstream wire-style news, built on the ISOT Fake and Real News dataset. The project also investigates **what the model actually learned**, and shows where it fails.

## Results

| Metric | Value |
|---|---|
| Test accuracy | 98.03% |
| 5-fold CV accuracy | 98.28% ± 0.14% |
| Accuracy after removing 71 top indicator words | 96.26% |
| Fake articles missed (called real) | 116 of 3,486 |
| Real articles flagged (called fake) | 36 of 4,239 |

## Pipeline

1. **Explore**: found two data leaks: `subject` (zero overlap between classes) and the `(Reuters)` dateline.
2. **Clean**: dropped `subject` and `date`, removed duplicates (about 6,300 rows), stripped datelines, URLs and handles.
3. **Model**: TF-IDF (1-2 grams) + Logistic Regression.
4. **Evaluate**: confusion matrix, cross-validation, error analysis, top-word inspection, ablation test.
5. **Demo**: Streamlit app with word-level explanations.

## Key finding: the model detects style, not truth

- "Real" indicators are wire-reporting habits: `said`, `told reporters`, `spokesman`, `ministry`, weekdays.
- "Fake" indicators are web-publishing habits: `video`, `featured image`, `getty images`, `watch`, `breaking`.
- An **invented** story written in formal wire style was rated real with 99.7% confidence.
- A plausible story written informally was rated fake with 97.7% confidence.

### Test 1: invented story in formal wire style, rated REAL
![Moon base test](Images/moon_base.png)

### Test 2: plausible story in informal style, rated FAKE
![Bridge test](Images/bridge.png)

## Limitations

- Labels come from the **source**, not from fact-checking each claim.
- One real source (Reuters) vs. several fake sites, all U.S. politics, 2016 to 2017.
- Not tested on other outlets or topics; expect weaker performance outside this distribution.
- Confidence scores are overconfident on out-of-distribution text.

## Run it

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
# download Fake.csv and True.csv from Kaggle into data/, then run notebooks 02 and 03
streamlit run app.py
```

## Possible improvements

- Fine-tune a transformer (e.g. DistilBERT) and compare.
- Evaluate on a different dataset (e.g. LIAR or FakeNewsNet) to measure real generalization.
- Add claim-level fact-checking with retrieval.