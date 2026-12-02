# What Makes Iroh Sound Like Iroh?

An NLP and stylometric analysis comparing Uncle Iroh's dialogue from *Avatar: The Last Airbender* against traditional proverbs and other ATLA characters, served in an interactive Streamlit dashboard.

## Features

- **Linguistic Fingerprint** — Compares pronoun usage (1st/2nd person), gentle hedging, VADER sentiment, and top distinctive TF-IDF n-grams across speakers.
- **Live Iroh-ometer** — Interactive classifier that scores any input quote and highlights word-level contributions.
- **Methodology & Eval** — Displays dataset distribution, holdout test accuracy, Macro F1, and a confusion matrix.

## Run Locally

```bash
# Clone the repository
git clone <YOUR_REPO_URL>
cd <YOUR_REPO_NAME>

# Install dependencies
pip install -r requirements.txt

# Launch the app
streamlit run app.py
```

## Data Sources

- [Avatar: The Last Airbender Complete Transcript](https://www.kaggle.com/datasets/brunovr/avatar-the-last-airbender-complete-transcript/data) (Kaggle, BrunoVR)
- Curated public-domain traditional proverbs (included in `app.py`)
