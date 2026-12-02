WHAT MAKES IROH SOUND LIKE IROH?

================================



An NLP and stylometric analysis comparing Uncle Iroh's dialogue from

Avatar: The Last Airbender against Traditional Proverbs and Other ATLA

Characters, served in an interactive Streamlit dashboard.



FEATURES

--------

- Linguistic Fingerprint: Compares pronoun usage (1st/2nd person),

  gentle hedging, VADER sentiment, and top distinctive TF-IDF n-grams.

- Live Iroh-ometer: Interactive classifier that scores any input quote

  and highlights word-level contributions.

- Methodology & Eval: Displays dataset distribution, holdout test

  accuracy, Macro F1, and a confusion matrix.



HOW TO RUN LOCALLY

------------------

1. Clone this repository:

   git clone <YOUR_REPO_URL>

   cd <YOUR_REPO_NAME>



2. Install dependencies:

   pip install -r requirements.txt



3. Launch the Streamlit app:

   streamlit run app.py



DATA SOURCES

------------

- Avatar: The Last Airbender transcripts from Kaggle (BrunoVR):

  https://www.kaggle.com/datasets/brunovr/avatar-the-last-airbender-complete-transcript/data

- Curated public-domain traditional proverbs included in app.py.