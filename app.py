import re
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

st.set_page_config(page_title="What Makes Iroh Sound Like Iroh?", page_icon="🍵", layout="wide")

# --- Public-domain traditional proverbs ---
PROVERBS = [
    "A stitch in time saves nine.",
    "Actions speak louder than words.",
    "Still waters run deep.",
    "The early bird catches the worm.",
    "Where there is a will, there is a way.",
    "A journey of a thousand miles begins with a single step.",
    "Fortune favors the bold.",
    "Better late than never.",
    "Birds of a feather flock together.",
    "Do not count your chickens before they hatch.",
    "Every cloud has a silver lining.",
    "Honesty is the best policy.",
    "Look before you leap.",
    "Necessity is the mother of invention.",
    "No man is an island.",
    "Practice makes perfect.",
    "Rome was not built in a day.",
    "Silence is golden.",
    "Strike while the iron is hot.",
    "The pen is mightier than the sword.",
    "Time heals all wounds.",
    "Two wrongs do not make a right.",
    "When in Rome, do as the Romans do.",
    "You reap what you sow.",
    "A rolling stone gathers no moss.",
    "All that glitters is not gold.",
    "An ounce of prevention is worth a pound of cure.",
    "Beggars cannot be choosers.",
    "Blood is thicker than water.",
    "Curiosity killed the cat.",
    "Do not bite the hand that feeds you.",
    "Do not judge a book by its cover.",
    "Do not put all your eggs in one basket.",
    "Easy come, easy go.",
    "Familiarity breeds contempt.",
    "Good things come to those who wait.",
    "Haste makes waste.",
    "If it is not broken, do not fix it.",
    "It takes two to tango.",
    "Knowledge is power.",
    "Laughter is the best medicine.",
    "Lightning never strikes twice in the same place.",
    "Make hay while the sun shines.",
    "Money does not grow on trees.",
    "Once bitten, twice shy.",
    "Out of sight, out of mind.",
    "Patience is a virtue.",
    "Pride goes before a fall.",
    "Slow and steady wins the race.",
    "The grass is always greener on the other side.",
    "The squeaky wheel gets the grease.",
    "There is no smoke without fire.",
    "Too many cooks spoil the broth.",
    "Variety is the spice of life.",
    "Waste not, want not.",
    "When the going gets tough, the tough get going.",
    "You cannot have your cake and eat it too.",
    "You cannot teach an old dog new tricks.",
    "A watched pot never boils.",
    "Absence makes the heart grow fonder.",
    "A fool and his money are soon parted.",
    "A penny saved is a penny earned.",
    "All good things must come to an end.",
    "Barking dogs seldom bite.",
    "Beauty is in the eye of the beholder.",
    "Cleanliness is next to godliness.",
    "Discretion is the better part of valor.",
    "Do not cry over spilled milk.",
    "Empty vessels make the most noise.",
    "Every dog has its day.",
    "Fools rush in where angels fear to tread.",
    "Great minds think alike.",
    "He who hesitates is lost.",
    "Hope for the best, prepare for the worst.",
    "Ignorance is bliss.",
    "In unity there is strength.",
    "It is always darkest before the dawn.",
    "Keep your friends close and your enemies closer.",
    "Let sleeping dogs lie.",
    "Like father, like son.",
    "Many hands make light work.",
    "Misery loves company.",
    "Nothing ventured, nothing gained.",
    "Old habits die hard.",
    "Opportunity seldom knocks twice.",
    "People who live in glass houses should not throw stones.",
    "Prevention is better than cure.",
    "Smooth seas do not make skillful sailors.",
    "The apple never falls far from the tree.",
    "The road to hell is paved with good intentions.",
    "There is no place like home.",
    "Truth is stranger than fiction.",
    "Two heads are better than one.",
    "What goes around comes around.",
    "Wisdom begins in wonder.",
    "A calm sea does not make a skilled sailor.",
    "A friend in need is a friend indeed.",
    "A leopard cannot change its spots.",
    "A tree is known by its fruit.",
    "Better safe than sorry.",
]

ANALYZER = SentimentIntensityAnalyzer()
HEDGES = {"maybe", "perhaps", "sometimes", "might", "could", "seem", "seems", "believe", "think", "often", "may"}
SECOND_PERSON = {"you", "your", "yourself", "yours", "you're", "you've", "you'll"}
FIRST_PERSON = {"i", "me", "my", "myself", "mine", "i'm", "i've", "i'll"}


def clean_script(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = re.sub(r"\[.*?\]", " ", text)  # strip [stage directions]
    text = re.sub(r"\s+", " ", text).strip()
    return text


def extract_style_features(text: str) -> dict:
    words = re.findall(r"[a-zA-Z']+", text.lower())
    n = max(len(words), 1)
    return {
        "word_count": len(words),
        "second_person_rate": sum(w in SECOND_PERSON for w in words) / n * 100,
        "first_person_rate": sum(w in FIRST_PERSON for w in words) / n * 100,
        "hedge_rate": sum(w in HEDGES for w in words) / n * 100,
        "has_question": 100.0 if "?" in text else 0.0,
        "sentiment": ANALYZER.polarity_scores(text)["compound"],
    }


@st.cache_data
def load_dataset():
    raw = pd.read_csv("atla_quotes/ATLA-episodes-scripts.csv", encoding="latin1")
    raw = raw.dropna(subset=["Character", "script"]).copy()
    raw["Character"] = raw["Character"].astype(str).str.strip()
    raw["clean_text"] = raw["script"].apply(clean_script)
    raw["word_count"] = raw["clean_text"].apply(lambda x: len(x.split()))

    # Filter out short filler lines ("Zuko!", "More tea?")
    iroh_df = raw[(raw["Character"] == "Iroh") & (raw["word_count"] >= 7)][["clean_text"]].copy()
    iroh_df["label"] = "Uncle Iroh"

    other_df = raw[(raw["Character"] != "Iroh") & (raw["word_count"] >= 7)][["clean_text"]].copy()
    other_df = other_df.sample(n=min(len(iroh_df), len(other_df)), random_state=42)
    other_df["label"] = "Other ATLA Characters"

    prov_df = pd.DataFrame({"clean_text": PROVERBS, "label": "Traditional Proverbs"})

    df = pd.concat([iroh_df, other_df, prov_df], ignore_index=True)
    feats = pd.DataFrame([extract_style_features(t) for t in df["clean_text"]])
    return pd.concat([df, feats], axis=1)


@st.cache_resource
def train_model(df: pd.DataFrame):
    style_cols = ["word_count", "second_person_rate", "first_person_rate", "hedge_rate", "has_question", "sentiment"]
    X_train, X_test, y_train, y_test = train_test_split(
        df[["clean_text"] + style_cols], df["label"], test_size=0.2, stratify=df["label"], random_state=42
    )

    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=3000, stop_words="english")
    scaler = StandardScaler()

    X_tr_text = vec.fit_transform(X_train["clean_text"])
    X_te_text = vec.transform(X_test["clean_text"])
    X_tr_style = csr_matrix(scaler.fit_transform(X_train[style_cols]))
    X_te_style = csr_matrix(scaler.transform(X_test[style_cols]))

    clf = LogisticRegression(max_iter=1000, class_weight="balanced", C=1.5)
    clf.fit(hstack([X_tr_text, X_tr_style]), y_train)

    y_pred = clf.predict(hstack([X_te_text, X_te_style]))
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred, average="macro"),
        "cm": confusion_matrix(y_test, y_pred, labels=clf.classes_),
        "classes": clf.classes_,
    }
    return vec, scaler, clf, style_cols, metrics


# --- App Header ---
st.title("🍵 What Makes Iroh Sound Like Iroh?")
st.caption("An NLP & stylometric comparison of Uncle Iroh vs. Traditional Proverbs and Other ATLA Characters")

df = load_dataset()
vec, scaler, clf, style_cols, metrics = train_model(df)

tab1, tab2, tab3 = st.tabs(["📊 Linguistic Fingerprint", "🔮 Live Iroh-ometer", "🧪 Methodology & Eval"])

# --- TAB 1: LINGUISTIC FINGERPRINT ---
with tab1:
    st.subheader("Why Iroh Doesn't Sound Like a Fortune Cookie")
    summary = df.groupby("label")[["second_person_rate", "first_person_rate", "hedge_rate", "has_question", "sentiment"]].mean().reset_index()

    c1, c2 = st.columns(2)
    with c1:
        melted = summary.melt(
            id_vars="label",
            value_vars=["second_person_rate", "first_person_rate", "hedge_rate"],
            var_name="Feature",
            value_name="Avg % of Words",
        )
        melted["Feature"] = melted["Feature"].replace({
            "second_person_rate": "2nd-Person (you/your)",
            "first_person_rate": "1st-Person (I/my)",
            "hedge_rate": "Gentle Hedging (maybe/sometimes)",
        })
        fig1 = px.bar(melted, x="Feature", y="Avg % of Words", color="label", barmode="group",
                      title="Relational & Conversational Markers")
        st.plotly_chart(fig1, use_container_width=True)

    with c2:
        fig2 = px.bar(summary, x="label", y="sentiment", color="label",
                      title="Average VADER Sentiment (-1 = Negative, +1 = Positive)",
                      labels={"sentiment": "Compound Sentiment", "label": ""})
        fig2.update_layout(showlegend=False)
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("---")
    st.subheader("Top Words & Phrases Pushing the Model Toward Uncle Iroh")
    iroh_idx = list(clf.classes_).index("Uncle Iroh")
    vocab = np.array(vec.get_feature_names_out())
    iroh_weights = clf.coef_[iroh_idx][: len(vocab)]
    top_idx = np.argsort(iroh_weights)[-12:][::-1]
    top_df = pd.DataFrame({"Phrase": vocab[top_idx], "Weight": iroh_weights[top_idx]})
    fig3 = px.bar(top_df[::-1], x="Weight", y="Phrase", orientation="h", title="Most Distinctive Iroh N-Grams (TF-IDF + LogReg)")
    st.plotly_chart(fig3, use_container_width=True)

# --- TAB 2: LIVE IROH-OMETER ---
with tab2:
    st.subheader("Test Any Quote on the Iroh-ometer")
    col_p1, col_p2, col_p3 = st.columns(3)
    if "quote_input" not in st.session_state:
        st.session_state.quote_input = "Sometimes the best way to solve your own problems is to help someone else."

    if col_p1.button("Try an Iroh-style line"):
        st.session_state.quote_input = "Sometimes life is like a dark tunnel, and if you just keep moving, you will come to a better place."
    if col_p2.button("Try a Traditional Proverb"):
        st.session_state.quote_input = "A stitch in time saves nine, and haste makes waste."
    if col_p3.button("Try a Generic Action Line"):
        st.session_state.quote_input = "We have to get out of here before the guards find us!"

    user_text = st.text_area("Paste or type a quote:", key="quote_input", height=100)

    if user_text.strip():
        feats = extract_style_features(user_text)
        X_u_text = vec.transform([user_text])
        X_u_style = csr_matrix(scaler.transform(pd.DataFrame([feats])[style_cols]))
        probs = clf.predict_proba(hstack([X_u_text, X_u_style]))[0]

        prob_df = pd.DataFrame({"Class": clf.classes_, "Probability": probs * 100}).sort_values("Probability", ascending=True)
        fig_prob = px.bar(prob_df, x="Probability", y="Class", orientation="h", range_x=[0, 100],
                          title="Model Prediction (%)", text=prob_df["Probability"].map(lambda x: f"{x:.1f}%"))
        st.plotly_chart(fig_prob, use_container_width=True)

        # Word-level highlight for Iroh class
        iroh_idx = list(clf.classes_).index("Uncle Iroh")
        vocab_map = vec.vocabulary_
        weights = clf.coef_[iroh_idx]
        tokens = user_text.split()
        highlighted = []
        for tok in tokens:
            clean_tok = re.sub(r"[^a-zA-Z']", "", tok.lower())
            w = weights[vocab_map[clean_tok]] if clean_tok in vocab_map else 0.0
            if w > 0.25:
                highlighted.append(f"<span style='background-color:#d4edda;color:#155724;padding:2px 5px;border-radius:4px;'>{tok}</span>")
            elif w < -0.25:
                highlighted.append(f"<span style='background-color:#f8d7da;color:#721c24;padding:2px 5px;border-radius:4px;'>{tok}</span>")
            else:
                highlighted.append(tok)

        st.markdown("**Word-Level Influence** (🟢 pushes toward Iroh, 🔴 pushes away):", unsafe_allow_html=True)
        st.markdown(" ".join(highlighted), unsafe_allow_html=True)

# --- TAB 3: METHODOLOGY & EVAL ---
with tab3:
    st.subheader("Corpus & Model Performance")
    m1, m2, m3 = st.columns(3)
    m1.metric("Total Samples", len(df))
    m2.metric("Test Accuracy", f"{metrics['accuracy']*100:.1f}%")
    m3.metric("Macro F1 Score", f"{metrics['f1']*100:.1f}%")

    st.write("**Class Distribution:**", df["label"].value_counts().to_dict())

    cm_fig = px.imshow(
        metrics["cm"],
        x=metrics["classes"],
        y=metrics["classes"],
        text_auto=True,
        color_continuous_scale="Teal",
        labels=dict(x="Predicted", y="Actual", color="Count"),
        title="Confusion Matrix (20% Holdout Test Set)",
    )
    st.plotly_chart(cm_fig, use_container_width=True)

    st.markdown("""
    **Pipeline Summary**
    * **Data Cleaning:** Removed bracketed `[stage directions]` and filtered ATLA lines to $\ge 7$ words to remove short filler dialogue.
    * **Features:** TF-IDF (unigrams + bigrams) concatenated with 6 standardized stylometric features (pronoun rates, hedging, questions, length, VADER sentiment).
    * **Model:** Class-balanced Logistic Regression for full feature interpretability.
    * **Next Steps:** Add other fictional mentors (e.g., Yoda, Dumbledore) and compare TF-IDF against Sentence-BERT embeddings.
    """)