
import streamlit as st
import pandas as pd
import pickle
import re
import plotly.express as px
from nltk.tokenize import word_tokenize

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Fake News Detection",
    page_icon="📰",
    layout="wide"
)

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.main {
    background-color: #f5f7fb;
}

.header {
    background: linear-gradient(90deg,#102a56,#2563eb);
    padding: 30px;
    border-radius: 15px;
    color: white;
    text-align: center;
    margin-bottom: 25px;
}

.header h1 {
    color: white;
    font-size: 36px;
}

.header p {
    color: #dbeafe;
    font-size: 16px;
}

.metric-card {
    background: white;
    padding: 22px;
    border-radius: 12px;
    text-align: center;
    border: 1px solid #e2e8f0;
}

.result-fake {
    background: #fee2e2;
    color: #b91c1c;
    padding: 25px;
    border-radius: 12px;
    text-align: center;
    font-size: 28px;
    font-weight: bold;
}

.result-real {
    background: #dcfce7;
    color: #15803d;
    padding: 25px;
    border-radius: 12px;
    text-align: center;
    font-size: 28px;
    font-weight: bold;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# LOAD TRAINED MODEL
# ==========================================

@st.cache_resource
def load_model():

    with open("fake_news_model.pkl", "rb") as f:
        model = pickle.load(f)

    with open("tfidf_vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)

    with open("preprocessing_info.pkl", "rb") as f:
        preprocessing = pickle.load(f)

    return model, vectorizer, preprocessing


try:
    model, vectorizer, preprocessing = load_model()

    stop_words = preprocessing["stop_words"]
    stemmer = preprocessing["stemmer"]

except Exception as e:
    st.error(f"Model loading error: {e}")
    st.stop()


# ==========================================
# TEXT PREPROCESSING
# ==========================================

def preprocess_text(text):

    text = str(text).lower()

    text = re.sub(
        r'http\S+|www\S+',
        '',
        text
    )

    text = re.sub(
        r'[^a-zA-Z\s]',
        ' ',
        text
    )

    tokens = word_tokenize(text)

    tokens = [
        word for word in tokens
        if word not in stop_words and len(word) > 1
    ]

    tokens = [
        stemmer.stem(word)
        for word in tokens
    ]

    return " ".join(tokens)


# ==========================================
# PREDICTION FUNCTION
# ==========================================

def predict_news(news):

    cleaned_text = preprocess_text(news)

    if not cleaned_text.strip():
        return None, None

    vector = vectorizer.transform([cleaned_text])

    prediction = model.predict(vector)[0]

    if prediction == 0:
        return "Fake News", "Fake"

    return "Real News", "Real"


# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title("📰 NEWS GUARD")

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "News Detection",
        "About Project"
    ]
)

st.sidebar.markdown("---")

st.sidebar.info(
    "AI-powered Fake News Detection "
    "using NLP and Machine Learning."
)


# ==========================================
# DASHBOARD PAGE
# ==========================================

if page == "Dashboard":

    st.markdown("""
    <div class="header">
        <h1>FAKE NEWS DETECTION</h1>
        <p>AI-Powered News Verification Dashboard</p>
        <p>Natural Language Processing + Machine Learning</p>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Project Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("ML Model", type(model).__name__)

    col2.metric("Feature Extraction", "TF-IDF")

    col3.metric("Classification", "Binary")

    st.markdown("---")

    st.subheader("How It Works")

    a, b, c = st.columns(3)

    a.info("1. Enter News\n\nPaste your news article.")

    b.info("2. Analyze Text\n\nNLP processes the article.")

    c.info("3. Get Result\n\nModel predicts the category.")

    st.markdown("---")

    st.warning(
        "Predictions are model classifications, "
        "not independent verification of factual accuracy."
    )


# ==========================================
# NEWS DETECTION PAGE
# ==========================================

elif page == "News Detection":

    st.title("🔍 News Detection")

    st.write(
        "Enter a news headline or complete article "
        "to classify its text."
    )

    news = st.text_area(
        "Enter News Article",
        height=220,
        placeholder="Paste your news article here..."
    )

    if st.button("🔎 Analyze News", use_container_width=True):

        if len(news.strip()) < 20:

            st.warning("Please enter a longer news article.")

        else:

            with st.spinner("Analyzing news content..."):

                result, category = predict_news(news)

            if result is None:

                st.warning("Please enter meaningful English text.")

            else:

                st.session_state["last_result"] = result
                st.session_state["last_news"] = news

                if category == "Fake":

                    st.markdown(
                        '<div class="result-fake">'
                        '⚠️ FAKE NEWS'
                        '</div>',
                        unsafe_allow_html=True
                    )

                else:

                    st.markdown(
                        '<div class="result-real">'
                        '✅ REAL NEWS'
                        '</div>',
                        unsafe_allow_html=True
                    )

                st.markdown("### Analysis Explanation")

                st.info(
                    "The trained machine learning model classified "
                    "the submitted text based on patterns learned "
                    "from the training dataset. This is not proof "
                    "of factual accuracy."
                )

                word_count = len(news.split())

                col1, col2 = st.columns(2)

                col1.metric("Article Words", word_count)

                col2.metric("Prediction", result)


# ==========================================
# ABOUT PROJECT
# ==========================================

elif page == "About Project":

    st.title("About Fake News Detection")

    st.write("""
    This project uses Natural Language Processing and
    Machine Learning to classify news articles.

    ### Technologies Used

    - Python
    - Pandas
    - NumPy
    - NLTK
    - Scikit-learn
    - TF-IDF Vectorizer
    - Streamlit

    ### Machine Learning Algorithms

    - Logistic Regression
    - Naive Bayes
    - Decision Tree
    - Random Forest
    - Support Vector Machine

    ### Project Objective

    To develop an automated text classification system
    that identifies patterns in news articles and predicts
    whether their text belongs to the Real or Fake category.

    ### Limitation

    Predictions are not a substitute for independent
    fact-checking.
    """)
