
import streamlit as st
import pandas as pd
import pickle
import re
import os
import plotly.express as px
from datetime import datetime


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="NewsGuard AI | Fake News Detection",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# 2. SESSION STATE INITIALIZATION
# ============================================================

if "history" not in st.session_state:
    st.session_state.history = []

if "theme" not in st.session_state:
    st.session_state.theme = "Dark"

if "navigate_to_detection" not in st.session_state:
    st.session_state.navigate_to_detection = False

if "navigation" not in st.session_state:
    st.session_state.navigation = "Dashboard"


# ============================================================
# 3. THEME SETTINGS
# ============================================================

st.sidebar.markdown("## 🎨 Appearance")

theme = st.sidebar.selectbox(
    "Choose Theme",
    ["Dark", "Light"],
    key="theme"
)

if theme == "Dark":
    BG = "#0B1120"
    CARD = "#151F32"
    TEXT = "#F1F5F9"
    MUTED = "#94A3B8"
    BORDER = "#263449"
    INPUT = "#101A2B"
else:
    BG = "#F4F7FB"
    CARD = "#FFFFFF"
    TEXT = "#172033"
    MUTED = "#64748B"
    BORDER = "#E2E8F0"
    INPUT = "#FFFFFF"


# ============================================================
# 4. CUSTOM CSS
# ============================================================

st.markdown(f"""
<style>

.stApp {{
    background-color: {BG};
    color: {TEXT};
}}

.block-container {{
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1500px;
}}

[data-testid="stSidebar"] {{
    background-color: {CARD};
    border-right: 1px solid {BORDER};
}}

[data-testid="stSidebar"] * {{
    color: {TEXT};
}}

h1, h2, h3, h4, label {{
    color: {TEXT};
}}

p {{
    color: {MUTED};
}}

/* HERO HEADER */

.hero {{
    background: linear-gradient(
        120deg,
        #172554,
        #1D4ED8,
        #2563EB
    );
    padding: 35px;
    border-radius: 20px;
    margin-bottom: 25px;
    box-shadow: 0 10px 30px rgba(37,99,235,0.15);
}}

.hero h1 {{
    color: white !important;
    font-size: clamp(25px, 4vw, 40px);
    font-weight: 800;
    margin-bottom: 8px;
}}

.hero p {{
    color: #DBEAFE !important;
    font-size: 16px;
}}

/* DASHBOARD CARDS */

.metric-card {{
    background: {CARD};
    border: 1px solid {BORDER};
    padding: 22px;
    border-radius: 16px;
    min-height: 135px;
    transition: all 0.25s ease;
}}

.metric-card:hover {{
    transform: translateY(-4px);
    border-color: #3B82F6;
    box-shadow: 0 10px 25px rgba(37,99,235,0.12);
}}

.metric-label {{
    color: {MUTED};
    font-size: 14px;
    margin-bottom: 12px;
}}

.metric-value {{
    color: {TEXT};
    font-size: 30px;
    font-weight: 800;
}}

.metric-icon {{
    font-size: 24px;
}}

/* SECTION HEADINGS */

.section-heading {{
    font-size: 22px;
    font-weight: 750;
    color: {TEXT};
    margin-top: 25px;
    margin-bottom: 15px;
}}

/* PREDICTION RESULTS */

.fake-result {{
    background: rgba(239,68,68,0.12);
    border: 1px solid #EF4444;
    padding: 25px;
    border-radius: 16px;
    text-align: center;
    color: #F87171;
    font-size: 27px;
    font-weight: 800;
}}

.real-result {{
    background: rgba(34,197,94,0.12);
    border: 1px solid #22C55E;
    padding: 25px;
    border-radius: 16px;
    text-align: center;
    color: #4ADE80;
    font-size: 27px;
    font-weight: 800;
}}

/* BUTTONS */

.stButton > button,
.stDownloadButton > button {{
    border-radius: 10px;
    border: none;
    background: linear-gradient(90deg, #2563EB, #4F46E5);
    color: white;
    font-weight: 650;
    padding: 10px 20px;
    transition: all 0.2s ease;
}}

.stButton > button:hover,
.stDownloadButton > button:hover {{
    transform: translateY(-2px);
    box-shadow: 0 5px 15px rgba(37,99,235,0.3);
    color: white;
}}

/* INPUTS */

.stTextArea textarea,
.stTextInput input {{
    background-color: {INPUT};
    color: {TEXT};
    border: 1px solid {BORDER};
    border-radius: 12px;
}}

/* EXPANDERS */

[data-testid="stExpander"] {{
    border: 1px solid {BORDER};
    border-radius: 12px;
}}

/* FOOTER */

.footer {{
    text-align: center;
    color: {MUTED};
    font-size: 13px;
    padding: 25px 0 10px 0;
    border-top: 1px solid {BORDER};
    margin-top: 35px;
}}

/* RESPONSIVE DESIGN */

@media screen and (max-width: 768px) {{

    .block-container {{
        padding: 1rem 0.8rem 2rem 0.8rem;
    }}

    .hero {{
        padding: 22px;
        border-radius: 14px;
    }}

    .hero h1 {{
        font-size: 27px;
    }}

    .metric-card {{
        padding: 15px;
        min-height: 110px;
    }}

    .metric-value {{
        font-size: 23px;
    }}

    .section-heading {{
        font-size: 19px;
    }}

    .fake-result,
    .real-result {{
        font-size: 22px;
        padding: 18px;
    }}

}}

@media screen and (max-width: 480px) {{

    .block-container {{
        padding-left: 0.5rem;
        padding-right: 0.5rem;
    }}

    .hero h1 {{
        font-size: 23px;
    }}

    .hero p {{
        font-size: 13px;
    }}

}}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 5. LOAD MACHINE LEARNING MODEL
# ============================================================

@st.cache_resource
def load_model():

    required_files = [
        "fake_news_model.pkl",
        "tfidf_vectorizer.pkl",
        "preprocessing_info.pkl"
    ]

    for file in required_files:
        if not os.path.exists(file):
            raise FileNotFoundError(
                f"Required file not found: {file}"
            )

    with open("fake_news_model.pkl", "rb") as f:
        model = pickle.load(f)

    with open("tfidf_vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)

    with open("preprocessing_info.pkl", "rb") as f:
        preprocessing = pickle.load(f)

    return model, vectorizer, preprocessing


try:
    model, vectorizer, preprocessing = load_model()

    stop_words = set(preprocessing["stop_words"])
    stemmer = preprocessing["stemmer"]

except Exception as e:

    st.error(f"Model loading error: {e}")

    st.info(
        "Ensure all three pickle files are in the "
        "same folder as app.py."
    )

    st.stop()


# ============================================================
# 6. TEXT PREPROCESSING
# ============================================================

def preprocess_text(text):

    text = str(text).lower()

    text = re.sub(
        r"http\S+|www\S+",
        "",
        text
    )

    text = re.sub(
        r"[^a-zA-Z\s]",
        " ",
        text
    )

    tokens = re.findall(
        r"[a-zA-Z]+",
        text
    )

    tokens = [
        word for word in tokens
        if word not in stop_words and len(word) > 1
    ]

    tokens = [
        stemmer.stem(word)
        for word in tokens
    ]

    return " ".join(tokens)


# ============================================================
# 7. PREDICTION FUNCTION
# ============================================================

def predict_news(news):

    cleaned_text = preprocess_text(news)

    if not cleaned_text.strip():
        return None, None

    vector = vectorizer.transform([cleaned_text])

    prediction = model.predict(vector)[0]

    if prediction == 0:
        return "Fake News", "Fake"

    elif prediction == 1:
        return "Real News", "Real"

    return "Unknown", "Unknown"


# ============================================================
# 8. COMMON HEADER
# ============================================================

def show_header(title, subtitle):

    st.markdown(f"""
    <div class="hero">
        <h1>{title}</h1>
        <p>{subtitle}</p>
    </div>
    """, unsafe_allow_html=True)


# ============================================================
# 9. SIDEBAR NAVIGATION
# IMPORTANT: FIXED NAVIGATION ORDER
# ============================================================

st.sidebar.markdown("""
<div style="padding:10px 0 20px 0;">

<h2 style="color:#3B82F6; margin-bottom:0;">
📰 NewsGuard AI
</h2>

<p style="font-size:12px;">
INTELLIGENT NEWS ANALYSIS
</p>

</div>
""", unsafe_allow_html=True)

st.sidebar.markdown("---")

# Update the radio widget state BEFORE creating the widget.
if st.session_state.navigate_to_detection:

    st.session_state.navigation = "News Detection"

    st.session_state.navigate_to_detection = False


page = st.sidebar.radio(
    "MAIN MENU",
    [
        "Dashboard",
        "News Detection",
        "Prediction History",
        "About Project"
    ],
    key="navigation"
)

st.sidebar.markdown("---")

st.sidebar.markdown("### 🤖 Model Information")

st.sidebar.success("ML Model Loaded")

st.sidebar.caption(
    f"Algorithm: {type(model).__name__}"
)

st.sidebar.caption("Feature Extraction: TF-IDF")

st.sidebar.caption("Classification: Binary")

st.sidebar.markdown("---")

st.sidebar.caption(
    "NewsGuard AI | NLP & Machine Learning"
)


# ============================================================
# 10. DASHBOARD PAGE
# ============================================================

if page == "Dashboard":

    show_header(
        "Welcome to NewsGuard AI 📰",
        "Intelligent Fake News Detection powered by "
        "Natural Language Processing and Machine Learning."
    )

    total = len(st.session_state.history)

    fake_count = sum(
        1 for item in st.session_state.history
        if item["Prediction"] == "Fake"
    )

    real_count = sum(
        1 for item in st.session_state.history
        if item["Prediction"] == "Real"
    )

    st.markdown(
        '<div class="section-heading">Overview</div>',
        unsafe_allow_html=True
    )

    c1, c2, c3, c4 = st.columns(4)

    with c1:

        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-icon">📊</div>
            <div class="metric-label">Total Analyses</div>
            <div class="metric-value">{total}</div>
        </div>
        """, unsafe_allow_html=True)

    with c2:

        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-icon">🔴</div>
            <div class="metric-label">Fake Predictions</div>
            <div class="metric-value">{fake_count}</div>
        </div>
        """, unsafe_allow_html=True)

    with c3:

        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-icon">🟢</div>
            <div class="metric-label">Real Predictions</div>
            <div class="metric-value">{real_count}</div>
        </div>
        """, unsafe_allow_html=True)

    with c4:

        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-icon">⚙️</div>
            <div class="metric-label">ML Algorithm</div>
            <div class="metric-value" style="font-size:20px;">
                {type(model).__name__}
            </div>
        </div>
        """, unsafe_allow_html=True)

    # Analytics charts

    st.markdown(
        '<div class="section-heading">Analytics Overview</div>',
        unsafe_allow_html=True
    )

    if total > 0:

        chart1, chart2 = st.columns(2)

        with chart1:

            counts = pd.DataFrame({
                "Category": ["Fake News", "Real News"],
                "Count": [fake_count, real_count]
            })

            fig = px.pie(
                counts,
                names="Category",
                values="Count",
                hole=0.65,
                title="Prediction Distribution",
                color="Category",
                color_discrete_map={
                    "Fake News": "#EF4444",
                    "Real News": "#22C55E"
                }
            )

            fig.update_layout(
                template=(
                    "plotly_dark"
                    if theme == "Dark"
                    else "plotly_white"
                ),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color=TEXT
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        with chart2:

            history_df = pd.DataFrame(
                st.session_state.history
            )

            history_df["Prediction Number"] = range(
                1, len(history_df) + 1
            )

            fig2 = px.bar(
                history_df,
                x="Prediction Number",
                color="Prediction",
                title="Prediction Activity",
                color_discrete_map={
                    "Fake": "#EF4444",
                    "Real": "#22C55E"
                },
                hover_data=[
                    "News Preview",
                    "Date"
                ]
            )

            fig2.update_layout(
                template=(
                    "plotly_dark"
                    if theme == "Dark"
                    else "plotly_white"
                ),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color=TEXT
            )

            st.plotly_chart(
                fig2,
                use_container_width=True
            )

    else:

        st.info(
            "No prediction data available yet. "
            "Visit News Detection to analyze your first article."
        )

    # Workflow

    st.markdown(
        '<div class="section-heading">How It Works</div>',
        unsafe_allow_html=True
    )

    columns = st.columns(4)

    workflow = [
        ("01", "Input News", "Enter a news article."),
        ("02", "Preprocessing", "Clean and tokenize text."),
        ("03", "TF-IDF", "Extract text features."),
        ("04", "Prediction", "Classify the article.")
    ]

    for column, item in zip(columns, workflow):

        with column:

            st.markdown(f"""
            <div class="metric-card">
                <h2 style="color:#3B82F6;">{item[0]}</h2>
                <h4>{item[1]}</h4>
                <p>{item[2]}</p>
            </div>
            """, unsafe_allow_html=True)

    # QUICK ACCESS - FIXED

    st.markdown(
        '<div class="section-heading">Quick Access</div>',
        unsafe_allow_html=True
    )

    if st.button(
        "🚀 Start News Detection",
        key="quick_access_button",
        use_container_width=True
    ):

        # Do not directly change the radio key here.
        # Update a separate variable and rerun.
        st.session_state.navigate_to_detection = True

        st.rerun()


# ============================================================
# 11. NEWS DETECTION PAGE
# ============================================================

elif page == "News Detection":

    show_header(
        "AI News Detection",
        "Analyze news content using your trained Machine Learning model."
    )

    st.markdown(
        '<div class="section-heading">Enter News Article</div>',
        unsafe_allow_html=True
    )

    with st.form("news_detection_form"):

        news_input = st.text_area(
            "Paste your news content below",
            height=250,
            placeholder=(
                "Enter the news headline and article content here..."
            )
        )

        word_count = len(news_input.split())

        st.caption(
            f"Current word count: {word_count}"
        )

        submitted = st.form_submit_button(
            "🔍 Analyze News",
            use_container_width=True
        )

    if submitted:

        if not news_input.strip():

            st.warning(
                "Please enter a news article first."
            )

        elif len(news_input.split()) < 5:

            st.warning(
                "Please enter more content for analysis."
            )

        else:

            try:

                with st.spinner(
                    "Analyzing article with your ML model..."
                ):

                    result, label = predict_news(news_input)

                if result is None:

                    st.error(
                        "The article does not contain enough "
                        "usable text after preprocessing."
                    )

                else:

                    history_item = {
                        "Date": datetime.now().strftime(
                            "%d-%m-%Y %H:%M:%S"
                        ),
                        "Prediction": label,
                        "Result": result,
                        "Word Count": len(news_input.split()),
                        "News Preview": news_input[:120].replace(
                            "\n", " "
                        )
                    }

                    st.session_state.history.append(
                        history_item
                    )

                    st.markdown("---")

                    st.markdown(
                        '<div class="section-heading">'
                        'Analysis Result</div>',
                        unsafe_allow_html=True
                    )

                    if label == "Fake":

                        st.markdown("""
                        <div class="fake-result">
                            🔴 FAKE NEWS
                        </div>
                        """, unsafe_allow_html=True)

                        st.error(
                            "The model classified this article as Fake News."
                        )

                    elif label == "Real":

                        st.markdown("""
                        <div class="real-result">
                            🟢 REAL NEWS
                        </div>
                        """, unsafe_allow_html=True)

                        st.success(
                            "The model classified this article as Real News."
                        )

                    else:

                        st.warning(
                            "The model returned an unknown class."
                        )

                    col1, col2 = st.columns(2)

                    with col1:

                        st.metric(
                            "Article Word Count",
                            len(news_input.split())
                        )

                    with col2:

                        st.metric(
                            "Prediction",
                            label
                        )

                    with st.expander(
                        "View Preprocessed Text"
                    ):

                        st.write(
                            preprocess_text(news_input)
                        )

                    st.info(
                        "This prediction is based on patterns learned "
                        "from the training dataset. It is not an "
                        "independent fact-check or guarantee of truth. "
                        "Verify important news with reliable sources."
                    )

            except Exception as e:

                st.error(
                    f"Prediction error: {e}"
                )


# ============================================================
# 12. PREDICTION HISTORY PAGE
# ============================================================

elif page == "Prediction History":

    show_header(
        "Prediction History 📊",
        "Review and manage previously analyzed news articles."
    )

    if len(st.session_state.history) == 0:

        st.info(
            "No prediction history available. "
            "Analyze an article to see your history here."
        )

    else:

        history_df = pd.DataFrame(
            st.session_state.history
        )

        st.markdown(
            '<div class="section-heading">Search & Filter</div>',
            unsafe_allow_html=True
        )

        col1, col2 = st.columns(2)

        with col1:

            search = st.text_input(
                "Search article",
                placeholder="Search news content..."
            )

        with col2:

            filter_type = st.selectbox(
                "Filter prediction",
                ["All", "Fake", "Real"]
            )

        filtered_df = history_df.copy()

        if search:

            filtered_df = filtered_df[
                filtered_df["News Preview"].str.contains(
                    search,
                    case=False,
                    na=False
                )
            ]

        if filter_type != "All":

            filtered_df = filtered_df[
                filtered_df["Prediction"] == filter_type
            ]

        st.write(
            f"Showing {len(filtered_df)} of "
            f"{len(history_df)} predictions"
        )

        st.dataframe(
            filtered_df,
            use_container_width=True,
            hide_index=True
        )

        # Download CSV

        csv_data = filtered_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="⬇️ Download History as CSV",
            data=csv_data,
            file_name="news_prediction_history.csv",
            mime="text/csv",
            use_container_width=True
        )

        st.markdown("---")

        # Clear history

        if st.button(
            "🗑️ Clear Prediction History",
            key="clear_history"
        ):

            st.session_state.history = []

            st.success(
                "Prediction history cleared."
            )

            st.rerun()


# ============================================================
# 13. ABOUT PROJECT PAGE
# ============================================================

elif page == "About Project":

    show_header(
        "About NewsGuard AI",
        "Understanding our Fake News Detection system."
    )

    st.markdown(
        '<div class="section-heading">Project Overview</div>',
        unsafe_allow_html=True
    )

    st.write("""
    NewsGuard AI is a Machine Learning-based Fake News Detection
    application developed using Natural Language Processing.

    The system analyzes the textual content of a news article
    and predicts whether it belongs to the Fake or Real category
    based on patterns learned from its training dataset.
    """)

    st.markdown(
        '<div class="section-heading">Technologies Used</div>',
        unsafe_allow_html=True
    )

    tech1, tech2, tech3 = st.columns(3)

    with tech1:

        st.markdown("""
        <div class="metric-card">
            <h3>🐍 Python</h3>
            <p>Programming Language</p>
        </div>
        """, unsafe_allow_html=True)

    with tech2:

        st.markdown("""
        <div class="metric-card">
            <h3>🧠 Scikit-learn</h3>
            <p>Machine Learning</p>
        </div>
        """, unsafe_allow_html=True)

    with tech3:

        st.markdown("""
        <div class="metric-card">
            <h3>📝 NLTK</h3>
            <p>Natural Language Processing</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-heading">Project Workflow</div>',
        unsafe_allow_html=True
    )

    with st.expander("1. Data Collection"):

        st.write(
            "The Fake and Real News dataset is used "
            "to train the classification model."
        )

    with st.expander("2. Text Preprocessing"):

        st.write(
            "Text is converted to lowercase, URLs and special "
            "characters are removed, stopwords are filtered "
            "and stemming is applied."
        )

    with st.expander("3. Feature Extraction"):

        st.write(
            "TF-IDF converts processed text into numerical "
            "features for Machine Learning."
        )

    with st.expander("4. Machine Learning Prediction"):

        st.write(
            "The trained classification model predicts "
            "whether the submitted news article is Fake or Real."
        )

    st.markdown(
        '<div class="section-heading">Important Disclaimer</div>',
        unsafe_allow_html=True
    )

    st.warning(
        "This is an educational Machine Learning project. "
        "Its predictions may be incorrect. A Real News prediction "
        "does not independently verify an article, and a Fake News "
        "prediction does not prove that it is false."
    )


# ============================================================
# 14. FOOTER
# ============================================================

st.markdown("""
<div class="footer">
    <p>
        © 2027 NewsGuard AI |
        Fake News Detection using NLP & Machine Learning
    </p>
    <p>
        Built with Python and Streamlit
    </p>
</div>
""", unsafe_allow_html=True)
