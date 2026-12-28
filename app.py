from pathlib import Path
import re
import html

import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

# -------------------------------------------------------------------
# Page setup
# -------------------------------------------------------------------
st.set_page_config(
    page_title="Emotion AI | MONIR",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA_PATH = Path(__file__).parent / "train.txt"
EMOTION_STYLE = {
    "joy":      {"emoji": "😊", "color": "#F4B942", "description": "Happiness, excitement and positive energy"},
    "sadness":  {"emoji": "😢", "color": "#4C8DDA", "description": "Sadness, disappointment or low mood"},
    "anger":    {"emoji": "😠", "color": "#F06464", "description": "Frustration, irritation or anger"},
    "fear":     {"emoji": "😨", "color": "#9B7AE8", "description": "Worry, nervousness or fear"},
    "love":     {"emoji": "❤️", "color": "#E879B9", "description": "Affection, care and attachment"},
    "surprise": {"emoji": "😲", "color": "#29B6A6", "description": "Unexpected or astonishing feelings"},
}

# -------------------------------------------------------------------
# Styling
# -------------------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp {
    background:
      radial-gradient(circle at 8% 5%, rgba(95, 76, 210, .20), transparent 28%),
      radial-gradient(circle at 92% 15%, rgba(29, 190, 174, .13), transparent 25%),
      linear-gradient(135deg, #0b1020 0%, #10182b 55%, #111827 100%);
    color: #F5F7FF;
}
.block-container { padding-top: 1.35rem; padding-bottom: 3rem; max-width: 1280px; }
header[data-testid="stHeader"] { background: transparent; }
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #151d34 0%, #111827 100%);
    border-right: 1px solid rgba(255,255,255,.08);
}
section[data-testid="stSidebar"] * { color: #E8ECF8; }
.hero {
    padding: 30px 34px; border-radius: 24px; margin-bottom: 22px;
    background: linear-gradient(115deg, rgba(99,82,220,.95), rgba(37,153,173,.88));
    box-shadow: 0 18px 55px rgba(0,0,0,.24);
    border: 1px solid rgba(255,255,255,.18);
}
.hero h1 { font-family: 'Space Grotesk', sans-serif; font-size: clamp(2rem, 4vw, 3.15rem);
    line-height: 1.08; color: white; margin: 0 0 10px 0; }
.hero p { color: rgba(255,255,255,.88); font-size: 1.02rem; margin: 0; }
.owner-tag {
    position: fixed; top: 12px; right: 22px; z-index: 999999;
    background: linear-gradient(120deg,#ffb84d,#ff6b8a);
    color: #171827; padding: 7px 15px; border-radius: 999px;
    font-size: 12px; font-weight: 900; letter-spacing: 2px;
    box-shadow: 0 5px 22px rgba(0,0,0,.3); border: 1px solid rgba(255,255,255,.4);
}
.metric-card, .panel {
    background: rgba(255,255,255,.065); border: 1px solid rgba(255,255,255,.11);
    border-radius: 18px; padding: 18px 20px; backdrop-filter: blur(12px);
}
.metric-label { color: #AAB6D2; font-size: .82rem; font-weight: 600; }
.metric-value { color: #fff; font-family: 'Space Grotesk'; font-size: 1.8rem; font-weight: 700; margin-top: 4px; }
.muted { color: #AAB6D2; }
.result-card {
    border-radius: 22px; padding: 24px; margin: 12px 0;
    background: linear-gradient(135deg, rgba(255,255,255,.12), rgba(255,255,255,.045));
    border: 1px solid rgba(255,255,255,.15);
}
.result-emotion { font-size: 2.2rem; font-weight: 800; text-transform: capitalize; }
.small-note { color: #AAB6D2; font-size: .85rem; }
div.stButton > button {
    border: 0; border-radius: 12px; font-weight: 700; color: white;
    background: linear-gradient(100deg,#7467f0,#2aa9b5); padding: .65rem 1.1rem;
}
div.stButton > button:hover { border: 0; color: white; filter: brightness(1.12); }
.stTextArea textarea {
    background: rgba(255,255,255,.08); color: white; border: 1px solid rgba(255,255,255,.18);
    border-radius: 14px;
}
.stTextArea label, .stMarkdown, h1, h2, h3, p, label { color: #F5F7FF; }
hr { border-color: rgba(255,255,255,.12); }
footer { visibility: hidden; }
</style>
<div class="owner-tag">✦ MONIR</div>
""", unsafe_allow_html=True)


# -------------------------------------------------------------------
# Data and model
# -------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_dataset(path_string: str, modified_time: float):
    data = pd.read_csv(path_string, sep=";", header=None, names=["text", "emotion"])
    data = data.dropna(subset=["text", "emotion"]).copy()
    data["text"] = data["text"].astype(str)
    data["emotion"] = data["emotion"].astype(str).str.strip().str.lower()
    data = data[data["text"].str.strip().ne("")]
    return data


@st.cache_resource(show_spinner="Training the emotion detection model…")
def train_model(path_string: str, modified_time: float):
    data = load_dataset(path_string, modified_time)
    x_train, x_test, y_train, y_test = train_test_split(
        data["text"], data["emotion"], test_size=0.30, random_state=42
    )
    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            stop_words="english",
            ngram_range=(1, 2),
            token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b",
            sublinear_tf=True,
        )),
        ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
    ])
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    score = accuracy_score(y_test, predictions)
    return model, data, score


if not DATA_PATH.exists():
    st.error("Dataset file not found. Put **train.txt** in the same GitHub repository folder as **app.py**.")
    st.stop()

try:
    data = load_dataset(str(DATA_PATH), DATA_PATH.stat().st_mtime)
    model, data, test_accuracy = train_model(str(DATA_PATH), DATA_PATH.stat().st_mtime)
except Exception as exc:
    st.error(f"Could not load the dataset or train the model: {exc}")
    st.stop()

# -------------------------------------------------------------------
# Header and overview
# -------------------------------------------------------------------
st.markdown("""
<div class="hero">
  <div style="font-size:.78rem;font-weight:800;letter-spacing:2.4px;opacity:.85;margin-bottom:10px">
    NATURAL LANGUAGE PROCESSING · MACHINE LEARNING
  </div>
  <h1>Emotion AI</h1>
  <p>Understand the emotion behind a sentence with an NLP-powered text classification model.</p>
</div>
""", unsafe_allow_html=True)

total_rows = len(data)
emotion_count = data["emotion"].nunique()
col1, col2, col3, col4 = st.columns(4)
for col, label, value in [
    (col1, "TRAINING SAMPLES", f"{total_rows:,}"),
    (col2, "EMOTION CLASSES", str(emotion_count)),
    (col3, "TEST ACCURACY", f"{test_accuracy:.1%}"),
    (col4, "MODEL", "TF-IDF + LR"),
]:
    with col:
        st.markdown(f'<div class="metric-card"><div class="metric-label">{label}</div><div class="metric-value">{value}</div></div>', unsafe_allow_html=True)

st.write("")

# -------------------------------------------------------------------
# Main prediction interface
# -------------------------------------------------------------------
left, right = st.columns([1.15, .85], gap="large")
with left:
    st.markdown("## 💬 Live emotion detector")
    st.markdown('<p class="muted">Enter a sentence below and let the model predict its most likely emotion.</p>', unsafe_allow_html=True)
    examples = {
        "Choose an example…": "",
        "Joy": "I am so excited because I finally achieved my dream!",
        "Sadness": "I feel lonely and I miss the people I love.",
        "Anger": "I am really frustrated with how things turned out.",
        "Fear": "I am worried about what might happen tomorrow.",
        "Love": "I feel grateful to have such caring people in my life.",
        "Surprise": "I cannot believe that happened, what an unexpected moment!",
    }
    selected_example = st.selectbox("Try a sample sentence", list(examples.keys()))
    if selected_example != "Choose an example…" and st.session_state.get("last_example_choice") != selected_example:
        st.session_state["emotion_text"] = examples[selected_example]
    st.session_state["last_example_choice"] = selected_example

    sentence = st.text_area(
        "Your text",
        key="emotion_text",
        height=145,
        placeholder="Example: I feel wonderful today because everything is going well…",
    )
    predict_clicked = st.button("✨  Detect emotion", use_container_width=True)

    if predict_clicked:
        if not sentence.strip():
            st.warning("Please enter a sentence before running the prediction.")
        else:
            probabilities = model.predict_proba([sentence])[0]
            classes = model.named_steps["classifier"].classes_
            ranking = sorted(zip(classes, probabilities), key=lambda item: item[1], reverse=True)
            st.session_state["prediction"] = {
                "label": ranking[0][0],
                "confidence": float(ranking[0][1]),
                "ranking": [(str(k), float(v)) for k, v in ranking],
                "sentence": sentence.strip(),
            }

    prediction = st.session_state.get("prediction")
    if prediction:
        label = prediction["label"]
        style = EMOTION_STYLE.get(label, {"emoji": "💡", "color": "#8B9BB4", "description": "Predicted emotion"})
        st.markdown(
            f'<div class="result-card" style="border-left:5px solid {style["color"]}">'
            f'<div class="small-note">PREDICTED EMOTION</div>'
            f'<div class="result-emotion">{style["emoji"]} {html.escape(label)}</div>'
            f'<div class="muted">{style["description"]}</div>'
            f'<div style="font-size:1.5rem;font-weight:800;margin-top:14px">{prediction["confidence"]:.1%} '
            f'<span class="small-note">model confidence</span></div></div>',
            unsafe_allow_html=True,
        )
        prob_df = pd.DataFrame(prediction["ranking"], columns=["Emotion", "Probability"])
        fig = px.bar(
            prob_df, x="Probability", y="Emotion", orientation="h",
            color="Emotion", color_discrete_map={k: v["color"] for k, v in EMOTION_STYLE.items()},
            text=prob_df["Probability"].map(lambda x: f"{x:.1%}"),
        )
        fig.update_layout(
            template="plotly_dark", height=300, showlegend=False,
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=8, r=10, t=15, b=10),
            xaxis=dict(range=[0, 1], tickformat=".0%", title="Model probability"),
            yaxis_title="",
        )
        fig.update_traces(textposition="outside", cliponaxis=False)
        st.plotly_chart(fig, use_container_width=True)

with right:
    st.markdown("## 🎨 Emotion guide")
    for emotion, style in EMOTION_STYLE.items():
        st.markdown(
            f'<div class="panel" style="padding:12px 15px;margin-bottom:9px;border-left:4px solid {style["color"]}">'
            f'<span style="font-size:1.25rem">{style["emoji"]}</span> '
            f'<b style="text-transform:capitalize">{emotion}</b><br>'
            f'<span class="small-note">{style["description"]}</span></div>',
            unsafe_allow_html=True,
        )

# -------------------------------------------------------------------
# Dataset insights
# -------------------------------------------------------------------
st.markdown("---")
st.markdown("## 📊 Dataset insights")
st.markdown('<p class="muted">Overview of the emotion labels available in the supplied training dataset.</p>', unsafe_allow_html=True)
counts = data["emotion"].value_counts().rename_axis("Emotion").reset_index(name="Samples")
counts["Color"] = counts["Emotion"].map(lambda x: EMOTION_STYLE.get(x, {}).get("color", "#8B9BB4"))
chart_col, info_col = st.columns([1.15, .85], gap="large")
with chart_col:
    fig = px.bar(
        counts.sort_values("Samples", ascending=True), x="Samples", y="Emotion",
        orientation="h", color="Emotion",
        color_discrete_map={k: v["color"] for k, v in EMOTION_STYLE.items()},
        text="Samples",
    )
    fig.update_layout(
        template="plotly_dark", height=360, showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=8, r=10, t=15, b=10), xaxis_title="Number of samples", yaxis_title="",
    )
    st.plotly_chart(fig, use_container_width=True)
with info_col:
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.markdown("### 🧠 How it works")
    st.markdown("""
1. **Text input** – provide a sentence.
2. **TF-IDF** – convert text into numerical features using unigrams and bigrams.
3. **Logistic Regression** – classify the sentence into one of six emotion categories.
4. **Prediction** – show the predicted emotion and probability scores.
    """)
    st.markdown("</div>", unsafe_allow_html=True)
    st.caption("The model is trained from train.txt when the app starts. The displayed test accuracy is measured on a held-out 30% split.")

st.markdown("---")
st.markdown(
    '<div style="text-align:center;color:#91A0BD;padding:8px 0 2px">'
    'Built with Streamlit · NLP Emotion Classification · <b style="color:#F6B84A">MONIR</b>'
    '</div>',
    unsafe_allow_html=True,
)
