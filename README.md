# Emotion AI — Live NLP Emotion Detection

A Streamlit web application that predicts the emotion expressed in an English sentence. It uses the supplied `train.txt` dataset and a machine-learning pipeline built with **TF-IDF** and **Logistic Regression**.

The interface includes live text prediction, confidence scores for all emotion classes, an emotion guide, dataset distribution charts, and a **MONIR** signature in the top-right corner.

## Emotion classes

- 😊 Joy
- 😢 Sadness
- 😠 Anger
- 😨 Fear
- ❤️ Love
- 😲 Surprise

## Project files

```text
emotion-ai/
├── app.py
├── requirements.txt
├── README.md
└── train.txt
```

Keep `train.txt` in the same repository folder as `app.py`. The dataset is read as a semicolon-separated file with two columns: sentence and emotion label.

## Run locally

### 1. Install Python

Use Python 3.10 or newer.

### 2. Open the project folder

```bash
cd emotion-ai
```

### 3. Create and activate a virtual environment (recommended)

**Windows:**

```bash
python -m venv .venv
.venv\Scripts\activate
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Start the app

```bash
streamlit run app.py
```

Streamlit will show a local URL, usually `http://localhost:8501`.

## Deploy on Streamlit Community Cloud

1. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) with your GitHub account.
2. Create a GitHub repository, for example `emotion-ai`.
3. Upload these four files to the **root** of the repository:
   - `app.py`
   - `requirements.txt`
   - `README.md`
   - `train.txt`
4. Push or commit the files to GitHub.
5. In Streamlit Community Cloud, select **Create app**.
6. Choose your repository and branch.
7. Set **Main file path** to `app.py`.
8. Click **Deploy** and wait for the app to install dependencies and train the model.

Your public Streamlit URL will look similar to:

```text
https://your-app-name.streamlit.app
```

## Model workflow

1. Read the semicolon-separated dataset (`train.txt`).
2. Split the data into 70% training and 30% testing using `random_state=42`.
3. Convert sentences into TF-IDF features with unigram and bigram features.
4. Train a Logistic Regression classifier.
5. Predict an emotion and display the model's class probabilities.

The app trains the model on startup and caches the trained model during the Streamlit session. It does not require a separate model file.

## Important notes

- **Do not rename** `train.txt` unless you also update `DATA_PATH` in `app.py`.
- Make sure the dataset is uploaded to GitHub; Streamlit Cloud cannot read a dataset that exists only on your computer.
- The first deployment may take a little time because the model is trained when the app starts.
- Prediction probabilities are model scores, not guaranteed measures of psychological truth. The app is an educational NLP demonstration, not a mental-health assessment tool.
- The dataset contains English text, so predictions may be less reliable for other languages.

## Tech stack

Python · Streamlit · Pandas · Scikit-learn · Plotly · TF-IDF · Logistic Regression

---

**Created by MONIR**
