import pandas as pd
import numpy as np
import networkx as nx
from sklearn.ensemble import IsolationForest
import nltk
import re

# -----------------------------
# SETUP
# -----------------------------
import nltk

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

try:
    nltk.data.find('sentiment/vader_lexicon')
except LookupError:
    nltk.download('vader_lexicon')
from nltk.corpus import stopwords
from nltk.sentiment import SentimentIntensityAnalyzer

sia = SentimentIntensityAnalyzer()
stop_words = set(stopwords.words('english'))

# -----------------------------
# 1. LOAD + PARSE ENRON DATA
# -----------------------------
def load_email_data(path):
    df = pd.read_csv(
        path,
        encoding='latin1',
        engine='python',
        on_bad_lines='skip'
    )

    # Keep only message column
    df = df[['message']].dropna()

    # Extract metadata from raw email
    df['from'] = df['message'].str.extract(r'From:\s*(.*)')
    df['to'] = df['message'].str.extract(r'To:\s*(.*)')
    df['date'] = df['message'].str.extract(r'Date:\s*(.*)')

    # Extract email body
    df['message'] = df['message'].str.split('\n\n', n=1).str[-1]

    # Fill missing values
    df['from'] = df['from'].fillna('unknown')
    df['to'] = df['to'].fillna('unknown')
    df['date'] = df['date'].fillna('unknown')

    return df


# -----------------------------
# 2. CLEAN TEXT (LIGHT)
# -----------------------------
def clean_text(text):
    text = text.lower()
    text = re.sub(r'\W', ' ', text)
    return text


# -----------------------------
# 3. FAST BATCH INTENT DETECTION
# -----------------------------
def detect_intent_batch(texts):
    labels = []
    scores = []

    for text in texts:
        score = sia.polarity_scores(text)
        compound = score['compound']

        if compound >= 0.05:
            labels.append("POSITIVE")
            scores.append(compound)
        elif compound <= -0.05:
            labels.append("NEGATIVE")
            scores.append(abs(compound))
        else:
            labels.append("NEUTRAL")
            scores.append(compound)

    return labels, scores


# -----------------------------
# 4. BUILD GRAPH
# -----------------------------
def build_graph(df):
    G = nx.Graph()

    for _, row in df.iterrows():
        sender = row['from']
        receiver = row['to']

        if G.has_edge(sender, receiver):
            G[sender][receiver]['weight'] += 1
        else:
            G.add_edge(sender, receiver, weight=1)

    return G


# -----------------------------
# 5. ANOMALY DETECTION
# -----------------------------
def detect_anomalies(df):
    df['msg_length'] = df['message'].apply(len)

    model = IsolationForest(contamination=0.05, random_state=42)
    df['anomaly'] = model.fit_predict(df[['msg_length']])

    return df


# -----------------------------
# 6. RISK SCORING
# -----------------------------
def compute_risk(df):
    risk_scores = []

    for _, row in df.iterrows():
        intent_score = row['intent_score']
        anomaly_score = 1 if row['anomaly'] == -1 else 0

        risk = (intent_score * 0.6) + (anomaly_score * 0.4)
        risk_scores.append(risk)

    df['risk_score'] = risk_scores
    return df


# -----------------------------
# 7. MAIN PIPELINE
# -----------------------------
def run_pipeline(path):
    print("📥 Loading data...")
    df = load_email_data(path)

    # 🔥 SPEED CONTROL
    df = df.head(2000)

    print("🧹 Cleaning text...")
    df['cleaned'] = df['message'].astype(str).apply(clean_text)

    print("🧠 Detecting intent (FAST)...")
    labels, scores = detect_intent_batch(df['cleaned'])

    df['intent_label'] = labels
    df['intent_score'] = scores

    print("🕸️ Building graph...")
    G = build_graph(df)

    print("🚨 Detecting anomalies...")
    df = detect_anomalies(df)

    print("📊 Calculating risk scores...")
    df = compute_risk(df)

    print("\n🔥 Top Suspicious Messages:\n")
    print(df.sort_values(by='risk_score', ascending=False)[
        ['from', 'to', 'message', 'risk_score']
    ].head(10))

    # Save output
    df.to_csv("processed_data.csv", index=False)

    print("\n✅ DONE — Data saved as processed_data.csv")

    return df, G


# -----------------------------
# RUN
# -----------------------------
if __name__ == "__main__":
    df, G = run_pipeline("emails.csv")