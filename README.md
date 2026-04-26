#  Insider Trading Detection Dashboard

An AI-powered dashboard that analyzes email communications to detect potential insider trading risks using NLP, anomaly detection, and network analysis.

---

##  Features

* 📥 Email parsing (Enron dataset format)
* 🧠 Sentiment-based intent detection (NLTK VADER)
* 🕸️ Communication graph (NetworkX)
* 🚨 Anomaly detection (Isolation Forest)
* 📊 Risk scoring system
* 📈 Interactive dashboard (Streamlit)

---

##  Tech Stack

* Python
* Pandas, NumPy
* Scikit-learn
* NLTK
* NetworkX
* Streamlit
s
---

## How to Run

### 1. Clone the repo

```bash
git clone https://github.com/your-username/insider-trading-dashboard.git
cd insider-trading-dashboard
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run data pipeline

```bash
python insider.py
```

### 4. Launch dashboard

```bash
streamlit run app.py
```

---

##  Output

* `processed_data.csv` generated after pipeline
* Dashboard shows:

  * Top risky messages
  * Risk distribution
  * Intent classification
  * High-risk filtering

---

##  Dataset

Use Enron email dataset or any structured email CSV with a `message` column.

---

##  Future Improvements

* Real-time email ingestion
* Named entity recognition (NER)
* Graph visualization UI
* Deep learning-based classification

---

##  Author

Ayush Pai
