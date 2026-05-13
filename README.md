# 💬 Sentiment Analysis — IMDB Reviews

A sentiment analysis project that classifies IMDB movie reviews as **Positive**, **Negative**, or **Neutral** using TextBlob and machine learning techniques.

**Author:** Harsh Pandey  
**Project:** CodeAlpha Internship — Task 4  
**Dataset:** IMDB 50K Movie Reviews (Kaggle)

---

## 📋 Overview

This project analyzes IMDB movie reviews to determine sentiment polarity. It includes:
- **sentiment_analysis.py** — Core analysis script with data processing and model evaluation
- **sentiment_dashboard.py** — Interactive Streamlit dashboard for visualization and real-time testing

---

## 🎯 Features

✅ **Text Preprocessing** — Removes HTML tags and cleans text  
✅ **Sentiment Classification** — Classifies reviews into 3 categories using TextBlob  
✅ **Polarity & Subjectivity Analysis** — Extracts sentiment metrics  
✅ **Interactive Dashboard** — Real-time sentiment prediction and visualization  
✅ **Performance Metrics** — Confusion matrix and classification reports  

---

## 📦 Requirements

```
pandas
matplotlib
seaborn
textblob
scikit-learn
streamlit
```

Install dependencies:
```bash
pip install pandas matplotlib seaborn textblob scikit-learn streamlit
```

---

## 🚀 Usage

### 1. Run Analysis Script
```bash
python sentiment_analysis.py
```
Generates sentiment predictions, visualizations, and evaluation metrics.

### 2. Run Interactive Dashboard
```bash
streamlit run sentiment_dashboard.py
```
Opens a web interface to explore predictions and test custom reviews.

---

## 📊 Dataset

- **Source:** IMDB 50K Movie Reviews (Kaggle)
- **Size:** 50,000 reviews (2,000 used in analysis for performance)
- **Format:** CSV with review text and sentiment labels
- **Note:** CSV file excluded from git via `.gitignore`

---

## 🏗️ Project Structure

```
Sentiment Analysis/
├── sentiment_analysis.py      # Main analysis script
├── sentiment_dashboard.py     # Streamlit dashboard
├── IMDB Dataset.csv          # Dataset (excluded from git)
├── sentiment_results.png     # Generated visualization
├── .gitignore               # Excludes CSV files
└── README.md               # This file
```

---

## 📈 Results

The model classifies reviews with:
- **Polarity Score:** -1.0 (negative) to +1.0 (positive)
- **Subjectivity Score:** 0.0 (objective) to 1.0 (subjective)
- **Classification Threshold:** ±0.1 polarity for neutral boundary

---

## 🛠️ Technologies Used

- **TextBlob** — Sentiment analysis library
- **Scikit-learn** — Metrics and classification reports
- **Pandas** — Data manipulation
- **Matplotlib & Seaborn** — Data visualization
- **Streamlit** — Interactive web dashboard

---

## 📝 License

Open source project for educational purposes.

---

**Questions or improvements?** Feel free to open an issue or contribute!
