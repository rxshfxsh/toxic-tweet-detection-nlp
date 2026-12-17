
# Toxic Tweet Detection using Natural Language Processing

A comparative Natural Language Processing (NLP) project for classifying tweets as **toxic or non-toxic** using machine learning and deep learning techniques.

This project compares a statistical **TF-IDF + Logistic Regression** baseline against an embedding-based **Word2Vec + Bidirectional LSTM (BiLSTM)** model.

---

## 📌 Project Overview

- **Task:** Binary text classification (0 = non-toxic, 1 = toxic)
- **Dataset:** 31,962 labelled tweets from the [Twitter Toxic Tweets dataset on Kaggle](https://www.kaggle.com/datasets/umitka/twitter-toxic-tweets), credited in the original coursework to Mitra (2021)
- **Programming Language:** Python
- **Libraries:** pandas, NumPy, scikit-learn, gensim, TensorFlow/Keras, matplotlib
- **Development Environment:** Jupyter Notebook
- **Evaluation:** Stratified 80/10/10 train/validation/test split; accuracy, precision, recall, F1-score, and confusion matrices

---

## 🛠️ Technologies Used

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Processing | pandas, NumPy |
| Machine Learning | scikit-learn, Logistic Regression |
| Natural Language Processing | TF-IDF, Word2Vec |
| Deep Learning | TensorFlow, Keras, Bidirectional LSTM |
| Data Visualisation | matplotlib |
| Development | Jupyter Notebook |

---

## 📊 Model Performance

The following results were obtained from the test-set outputs saved in the original notebook.

| Metric | TF-IDF + Logistic Regression | Word2Vec + BiLSTM |
|---|---:|---:|
| Accuracy | 93.71% | **94.31%** |
| Precision (toxic class) | 53.56% | **65.67%** |
| Recall (toxic class) | **77.23%** | 39.29% |
| F1-score (toxic class) | **63.25%** | 49.16% |

### 🔍 Key Findings

- The BiLSTM model achieved slightly higher overall classification accuracy.
- Logistic Regression achieved significantly better recall for toxic tweets.
- Logistic Regression also achieved a higher F1-score for the toxic class.
- Accuracy alone is insufficient for evaluating performance on an imbalanced dataset.
- The results demonstrate the importance of selecting evaluation metrics based on the classification objective.

**Conclusion:** TF-IDF + Logistic Regression provided stronger recall and F1-score for detecting toxic tweets, despite the BiLSTM model achieving higher overall accuracy and precision.

---


## 📁 Repository Structure

```text
toxic-tweet-detection-nlp/
├── README.md
├── midterms-twitter.ipynb
├── twitter_toxic_tweets.csv
├── requirements.txt
└── .gitignore
```

- `midterms-twitter.ipynb` — Jupyter Notebook containing the NLP implementation, model training, evaluation, and results.
- `twitter_toxic_tweets.csv` — Dataset used for toxic tweet classification.
- `requirements.txt` — Python dependencies required to run the project.
- `.gitignore` — Specifies files Git should ignore.

---

## 🚀 Getting Started

### 1. Clone the Repository

~~~bash
git clone https://github.com/rxshfxsh/toxic-tweet-detection-nlp.git
cd toxic-tweet-detection-nlp
~~~

### 2. Install Dependencies

Make sure Python is installed, then run:

~~~bash
python -m pip install -r requirements.txt
~~~

### 3. Download the Dataset

Download the dataset from:

[Twitter Toxic Tweets Dataset — Kaggle](https://www.kaggle.com/datasets/umitka/twitter-toxic-tweets)

Save it to:

~~~text
data/twitter_toxic_tweets.csv
~~~

### 4. Run the Notebook

Open `toxic_tweet_detection.ipynb` using Jupyter Notebook or VS Code and execute the cells sequentially.

**Note:** The original notebook includes a `%pip install gensim tensorflow` command. You can skip this step if the required dependencies are already installed. The original notebook used Python 3.10; package compatibility may differ across environments.

---

## 🧠 Methodology

### 1. Data Preprocessing

- Convert tweet text to lowercase.
- Remove URLs and user mentions.
- Retain words appearing in hashtags.
- Normalise punctuation and whitespace.

### 2. Data Splitting

Split the dataset into stratified training, validation, and testing subsets using an 80/10/10 ratio.

### 3. TF-IDF + Logistic Regression

- Transform preprocessed tweets into numerical TF-IDF features.
- Train a class-weighted Logistic Regression classifier.
- Evaluate predictions using classification metrics and confusion matrices.

### 4. Word2Vec + Bidirectional LSTM

- Train Word2Vec embeddings using the training data.
- Tokenise tweets and pad sequences.
- Build and train a Bidirectional LSTM neural network.
- Evaluate predictions against the held-out test set.

### 5. Model Evaluation

Compare the models using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrices

---

## ⚠️ Limitations

- The dataset is imbalanced, meaning overall accuracy may conceal poor performance on the minority toxic class.
- Text preprocessing removes some information that may be useful for classification.
- Model performance may differ when evaluated on more recent tweets or data from other platforms.
- Automated classification can produce false positives and false negatives.

These models are intended for educational evaluation and should not be used as fully autonomous content moderation systems.

---

## 🔮 Future Improvements

- Experiment with classification threshold optimisation.
- Explore alternative techniques for handling imbalanced datasets.
- Compare results against transformer-based NLP models.
- Evaluate performance on newer and out-of-domain datasets.
- Investigate model explainability and error analysis.

---

## 📚 Dataset Attribution

**Dataset:** [Twitter Toxic Tweets — Kaggle](https://www.kaggle.com/datasets/umitka/twitter-toxic-tweets)

The original coursework contains the dataset citation and other scholarly references.

This repository does not redistribute the original raw tweets. Please review the dataset's usage and redistribution terms before downloading or sharing it.

---

## 📝 Project Note

This project was developed as part of university coursework and is presented as a learning and portfolio project.

The performance metrics are taken from saved notebook outputs from previous experiments and are not represented as newly reproduced benchmarks.
