# 📩 SMS/Email Spam Classification Project

A complete End-to-End NLP project to classify messages as Spam or Ham using Machine Learning.

## 🚀 Features

- **Auto-Detection**: Automatically finds the dataset in the folder.
- **Text Processing**: Cleaning, Lemmatization, Stopword removal.
- **TF-IDF Vectorization**: Converts text to numerical features.
- **Model Comparison**: Trains Naive Bayes, Logistic Regression, and SVM.
- **GridSearchCV**: Optimizes hyperparameters for the best performance.
- **Visualizations**: WordClouds, Confusion Matrix, ROC Curve, Label Distribution.
- **Web App**: Interactive Streamlit interface for real-time predictions.

## 📦 Installation

1. **Clone/Download** the repository.
2. **Install Dependencies**:

   ```bash
   pip install -r requirements.txt
   ```

## 🛠️ Usage

### 1. Training the Model

Run the training script to process data, train models, and save the best one.

```bash
python train.py
```

*Output*: Generates `spam_model.pkl`, `tfidf.pkl`, and performance graphs (png files).

### 2. Running the Web App

Start the Streamlit application:

```bash
streamlit run app.py
```

## 📊 Sample Inputs

**Spam Example:**
> "URGENT! You have won a 1 week FREE membership in our £100,000 Prize Jackpot! Txt the word: CLAIM to No: 81010"

**Ham Example:**
> "Hey, are we still meeting for lunch today? Let me know."

## 📂 Project Structure

- `train.py`: Main pipeline for training and evaluation.
- `app.py`: Streamlit web application.
- `requirements.txt`: Python dependencies.
- `*.png`: Generated plots.
- `*.pkl`: Saved models.

## 📈 Performance

The script automatically selects the best model based on F1-Score from:

- Multinomial Naive Bayes
- Logistic Regression
- Linear SVM
