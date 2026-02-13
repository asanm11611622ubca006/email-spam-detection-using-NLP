import os
import pandas as pd
import numpy as np
import re
import string
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import nltk
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_curve, auc, f1_score

# Download NLTK data
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')

def find_dataset():
    files = [f for f in os.listdir('.') if os.path.isfile(f)]
    # Priority: csv, then files without extension like SMSCollection
    for f in files:
        if f.lower().endswith('csv'):
            return f
    for f in files:
        if 'spam' in f.lower() or 'collection' in f.lower() or 'dataset' in f.lower():
            return f
    return None

def load_data(filepath):
    print(f"Loading dataset from: {filepath}")
    
    # Try different separators
    try:
        df = pd.read_csv(filepath, sep=',')
        if len(df.columns) < 2:
           raise ValueError("Not CSV")
    except:
        try:
            df = pd.read_csv(filepath, sep='\t')
        except:
            print("Error loading file. Check format.")
            return None

    # Handle column names
    cols = df.columns.tolist()
    
    # Normalize column names for logic
    lower_cols = [c.lower() for c in cols]
    
    rename_map = {}
    if 'v1' in lower_cols and 'v2' in lower_cols:
        rename_map = {cols[lower_cols.index('v1')]: 'label', cols[lower_cols.index('v2')]: 'message'}
    elif 'category' in lower_cols and 'message' in lower_cols:
        rename_map = {cols[lower_cols.index('category')]: 'label', cols[lower_cols.index('message')]: 'message'}
    elif 'label' in lower_cols and 'text' in lower_cols: # common variation
         rename_map = {cols[lower_cols.index('label')]: 'label', cols[lower_cols.index('text')]: 'message'}
    
    # If no header, assume first col is label, second is message (common in SMSCollection)
    if not rename_map and 'label' not in lower_cols:
        # Re-read with header=None if we suspect no header
        try:
             df = pd.read_csv(filepath, sep='\t', header=None)
             df.columns = ['label', 'message'] + [str(i) for i in range(len(df.columns)-2)]
             df = df[['label', 'message']] # Keep only first two
        except:
             print("Could not auto-detect columns. Assuming first two columns are Label and Message.")
             df.columns = ['label', 'message'] + list(df.columns[2:])
             
    if rename_map:
        df = df.rename(columns=rename_map)

    # Ensure we have label and message
    if 'label' not in df.columns or 'message' not in df.columns:
         # Fallback for no header TSV that got read with header=0 by mistake
         if len(df.columns) >= 2:
             print("Columns not named 'label'/'message'. Using first two columns.")
             df.columns = ['label', 'message'] + list(df.columns[2:])
    
    df = df[['label', 'message']]
    
    # Map label to int: spam=1, ham=0
    df['label'] = df['label'].map({'spam': 1, 'ham': 0})
    
    # Drop missing
    df = df.dropna()
    
    print(f"Data loaded. Shape: {df.shape}")
    print(df.head())
    return df

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^\w\s]', '', text) # Remove punctuation
    words = text.split()
    words = [lemmatizer.lemmatize(word) for word in words if word not in stop_words]
    return ' '.join(words)

def clean_data(df):
    print("Cleaning text...")
    df['cleaned_message'] = df['message'].apply(clean_text)
    return df

def train_and_evaluate(df):
    X = df['cleaned_message']
    y = df['label']
    
    # Vectorization
    print("Vectorizing...")
    tfidf = TfidfVectorizer(max_features=5000)
    X_tfidf = tfidf.fit_transform(X)
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(X_tfidf, y, test_size=0.2, random_state=42, stratify=y)
    
    models = {
        'Naive Bayes': MultinomialNB(),
        'Logistic Regression': LogisticRegression(class_weight='balanced', max_iter=1000),
        'Linear SVM': SVC(kernel='linear', class_weight='balanced', probability=True)
    }
    
    best_model = None
    best_f1 = 0
    results = {}
    
    for name, model in models.items():
        print(f"\nTraining {name}...")
        
        # Hyperparameter tuning (simplified for speed but present)
        if name == 'Naive Bayes':
             param_grid = {'alpha': [0.1, 0.5, 1.0]}
        elif name == 'Logistic Regression':
             param_grid = {'C': [0.1, 1, 10]}
        elif name == 'Linear SVM':
             param_grid = {'C': [0.1, 1, 10]}
             
        grid = GridSearchCV(model, param_grid, cv=5, scoring='f1', n_jobs=-1)
        grid.fit(X_train, y_train)
        
        best_clf = grid.best_estimator_
        y_pred = best_clf.predict(X_test)
        
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        
        # Cross validation score
        cv_scores = cross_val_score(best_clf, X_tfidf, y, cv=5, scoring='accuracy')
        
        print(f"Best Params: {grid.best_params_}")
        print(f"Accuracy: {acc:.4f}, F1-Score: {f1:.4f}")
        print(f"CV Mean Accuracy: {cv_scores.mean():.4f}")
        print(classification_report(y_test, y_pred))
        
        results[name] = {'accuracy': acc, 'f1': f1, 'model': best_clf, 'y_pred': y_pred}
        
        if f1 > best_f1:
            best_f1 = f1
            best_model = best_clf
            best_model_name = name

    print(f"\nBest Model: {best_model_name} with F1: {best_f1:.4f}")
    
    # Save artifacts first!
    print("Saving best model and vectorizer...")
    joblib.dump(best_model, 'spam_model.pkl')
    joblib.dump(tfidf, 'tfidf.pkl')
    print("Models saved.")

    # Visualizations
    try:
        print("Generating plots...")
        save_plots(df, results, best_model_name, X_test, y_test, best_model)
        print("Plots saved.")
    except Exception as e:
        print(f"Error generating plots: {e}")
    
    print("Done.")

def save_plots(df, results, best_model_name, X_test, y_test, best_model):
    # 1. Label Distribution
    plt.figure(figsize=(6,4))
    sns.countplot(x='label', data=df)
    plt.title('Label Distribution (0=Ham, 1=Spam)')
    plt.savefig('label_distribution.png')
    plt.close()
    
    # 2. Wordclouds
    spam_text = ' '.join(df[df['label']==1]['cleaned_message'])
    ham_text = ' '.join(df[df['label']==0]['cleaned_message'])
    
    plt.figure(figsize=(10,5))
    wc_spam = WordCloud(width=800, height=400, background_color='black', colormap='Reds').generate(spam_text)
    plt.imshow(wc_spam, interpolation='bilinear')
    plt.axis('off')
    plt.title("Spam WordCloud")
    plt.savefig('spam_wordcloud.png')
    plt.close()
    
    plt.figure(figsize=(10,5))
    wc_ham = WordCloud(width=800, height=400, background_color='white', colormap='Greens').generate(ham_text)
    plt.imshow(wc_ham, interpolation='bilinear')
    plt.axis('off')
    plt.title("Ham WordCloud")
    plt.savefig('ham_wordcloud.png')
    plt.close()
    
    # 3. Model Comparison
    names = list(results.keys())
    accs = [results[n]['accuracy'] for n in names]
    
    plt.figure(figsize=(8,5))
    sns.barplot(x=names, y=accs)
    plt.ylim(0.8, 1.0)
    plt.title("Model Accuracy Comparison")
    plt.savefig('model_comparison.png')
    plt.close()
    
    # 4. Confusion Matrix (Best Model)
    y_pred = results[best_model_name]['y_pred']
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Ham', 'Spam'], yticklabels=['Ham', 'Spam'])
    plt.title(f"Confusion Matrix - {best_model_name}")
    plt.savefig('confusion_matrix.png')
    plt.close()

    # 5. ROC Curve (Best Model)
    if hasattr(best_model, "predict_proba"):
        y_prob = best_model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_auc = auc(fpr, tpr)
        
        plt.figure(figsize=(6,5))
        plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic')
        plt.legend(loc="lower right")
        plt.savefig('roc_curve.png')
        plt.close()

if __name__ == "__main__":
    dataset_file = find_dataset()
    if dataset_file:
        df = load_data(dataset_file)
        if df is not None:
             df = clean_data(df)
             train_and_evaluate(df)
    else:
        print("No dataset found!")
