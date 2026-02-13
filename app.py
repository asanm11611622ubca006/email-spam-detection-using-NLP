import streamlit as st
import joblib
import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Ensure nltk data is downloaded
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')
try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')
try:
    nltk.data.find('corpora/omw-1.4')
except LookupError:
    nltk.download('omw-1.4')

# Initialize Text Cleaning tools
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^\w\s]', '', text) 
    words = text.split()
    words = [lemmatizer.lemmatize(word) for word in words if word not in stop_words]
    return ' '.join(words)

# Load Model and Vectorizer
@st.cache_resource
def load_assets():
    try:
        model = joblib.load('spam_model.pkl')
        tfidf = joblib.load('tfidf.pkl')
        return model, tfidf
    except FileNotFoundError:
        return None, None

st.set_page_config(page_title="Spam Detector", page_icon="📩", layout="centered")

st.markdown("""
    <style>
    .stTextArea textarea {
        font-size: 16px;
    }
    .stButton button {
        background-color: #ff4b4b;
        color: white;
        font-size: 18px;
        padding: 10px 24px;
        border-radius: 8px;
    }
    .stButton button:hover {
        background-color: #ff3333;
        color: white;
    }
    </style>
""", unsafe_allow_html=True)

st.title("📩 SMS/Email Spam Classifier")
st.markdown("Enter a message below to check if it's **HAM** (Safe) or **SPAM** (Unsafe).")

model, tfidf = load_assets()

if model is None or tfidf is None:
    st.error("⚠️ Model or Vectorizer file not found! Please run `train.py` first to generate the model files.")
else:
    input_text = st.text_area("Type your message here...", height=150, placeholder="e.g. Congratulations! You've won a free ticket...")

    if st.button("Predict"):
        if input_text.strip():
            # Preprocess
            cleaned_text = clean_text(input_text)
            
            # Vectorize
            features = tfidf.transform([cleaned_text])
            
            # Predict
            prediction = model.predict(features)[0]
            probability = model.predict_proba(features)[0]
            
            # Display Result
            st.divider()
            if prediction == 1:
                st.markdown(f"<h2 style='color: #ff4b4b; text-align: center;'>⚠️ SPAM DETECTED</h2>", unsafe_allow_html=True)
                st.write(f"**Confidence Score:** {probability[1]*100:.2f}%")
            else:
                st.markdown(f"<h2 style='color: #28a745; text-align: center;'>✅ HAM (SAFE)</h2>", unsafe_allow_html=True)
                st.write(f"**Confidence Score:** {probability[0]*100:.2f}%")
                
        else:
            st.warning("Please enter some text to analyze.")

st.markdown("---")
st.markdown("<div style='text-align: center; color: gray;'>Built with Python & Streamlit</div>", unsafe_allow_html=True)
