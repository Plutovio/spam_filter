import streamlit as st
import pickle
import re
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Load model & vectorizer
model = pickle.load(open("spam_model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))
ps = PorterStemmer()
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = re.sub('[^a-zA-Z]', ' ', text)
    text = text.lower().split()
    text = [ps.stem(word) for word in text if word not in stop_words]
    return ' '.join(text)

st.title("📧 AI Email Spam Filter")
input_mail = st.text_area("Enter your email text:")

if st.button("Check Spam"):
    clean_mail = clean_text(input_mail)
    vector_input = vectorizer.transform([clean_mail]).toarray()
    result = model.predict(vector_input)[0]
    st.subheader("Result:")
    st.success("✅ Not Spam" if result == 0 else "🚫 Spam")
