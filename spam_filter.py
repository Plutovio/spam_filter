import os
import sys
import re
import pickle
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# optional NLTK stopwords + stemmer
try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.stem import PorterStemmer
    try:
        stop_words = set(stopwords.words('english'))
    except LookupError:
        nltk.download('stopwords', quiet=True)
        stop_words = set(stopwords.words('english'))
    ps = PorterStemmer()
except Exception:
    stop_words = set()
    ps = None

def load_csv(path="spam.csv"):
    # If file missing, try to download known sample and save locally
    if not os.path.exists(path):
        url = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"
        try:
            df = pd.read_csv(url, sep='\t', header=None, names=['label', 'message'])
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            df.to_csv(path, index=False)
            print(f"✅ Downloaded sample dataset and saved to: {path}")
            return df
        except Exception as e:
            raise RuntimeError(f"File '{path}' not found and failed to download sample dataset: {e}")

    encodings = ['utf-8', 'latin-1', 'iso-8859-1']
    last_exc = None
    for enc in encodings:
        try:
            df = pd.read_csv(path, encoding=enc, low_memory=False)
            break
        except Exception as e:
            last_exc = e
    else:
        raise RuntimeError(f"Failed to read '{path}' with encodings {encodings}. Last error: {last_exc}")

    cols = [c.lower() for c in df.columns]
    if 'label' in cols and 'message' in cols:
        df = df[[c for c in df.columns if c.lower() in ('label', 'message')]]
        df.columns = ['label', 'message']
    elif 'v1' in cols and 'v2' in cols:
        df = df.rename(columns={df.columns[cols.index('v1')]: 'label',
                                df.columns[cols.index('v2')]: 'message'})[['label', 'message']]
    else:
        # fallback: take first two columns
        df = df.iloc[:, :2]
        df.columns = ['label', 'message']
    return df

def clean_text(text):
    if not isinstance(text, str):
        text = '' if pd.isna(text) else str(text)
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    tokens = text.lower().split()
    if stop_words:
        tokens = [w for w in tokens if w not in stop_words]
    if ps:
        tokens = [ps.stem(w) for w in tokens]
    return ' '.join(tokens)

def main(csv_path="spam.csv"):
    df = load_csv(csv_path)

    df = df.dropna(subset=['message']).reset_index(drop=True)
    df['label'] = df['label'].astype(str).str.strip().str.lower()
    mapped = df['label'].map({'spam': 1, 'ham': 0})
    if mapped.isna().any():
        mapped.loc[mapped.isna()] = df.loc[mapped.isna(), 'label'].apply(lambda s: 1 if str(s).startswith('s') else 0)
    df['label'] = mapped.astype(int)

    df['cleaned'] = df['message'].apply(clean_text)

    vectorizer = TfidfVectorizer(max_features=3000)
    X = vectorizer.fit_transform(df['cleaned'])
    y = df['label'].values

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = MultinomialNB()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    print("✅ Accuracy:", accuracy_score(y_test, y_pred))
    print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
    print("\nClassification Report:\n", classification_report(y_test, y_pred))

    # save artifacts next to script
    out_dir = os.path.dirname(csv_path) or "."
    with open(os.path.join(out_dir, "spam_model.pkl"), "wb") as f:
        pickle.dump(model, f)
    with open(os.path.join(out_dir, "vectorizer.pkl"), "wb") as f:
        pickle.dump(vectorizer, f)
    print(f"\n🎉 Model and vectorizer saved to: {out_dir}")

    def predict_mail(mail):
        mail_clean = clean_text(mail)
        vec = vectorizer.transform([mail_clean])
        pred = model.predict(vec)[0]
        return "spam" if pred == 1 else "not spam"

    # quick demo
    examples = [
        "Congratulations! You've won a $1000 Walmart gift card. Click to claim.",
        "Hey, can we reschedule our meeting tomorrow?"
    ]
    for ex in examples:
        print(f"\nInput: {ex}\nPrediction: {predict_mail(ex)}")

if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "spam.csv"
    main(path)