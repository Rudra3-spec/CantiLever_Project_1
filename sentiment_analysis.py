import pandas as pd
import string
import nltk
from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report

# Download required NLTK data
nltk.download('stopwords')

# -------- Load Dataset --------
# Example CSV: | review | sentiment |
# sentiment → positive / negative
data = pd.read_csv('dataset.csv')

# -------- Text Preprocessing --------
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = text.lower()
    text = ''.join([ch for ch in text if ch not in string.punctuation])
    words = [word for word in text.split() if word not in stop_words]
    return ' '.join(words)

data['clean_review'] = data['review'].apply(clean_text)

# -------- Feature Extraction --------
X = data['clean_review']
y = data['sentiment']

tfidf = TfidfVectorizer(max_features=5000)
X_vec = tfidf.fit_transform(X)

# -------- Train/Test Split --------
X_train, X_test, y_train, y_test = train_test_split(X_vec, y, test_size=0.2, random_state=42)

# -------- Model Training --------
model = LinearSVC()
model.fit(X_train, y_train)

# -------- Evaluation --------
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# -------- User Input Prediction --------
while True:
    txt = input("\nEnter a movie review (or 'exit'): ")
    if txt.lower() == 'exit':
        break
    cleaned = clean_text(txt)
    vec = tfidf.transform([cleaned])
    pred = model.predict(vec)[0]
    print(f"Predicted Sentiment: {pred}")
