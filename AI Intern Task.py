import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import re
import matplotlib.pyplot as plt
import seaborn as sns
from fastapi import FastAPI
import uvicorn

# Download NLTK resources
nltk.download('punkt')
nltk.download('stopwords')
stop_words = set(stopwords.words('english')) - {'not', "don't", "didn't", "won't", "wouldn't", "couldn't", "it"}  # Preserve negation words and 'it'

# Load dataset
try:
    df = pd.read_csv('spotify_reviews.csv')
except FileNotFoundError:
    print("Error: 'spotify_reviews.csv' not found in the project directory.")
    exit(1)

# Convert star ratings to sentiment categories
def rating_to_sentiment(score):
    if score >= 4:
        return 'positive'
    elif score == 3:
        return 'neutral'
    else:
        return 'negative'

df['sentiment'] = df['score'].apply(rating_to_sentiment)

# Data Quality Check and Cleaning
print("Sample Data (First 5 Rows):")
print(df[['content', 'score', 'sentiment']].head())
mismatches = df[(df['score'] >= 4) & (df['content'].str.contains('not|bad|poor|terrible|don\'t|didn\'t|won\'t|wouldn\'t|couldn\'t', case=False, na=False))]
print(f"\nPotential Mismatches (Positive score with negative words): {len(mismatches)}")
if len(mismatches) > 0:
    print("Example Mismatches:")
    print(mismatches[['content', 'score']].head())
    # Remove mismatches
    df = df[~((df['score'] >= 4) & (df['content'].str.contains('not|bad|poor|terrible|don\'t|didn\'t|won\'t|wouldn\'t|couldn\'t', case=False, na=False)))]

# Balance classes
negative_df = df[df['sentiment'] == 'negative'].sample(n=min(len(df[df['sentiment'] == 'positive']), len(df[df['sentiment'] == 'neutral'])), random_state=42)
positive_df = df[df['sentiment'] == 'positive']
neutral_df = df[df['sentiment'] == 'neutral']
df = pd.concat([negative_df, positive_df, neutral_df])

# Data Preprocessing with Negation Handling
def preprocess_text(text):
    if pd.isna(text):
        return ""
    text = text.lower()
    # Handle negations by combining with next word
    text = re.sub(r'\b(not|don\'t|didn\'t|won\'t|wouldn\'t|couldn\'t)\s+(\w+)', r'\1_\2', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)  # Remove punctuation
    tokens = word_tokenize(text)
    tokens = [word for word in tokens if word not in stop_words]
    return ' '.join(tokens)

df['cleaned_review'] = df['content'].apply(preprocess_text)

# Exploratory Analysis
print("\nDataset Statistics (After Cleaning):")
print(df['sentiment'].value_counts())
word_freq = pd.Series(' '.join(df['cleaned_review']).split()).value_counts()[:10]
print("\nTop 10 Most Frequent Words:")
print(word_freq)

# Prepare data for modeling
X = df['cleaned_review']
y = df['sentiment']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# TF-IDF Vectorization
vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# Train and evaluate Logistic Regression with class weights
try:
    lr_model = LogisticRegression(max_iter=1000, class_weight='balanced')
    param_grid = {'C': [1, 10], 'solver': ['liblinear']}
    grid_search = GridSearchCV(lr_model, param_grid, cv=3, scoring='accuracy')
    grid_search.fit(X_train_tfidf, y_train)
    lr_model = grid_search.best_estimator_
    print("\nBest Logistic Regression Parameters:", grid_search.best_params_)
    lr_pred = lr_model.predict(X_test_tfidf)
    lr_accuracy = accuracy_score(y_test, lr_pred)
    lr_precision, lr_recall, lr_f1, _ = precision_recall_fscore_support(y_test, lr_pred, average='weighted')

    print("\nLogistic Regression Results:")
    print(f"Accuracy: {lr_accuracy:.4f}")
    print(f"Precision: {lr_precision:.4f}")
    print(f"Recall: {lr_recall:.4f}")
    print(f"F1-Score: {lr_f1:.4f}")
except Exception as e:
    print(f"Error during Logistic Regression training: {e}")
    exit(1)

# Train and evaluate Naive Bayes
try:
    nb_model = MultinomialNB()
    nb_model.fit(X_train_tfidf, y_train)
    nb_pred = nb_model.predict(X_test_tfidf)
    nb_accuracy = accuracy_score(y_test, nb_pred)
    nb_precision, nb_recall, nb_f1, _ = precision_recall_fscore_support(y_test, nb_pred, average='weighted')

    print("\nNaive Bayes Results:")
    print(f"Accuracy: {nb_accuracy:.4f}")
    print(f"Precision: {nb_precision:.4f}")
    print(f"Recall: {nb_recall:.4f}")
    print(f"F1-Score: {nb_f1:.4f}")
except Exception as e:
    print(f"Error during Naive Bayes training: {e}")
    exit(1)

# Confusion Matrix for Logistic Regression
cm = confusion_matrix(y_test, lr_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['negative', 'neutral', 'positive'], yticklabels=['negative', 'neutral', 'positive'])
plt.title('Confusion Matrix - Logistic Regression')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.savefig('confusion_matrix.png')
plt.close()

# Prediction Function
def predict_sentiment(text):
    cleaned_text = preprocess_text(text)
    text_tfidf = vectorizer.transform([cleaned_text])
    prediction = lr_model.predict(text_tfidf)[0]
    return prediction

# FastAPI App
app = FastAPI()

@app.post("/predict")
async def predict(text: str):
    sentiment = predict_sentiment(text)
    return {"text": text, "sentiment": sentiment}

# Example usage of prediction
for example_text in ["I like it!", "I don't like it", "I hate it!"]:
    print("\nExample Prediction:")
    print(f"Text: {example_text}")
    print(f"Predicted Sentiment: {predict_sentiment(example_text)}")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
