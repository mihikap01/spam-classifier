import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from gensim.models import Word2Vec
import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score
import streamlit as st
import nltk
from nltk.corpus import stopwords

from config import DATA_DIR, MODELS_DIR


def get_embedding(tokens, w2v_model):
    embeddings = [w2v_model.wv[word] for word in tokens if word in w2v_model.wv]
    return np.mean(embeddings, axis=0) if embeddings else None


def train():
    # Load the CSV data
    data = pd.read_csv(DATA_DIR / "updated_spam.csv")

    data['message'] = data['message'].str.replace(',,', '')
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(data['message'], data['class'], test_size=0.2, random_state=42)

    # Tokenize the data
    X_train_tokens = [text.split() for text in X_train]
    X_test_tokens = [text.split() for text in X_test]
    print(X_train_tokens[0])

    # Remove stopwords using NLTK
    stop_words = set(stopwords.words('english'))
    X_train_tokens = [[word for word in tokens if word.lower() not in stop_words] for tokens in X_train_tokens]
    X_test_tokens = [[word for word in tokens if word.lower() not in stop_words] for tokens in X_test_tokens]

    # Create and train the Word2Vec model
    w2v_model = Word2Vec(sentences=X_train_tokens, vector_size=100, window=5, min_count=1, sg=1)

    # Convert words to embeddings
    X_train_emb = [get_embedding(words, w2v_model) for words in X_train_tokens]
    X_test_emb = [get_embedding(words, w2v_model) for words in X_test_tokens]

    # Remove instances with missing embeddings
    X_train_emb, y_train = zip(*[(emb, label) for emb, label in zip(X_train_emb, y_train) if emb is not None])
    X_test_emb, y_test = zip(*[(emb, label) for emb, label in zip(X_test_emb, y_test) if emb is not None])

    # Train the classifier (using Logistic Regression)
    classifier = LogisticRegression().fit(X_train_emb, y_train)

    # Predict and evaluate
    y_pred = classifier.predict(X_test_emb)
    precision = precision_score(y_test, y_pred, pos_label='spam')
    recall = recall_score(y_test, y_pred, pos_label='spam')
    f1 = f1_score(y_test, y_pred, pos_label='spam')
    precision1 = precision_score(y_test, y_pred, pos_label='ham')
    recall1 = recall_score(y_test, y_pred, pos_label='ham')
    f1_1 = f1_score(y_test, y_pred, pos_label='ham')

    print("Precision_spam:", precision)
    print("Recall_Spam:", recall)
    print("F1-Score_Spam:", f1)

    print("Precision_ham:", precision1)
    print("Recall_ham:", recall1)
    print("F1-Score_ham:", f1_1)

    return classifier, w2v_model


def spamdetection(classifier, w2v_model):
    st.title("Spam Detection System")
    user = st.text_area("Enter any Message or Email: ")
    if len(user) < 1:
        st.write("  ")
    else:
        sample = user
        # Tokenize the input message
        input_tokens = sample.split()
        # Convert words to embeddings
        input_emb = get_embedding(input_tokens, w2v_model)
        if input_emb is not None:
            # Reshape for prediction
            data = np.array(input_emb).reshape(1, -1)
            a = classifier.predict(data)
            st.title(a[0])
        else:
            st.write("Could not make a prediction for the given input.")


if __name__ == "__main__":
    classifier, w2v_model = train()
    spamdetection(classifier, w2v_model)
