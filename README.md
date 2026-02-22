# Spam Classifier

## What This Does

Classifies SMS messages as spam or ham (legitimate) using Word2Vec word embeddings paired with Logistic Regression. Each message is converted into a 100-dimensional dense vector by averaging the Word2Vec representations of its constituent words, then fed into a binary classifier. The project also ships an autocorrect utility that ranks spelling corrections by Jaccard similarity against a word frequency corpus, and a Streamlit web interface for interactive spam detection.

## How It Works

The pipeline operates in four stages:

1. **Data Loading**: Reads labeled SMS messages from `updated_spam.csv` (columns: label, message).
2. **Text Preprocessing**: Each message is tokenized by whitespace. NLTK English stopwords are removed, leaving only content-bearing tokens.
3. **Word2Vec Embedding**: A gensim Word2Vec model is trained on the tokenized corpus with `vector_size=100`, `window=5`, `min_count=1`, and skip-gram architecture (`sg=1`). Each message is then represented as the element-wise mean of its word vectors, producing a fixed-length 100-dimensional feature vector regardless of message length.
4. **Classification**: A scikit-learn `LogisticRegression` model is trained on the resulting feature matrix. Evaluation computes per-class precision, recall, and F1-score for both spam and ham categories.

The **autocorrect module** operates independently: it loads `book.txt`, counts word frequencies to build a vocabulary, then for any input word computes `textdistance.Jaccard` similarity against the entire vocabulary and returns the top-5 closest matches ranked by similarity score.

The **Streamlit interface** loads the trained model and vectorizer from disk, accepts a user-typed message, converts it to a Word2Vec embedding, and displays the spam/ham prediction in real time.

## Sample Output

Training output:

```
['go', 'jurong', 'point', 'crazy', 'available', 'bugis', 'great', 'world']
Precision_spam: 0.9756
Recall_Spam: 0.9302
F1-Score_Spam: 0.9524
Precision_ham: 0.9873
Recall_ham: 0.9951
F1-Score_ham: 0.9912
```

Autocorrect output:

```
Enter a word: helo
Suggestions:
1. hello (similarity: 0.80)
2. help (similarity: 0.50)
3. hero (similarity: 0.50)
4. held (similarity: 0.50)
5. helm (similarity: 0.50)
```

## Quick Start

```bash
# Install dependencies and set up the environment
./setup.sh

# Train the Word2Vec + Logistic Regression model
python train.py

# Run the autocorrect utility
python autocorrect.py

# Launch the Streamlit spam detector UI
streamlit run train.py
```

## Configuration

All paths and constants are centralized in `config.py`:

| Setting      | Description                                          |
|--------------|------------------------------------------------------|
| `BASE_DIR`   | Root directory of the project                        |
| `DATA_DIR`   | Path to the `data/` folder containing datasets      |
| `MODELS_DIR` | Path to the `models/` folder for serialized artifacts|

Word2Vec hyperparameters (`vector_size`, `window`, `min_count`, `sg`) and training parameters are defined inline in `train.py` and can be adjusted there.

## Project Structure

```
spam-classifier/
├── config.py                  # BASE_DIR, DATA_DIR, MODELS_DIR
├── data/
│   ├── updated_spam.csv       # Processed SMS spam dataset
│   ├── spam.csv               # Raw SMS spam dataset
│   └── book.txt               # Text corpus for autocorrect word frequencies
├── models/
│   ├── log_reg_model.pkl      # Trained Logistic Regression model
│   └── vectorizer.pkl         # Fitted vectorizer
├── train.py                   # Word2Vec + Logistic Regression training pipeline
├── autocorrect.py             # Word autocorrection via text distance
├── requirements.txt           # Python dependencies
└── setup.sh                   # Environment setup script
```

## Dependencies

- pandas
- numpy
- scikit-learn
- gensim
- streamlit
- nltk
- textdistance
- python-dotenv
